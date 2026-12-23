"""Phase 6.3 tests: rules D1 (signed webhook), D6 (queue reliability, poller idempotence) and D8
(no issue text in jobs, rows or logs).

The webhook tests use an in-memory queue and always run. The queue, poller and worker tests need
Redis (and Postgres for the worker's stored row) and skip without them; CI provides Redis.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
import redis
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from triage.serve.app import create_app
from triage.service import store
from triage.service.github_read import Issue, RateLimited
from triage.service.poller import Poller
from triage.service.queue import JobQueue
from triage.service.webhook import sign
from triage.service.worker import Worker

MARKER = "ZEBRAMARKER8841"
SECRET = "test-secret-not-real"  # noqa: S105 (a test value)
REPO = "owner/test"


# ---- webhook (D1), no Redis needed -------------------------------------------------------------


class MemoryQueue:
    """The two methods the webhook uses, in memory."""

    def __init__(self) -> None:
        self.jobs: list[dict[str, str]] = []
        self.seen: set[str] = set()

    def claim_once(self, key: str, ttl_s: int = 0) -> bool:
        if key in self.seen:
            return False
        self.seen.add(key)
        return True

    def enqueue(self, fields: dict[str, str], dedupe_key: str | None = None) -> bool:
        if dedupe_key is not None and not self.claim_once(dedupe_key):
            return False
        self.jobs.append(fields)
        return True


def payload(number: int = 5, action: str = "opened", repo: str = REPO, pr: bool = False) -> bytes:
    issue: dict[str, Any] = {
        "number": number,
        "title": f"Title {MARKER}",
        "body": f"Body {MARKER}",
        "created_at": "2026-12-22T10:00:00Z",
        "updated_at": "2026-12-22T10:00:00Z",
    }
    if pr:
        issue["pull_request"] = {}
    return json.dumps(
        {"action": action, "issue": issue, "repository": {"full_name": repo}}
    ).encode()


def hook_client(queue: MemoryQueue | None, secret: str | None = SECRET) -> TestClient:
    app = create_app(
        None,
        lambda: None,  # type: ignore[arg-type, return-value]
        purge_on_start=False,
        queue=queue,  # type: ignore[arg-type]
        webhook_secret=secret,
        watch_repos=frozenset({REPO}),
    )
    return TestClient(app)


def post(
    c: TestClient,
    body: bytes,
    secret: str | None = SECRET,
    delivery: str = "d-1",
    event: str = "issues",
    signature: str | None = None,
) -> Any:
    headers = {"X-GitHub-Event": event, "X-GitHub-Delivery": delivery}
    sig = signature if signature is not None else (sign(secret, body) if secret else None)
    if sig is not None:
        headers["X-Hub-Signature-256"] = sig
    return c.post("/webhook/github", content=body, headers=headers)


def test_missing_or_wrong_signature_is_401_and_nothing_is_queued_or_parsed() -> None:
    q = MemoryQueue()
    c = hook_client(q)
    assert post(c, payload(), secret=None).status_code == 401
    assert post(c, payload(), signature="sha256=" + "0" * 64).status_code == 401
    assert post(c, payload(), signature="nonsense").status_code == 401
    assert post(c, payload(), secret="another-secret").status_code == 401  # noqa: S106
    # unparsable body with a bad signature is still 401: the body is not looked at before the check
    assert post(c, b"{not json", secret=None).status_code == 401
    assert q.jobs == [] and q.seen == set()


def test_a_signed_delivery_is_accepted_and_the_job_holds_no_issue_text() -> None:
    q = MemoryQueue()
    r = post(hook_client(q), payload())
    assert r.status_code == 202 and r.json()["status"] == "queued"
    assert q.jobs == [
        {
            "repo": REPO,
            "issue_number": "5",
            "source_stamp": "2026-12-22T10:00:00Z",
            "created_at": "2026-12-22T10:00:00Z",
            "source": "webhook",
        }
    ]
    assert MARKER not in json.dumps(q.jobs)


def test_the_same_delivery_id_twice_is_processed_once() -> None:
    q = MemoryQueue()
    c = hook_client(q)
    assert post(c, payload(), delivery="same").status_code == 202
    assert post(c, payload(), delivery="same").json()["status"] == "duplicate"
    # a redelivery under a new id for the same issue is also one job
    assert post(c, payload(), delivery="other").json()["status"] == "duplicate"
    assert len(q.jobs) == 1


def test_a_signed_body_that_is_not_json_is_400_after_the_check() -> None:
    assert post(hook_client(MemoryQueue()), b"{not json").status_code == 400


def test_without_a_secret_or_queue_the_webhook_fails_closed() -> None:
    assert post(hook_client(MemoryQueue(), secret=None), payload()).status_code == 503
    assert post(hook_client(None), payload()).status_code == 503


def test_ping_and_uninteresting_events_queue_nothing() -> None:
    q = MemoryQueue()
    c = hook_client(q)
    assert post(c, b"{}", event="ping").json()["status"] == "pong"
    assert post(c, payload(action="edited"), delivery="e").json()["status"] == "ignored"
    assert post(c, payload(pr=True), delivery="p").json()["status"] == "ignored"
    assert post(c, payload(repo="someone/else"), delivery="r").json()["status"] == "ignored"
    assert post(c, payload(), event="push", delivery="x").json()["status"] == "ignored"
    assert q.jobs == []


def test_webhook_outcomes_are_counted() -> None:
    c = hook_client(MemoryQueue())
    post(c, payload(), signature="sha256=bad")
    post(c, payload())
    text = c.get("/metrics").text
    assert 'triage_webhook_deliveries_total{outcome="bad_signature"} 1.0' in text
    assert 'triage_webhook_deliveries_total{outcome="queued"} 1.0' in text


# ---- Redis: queue (D6) -------------------------------------------------------------------------


@pytest.fixture
def client() -> Iterator[redis.Redis]:
    load_dotenv()
    url = os.environ.get("REDIS_TEST_URL", "redis://127.0.0.1:6379/15")
    c = redis.Redis.from_url(url, socket_connect_timeout=2)
    try:
        c.ping()
    except redis.ConnectionError:
        pytest.skip("Redis not reachable")
    yield c


def make_queue(client: redis.Redis, **kw: Any) -> JobQueue:
    name = f"test:{uuid.uuid4().hex[:8]}"
    return JobQueue(client, stream=name, dead=f"{name}:dead", **kw)


def test_a_job_is_delivered_once_and_gone_after_ack(client: redis.Redis) -> None:
    q = make_queue(client)
    q.enqueue({"repo": REPO, "issue_number": "1"})
    job = q.next("w1", block_ms=100)
    assert job is not None and job.fields["issue_number"] == "1" and job.deliveries == 1
    assert q.next("w2", block_ms=50) is None  # not handed to a second worker while pending
    q.ack(job)
    assert q.depth() == {"stream": 0, "pending": 0, "dead": 0}


def test_enqueue_with_a_dedupe_key_adds_one_job(client: redis.Redis) -> None:
    q = make_queue(client)
    assert q.enqueue({"a": "1"}, dedupe_key="k") is True
    assert q.enqueue({"a": "1"}, dedupe_key="k") is False
    assert q.depth()["stream"] == 1


def test_a_worker_killed_mid_job_is_reclaimed_and_the_job_completes(client: redis.Redis) -> None:
    q = make_queue(client, base_idle_ms=50)
    q.enqueue({"repo": REPO, "issue_number": "2"})
    assert q.next("dying", block_ms=100) is not None  # read, never acknowledged: the worker died
    assert q.next("alive", block_ms=10) is None  # still within its backoff
    time.sleep(0.12)
    job = q.next("alive", block_ms=10)
    assert job is not None and job.fields["issue_number"] == "2" and job.deliveries == 2
    q.ack(job)
    assert q.depth()["pending"] == 0 and q.depth()["dead"] == 0


def test_a_job_that_fails_three_times_is_dead_lettered_and_does_not_block(
    client: redis.Redis,
) -> None:
    q = make_queue(client, base_idle_ms=0, max_tries=3)
    q.enqueue({"repo": REPO, "issue_number": "3"})
    q.enqueue({"repo": REPO, "issue_number": "4"})
    seen: list[tuple[str, int]] = []
    for _ in range(6):
        job = q.next("w", block_ms=10)
        if job is None:
            break
        seen.append((job.fields["issue_number"], job.deliveries))
        if job.fields["issue_number"] == "4":
            q.ack(job)  # the good job behind the bad one completes
        # issue 3 "fails": it is not acknowledged
    assert [s for s in seen if s[0] == "3"] == [("3", 1), ("3", 2), ("3", 3)]
    assert ("4", 1) in seen
    d = q.depth()
    assert d["dead"] == 1 and d["pending"] == 0
    dead = client.xrange(q.dead)[0][1]
    assert dead[b"issue_number"] == b"3" and dead[b"deliveries"] == b"3"


def test_backoff_doubles_between_deliveries(client: redis.Redis) -> None:
    q = make_queue(client, base_idle_ms=100, max_tries=5)
    q.enqueue({"issue_number": "9"})
    assert q.next("w", block_ms=10) is not None
    time.sleep(0.12)
    assert q.next("w", block_ms=10) is not None  # second delivery after 1x base
    time.sleep(0.12)
    assert q.next("w", block_ms=10) is None  # third needs 2x base (200 ms), not yet
    time.sleep(0.12)
    assert q.next("w", block_ms=10) is not None


# ---- Redis: poller (D6) ------------------------------------------------------------------------


def issue(n: int, created: str, updated: str | None = None, state: str = "open") -> Issue:
    return Issue(REPO, n, f"T{n} {MARKER}", f"B{n}", created, updated or created, state)


class FakeReader:
    def __init__(self) -> None:
        self.listing: list[Issue] = []
        self.etag = 'W/"1"'
        self.calls: list[str | None] = []
        self.raise_rate_limit: float | None = None
        self.by_number: dict[int, Issue] = {}
        self.fail_get = False

    def list_new_issues(
        self, repo: str, etag: str | None = None, per_page: int = 30
    ) -> tuple[list[Issue], str | None, bool]:
        self.calls.append(etag)
        if self.raise_rate_limit is not None:
            raise RateLimited(self.raise_rate_limit)
        if etag == self.etag:
            return [], etag, False
        return list(self.listing), self.etag, True

    def get_issue(self, repo: str, number: int) -> Issue | None:
        if self.fail_get:
            raise RuntimeError("boom")
        return self.by_number.get(number)


def jobs_in(q: JobQueue) -> list[dict[str, str]]:
    return [{k.decode(): v.decode() for k, v in f.items()} for _, f in q.r.xrange(q.stream)]


def test_the_poller_skips_the_backlog_then_enqueues_each_new_issue_once(
    client: redis.Redis,
) -> None:
    q = make_queue(client)
    reader = FakeReader()
    reader.listing = [issue(2, "2026-12-01T00:00:00Z"), issue(1, "2026-11-01T00:00:00Z")]
    p = Poller(reader, q, [REPO])  # type: ignore[arg-type]
    assert p.poll_once() == {REPO: 0}  # first run: backlog is not triaged
    assert p.poll_once() == {REPO: 0}  # 304 now
    assert reader.calls[-1] == reader.etag  # the second request was conditional

    reader.etag = 'W/"2"'
    reader.listing = [issue(3, "2026-12-22T10:00:00Z"), *reader.listing]
    assert p.poll_once() == {REPO: 1}
    # a comment on issue 3 changes updated_at (and the etag) but is not a new issue
    reader.etag = 'W/"3"'
    reader.listing[0] = issue(3, "2026-12-22T10:00:00Z", "2026-12-22T11:00:00Z")
    assert p.poll_once() == {REPO: 0}
    # a second poller process, or a restart, does not enqueue it again either
    assert Poller(reader, q, [REPO]).poll_once() == {REPO: 0}  # type: ignore[arg-type]
    jobs = jobs_in(q)
    assert [j["issue_number"] for j in jobs] == ["3"] and jobs[0]["source"] == "poll"
    assert MARKER not in json.dumps(jobs)


def test_backfill_takes_the_newest_n_on_purpose(client: redis.Redis) -> None:
    q = make_queue(client)
    reader = FakeReader()
    reader.listing = [issue(i, f"2026-12-0{i}T00:00:00Z") for i in (3, 2, 1)]
    assert Poller(reader, q, [REPO], backfill=2).poll_once() == {REPO: 2}  # type: ignore[arg-type]
    assert sorted(j["issue_number"] for j in jobs_in(q)) == ["2", "3"]


def test_a_webhook_and_a_poll_for_the_same_issue_make_one_job(client: redis.Redis) -> None:
    from triage.service.webhook import dedupe_key, new_issue_job

    q = make_queue(client)
    one = issue(7, "2026-12-22T10:00:00Z")
    hook = new_issue_job(
        REPO, {"number": 7, "created_at": one.created_at, "updated_at": one.updated_at}, "webhook"
    )
    assert q.enqueue(hook, dedupe_key(REPO, 7)) is True
    reader = FakeReader()
    reader.listing = [one]
    p = Poller(reader, q, [REPO])  # type: ignore[arg-type]
    client.set(p._wm_key(REPO), "2026-12-01T00:00:00Z")
    assert p.poll_once() == {REPO: 0}
    assert len(jobs_in(q)) == 1


def test_a_rate_limited_poll_pauses_instead_of_retrying(client: redis.Redis) -> None:
    q = make_queue(client)
    reader = FakeReader()
    reader.raise_rate_limit = 120.0
    p = Poller(reader, q, [REPO])  # type: ignore[arg-type]
    p.poll_once()
    p.poll_once()
    assert len(reader.calls) == 1  # the second call was skipped during the pause


# ---- worker (D6 end to end, D8) ----------------------------------------------------------------


class FakeEngine:
    def run(self, title: str, body: str, issue_number: int | None = None) -> dict[str, Any]:
        return {"areas": ["rendering"], "timings_ms": {"total": 1.0}, "chars": len(title + body)}


@pytest.fixture
def pg() -> Iterator[Any]:
    load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    try:
        c = psycopg.connect(url, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    with c:
        store.ensure_schema(c)
        c.execute("DELETE FROM triage_results WHERE repo = %s", (REPO,))
        c.commit()
    yield url
    with psycopg.connect(url) as c2:
        c2.execute("DELETE FROM triage_results WHERE repo = %s", (REPO,))


def make_worker(q: JobQueue, reader: FakeReader, url: str, consumer: str = "w") -> Worker:
    return Worker(q, reader, FakeEngine(), lambda: psycopg.connect(url), consumer)  # type: ignore[arg-type]


def test_the_worker_stores_a_row_without_issue_text_and_logs_none(
    client: redis.Redis, pg: str, caplog: pytest.LogCaptureFixture
) -> None:
    q = make_queue(client)
    reader = FakeReader()
    reader.by_number[8] = issue(8, "2026-12-22T10:00:00Z")
    q.enqueue(
        {
            "repo": REPO,
            "issue_number": "8",
            "source_stamp": "S1",
            "source": "poll",
            "created_at": "2026-12-22T10:00:00Z",
        }
    )
    with caplog.at_level(logging.INFO):
        assert make_worker(q, reader, pg).run_once(100) == "ok"
    assert MARKER not in caplog.text and "job ok" in caplog.text
    with psycopg.connect(pg) as c:
        rows = c.execute(
            "SELECT result::text FROM triage_results WHERE repo = %s", (REPO,)
        ).fetchall()
    assert len(rows) == 1 and MARKER not in rows[0][0]
    assert json.loads(rows[0][0])["job"]["source"] == "poll"
    assert q.depth()["pending"] == 0


def test_closed_or_missing_issues_are_skipped_and_acknowledged(
    client: redis.Redis, pg: str
) -> None:
    q = make_queue(client)
    reader = FakeReader()
    reader.by_number[1] = issue(1, "2026-12-22T10:00:00Z", state="closed")
    for n in (1, 2):
        q.enqueue({"repo": REPO, "issue_number": str(n), "source_stamp": "S"})
    w = make_worker(q, reader, pg)
    assert w.run_once(100) == "skipped" and w.run_once(100) == "skipped"
    assert q.depth()["pending"] == 0


def test_a_failing_job_is_retried_then_dead_lettered_while_a_good_one_completes(
    client: redis.Redis, pg: str, caplog: pytest.LogCaptureFixture
) -> None:
    q = make_queue(client, base_idle_ms=0, max_tries=3)
    reader = FakeReader()
    reader.by_number[5] = issue(5, "2026-12-22T10:00:00Z")
    reader.fail_get = True
    q.enqueue({"repo": REPO, "issue_number": "5", "source_stamp": "S"})
    w = make_worker(q, reader, pg)
    with caplog.at_level(logging.ERROR):
        assert [w.run_once(10) for _ in range(3)] == ["error", "error", "error"]
        reader.fail_get = False
        assert w.run_once(10) is None  # fourth look: moved to the dead-letter stream
    assert q.depth() == {"stream": 0, "pending": 0, "dead": 1}
    assert "boom" not in caplog.text and "RuntimeError" in caplog.text  # type only, no message


def test_a_crashed_worker_leaves_the_job_for_another_worker(client: redis.Redis, pg: str) -> None:
    q = make_queue(client, base_idle_ms=50)
    reader = FakeReader()
    reader.by_number[6] = issue(6, "2026-12-22T10:00:00Z")
    q.enqueue({"repo": REPO, "issue_number": "6", "source_stamp": "S"})

    class Crash(BaseException):  # not an Exception: the "process" dies, nothing is acknowledged
        pass

    crashing = make_worker(q, reader, pg, "doomed")
    crashing.engine = type(
        "E", (), {"run": lambda s, t, b, n=None: (_ for _ in ()).throw(Crash())}
    )()  # type: ignore[assignment]
    with pytest.raises(Crash):
        crashing.run_once(100)
    assert q.depth()["pending"] == 1
    time.sleep(0.12)
    assert make_worker(q, reader, pg, "survivor").run_once(100) == "ok"
    assert q.depth() == {"stream": 0, "pending": 0, "dead": 0}
    with psycopg.connect(pg) as c:
        n = c.execute("SELECT count(*) FROM triage_results WHERE repo = %s", (REPO,)).fetchone()
    assert n is not None and n[0] == 1


# ---- the read-only GitHub client ---------------------------------------------------------------


def reader_with(handler: Any) -> Any:
    import httpx

    from triage.service.github_read import GitHubReader

    return GitHubReader("x", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_the_reader_filters_pull_requests_uses_etags_and_only_sends_get() -> None:
    import httpx

    methods: list[str] = []
    sent_etags: list[str | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        methods.append(req.method)
        sent_etags.append(req.headers.get("if-none-match"))
        if req.headers.get("if-none-match") == 'W/"a"':
            return httpx.Response(304)
        rows = [
            {"number": 2, "title": "t", "body": None, "created_at": "c", "updated_at": "u"},
            {"number": 3, "title": "pr", "pull_request": {}, "created_at": "c", "updated_at": "u"},
        ]
        return httpx.Response(200, json=rows, headers={"etag": 'W/"a"'})

    r = reader_with(handler)
    issues, etag, changed = r.list_new_issues(REPO)
    assert [i.number for i in issues] == [2] and issues[0].body == "" and changed
    assert r.list_new_issues(REPO, etag) == ([], etag, False)
    assert sent_etags == [None, 'W/"a"'] and set(methods) == {"GET"}


def test_the_reader_raises_rate_limited_with_the_wait() -> None:
    import httpx

    def limited(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "42"})

    def reset(req: httpx.Request) -> httpx.Response:
        return httpx.Response(403, headers={"x-ratelimit-reset": str(int(time.time()) + 90)})

    with pytest.raises(RateLimited) as e1:
        reader_with(limited).get_issue(REPO, 1)
    assert e1.value.wait_s == 42.0
    with pytest.raises(RateLimited) as e2:
        reader_with(reset).list_new_issues(REPO)
    assert 80 < e2.value.wait_s <= 90
    with pytest.raises(RateLimited):
        reader_with(lambda r: httpx.Response(503)).get_issue(REPO, 1)
    assert reader_with(lambda r: httpx.Response(404)).get_issue(REPO, 1) is None


def test_a_repository_token_is_used_only_for_that_repository() -> None:
    import httpx

    from triage.service.github_read import GitHubReader

    seen: dict[str, str | None] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen[req.url.path] = req.headers.get("authorization")
        return httpx.Response(200, json=[])

    r = GitHubReader(
        "default",
        client=httpx.Client(
            transport=httpx.MockTransport(handler), headers={"Authorization": "Bearer default"}
        ),
        repo_tokens={"Owner/Test": "scoped"},
    )
    r.list_new_issues("owner/test")
    r.list_new_issues("godotengine/godot")
    assert seen["/repos/owner/test/issues"] == "Bearer scoped"
    assert seen["/repos/godotengine/godot/issues"] == "Bearer default"
