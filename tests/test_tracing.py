"""Phase 7.3: tracing (rules O1, O2, O5 in miniature).

The whole path runs in one process with real code and fakes at the edges: the poller or the
webhook enqueues a job in Redis, the worker reads it, the engine runs, the GitHub writer writes to
a fake GitHub. An in-memory exporter collects the spans. The Redis tests are skipped when Redis is
not reachable.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
import redis
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from test_github_write import REPO, FakeGitHub, writer

from triage.serve.app import create_app
from triage.service import store, tracing
from triage.service.core import TriageEngine
from triage.service.github_read import Issue
from triage.service.http import Settings
from triage.service.poller import Poller
from triage.service.queue import JobQueue
from triage.service.webhook import make_router, sign
from triage.service.worker import Worker

MARKER = "ZEBRAMARKER8841"


class Memory(SpanExporter):
    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Any) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


@pytest.fixture
def exporter() -> Iterator[Memory]:
    mem = Memory()
    tracing.setup("test", exporter=mem)
    yield mem
    tracing.use_provider(None)


def flush(mem: Memory) -> list[ReadableSpan]:
    p = tracing.provider()
    assert p is not None
    p.force_flush()
    return mem.spans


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


def make_queue(client: redis.Redis) -> JobQueue:
    name = f"test:{uuid.uuid4().hex[:8]}"
    return JobQueue(client, stream=name, dead=f"{name}:dead")


# ---- the queue hop ----------------------------------------------------------------------------


def test_with_tracing_off_the_job_fields_are_unchanged() -> None:
    tracing.use_provider(None)
    fields = {"repo": "o/r", "issue_number": "1"}
    assert tracing.inject(fields) == fields  # no valid span: nothing is added
    assert tracing.extract(fields) is None


def test_inject_and_extract_round_trip_the_trace_and_span_id(exporter: Memory) -> None:
    with tracing.span("outer") as s:
        fields = tracing.inject({"a": "b"})
        ctx = tracing.extract(fields)
    assert ctx is not None
    assert fields["traceparent"].split("-")[1] == format(s.get_span_context().trace_id, "032x")
    assert "enqueued_ns" in fields and fields["a"] == "b"


def test_a_garbled_traceparent_is_ignored_not_fatal() -> None:
    assert tracing.extract({"traceparent": "nonsense"}) is None
    tracing.record_queue_wait({"enqueued_ns": "x"}, tracing.extract({}) or None)  # type: ignore[arg-type]


# ---- one trace from enqueue to the GitHub write (O1) -----------------------------------------


def fake_engine() -> TriageEngine:
    def labels(t: str, b: str) -> dict[str, Any]:
        return {
            "areas": [{"label": "topic:core", "score": 0.9}],
            "areas_suggested": ["topic:core"],
            "type": {"label": "bug", "scores": {"bug": 0.8}},
            "flags": {},
        }

    return TriageEngine(
        labels,
        lambda t, b: [{"label": "VERSION", "text": "4.3", "rule": "r"}],
        lambda t, b, n: [{"issue_number": 9, "similarity": 0.9, "snippet": MARKER}],
        models={"label_model": "model_fp32.onnx"},
    )


class OneIssueReader:
    def __init__(self, issue: Issue) -> None:
        self.issue = issue

    def get_issue(self, repo: str, number: int) -> Issue | None:
        return self.issue

    def list_new_issues(
        self, repo: str, etag: str | None = None, per_page: int = 30
    ) -> tuple[list[Issue], str | None, bool]:
        return [self.issue], 'W/"1"', True


class Conn:
    def __enter__(self) -> Conn:
        return self

    def __exit__(self, *a: object) -> None:
        return None


def run_worker(q: JobQueue, reader: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store, "save_result", lambda *a, **k: None)
    gh = FakeGitHub()
    w = writer(gh)
    worker = Worker(
        q,
        reader,
        fake_engine(),
        Conn,
        on_result=lambda repo, n, res: w.apply(repo, n, res),
    )
    assert worker.run_once(block_ms=200) == "ok"


REQUIRED = {
    "poller.enqueue",
    "queue.wait",
    "worker.job",
    "ingest.fetch",
    "triage.classify",
    "triage.extract",
    "dup.search",
    "github.write",
}


def test_one_trace_from_the_poller_to_the_github_write(
    exporter: Memory, client: redis.Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    q = make_queue(client)
    issue = Issue(REPO, 7, f"T {MARKER}", f"B {MARKER}", "2026-12-22T12:00:00Z", "x", "open")
    reader = OneIssueReader(issue)
    client.set(f"{q.stream}:watermark:{REPO}", "2026-12-01T00:00:00Z")
    assert Poller(reader, q, [REPO]).poll_once() == {REPO: 1}  # type: ignore[arg-type]
    run_worker(q, reader, monkeypatch)

    spans = flush(exporter)
    names = {s.name for s in spans}
    assert REQUIRED <= names, REQUIRED - names
    ours = [s for s in spans if s.name in REQUIRED]
    assert len({s.context.trace_id for s in ours}) == 1  # one trace id for all of them
    by = {s.name: s for s in ours}
    enq = by["poller.enqueue"]
    # queue.wait and worker.job hang off the enqueuing span; the steps hang off worker.job
    assert by["queue.wait"].parent is not None
    assert by["queue.wait"].parent.span_id == enq.context.span_id
    assert by["worker.job"].parent is not None
    assert by["worker.job"].parent.span_id == enq.context.span_id
    for step in ("triage.classify", "triage.extract", "dup.search", "ingest.fetch", "github.write"):
        parent = by[step].parent
        assert parent is not None and parent.span_id == by["worker.job"].context.span_id
    assert by["queue.wait"].start_time <= by["queue.wait"].end_time  # type: ignore[operator]
    assert by["triage.classify"].attributes["model.version"] == "model_fp32.onnx"  # type: ignore[index]
    assert by["worker.job"].attributes["issue.number"] == 7  # type: ignore[index]


def test_a_polling_cycle_with_nothing_new_makes_no_spans(
    exporter: Memory, client: redis.Redis
) -> None:
    q = make_queue(client)
    issue = Issue(REPO, 7, "t", "b", "2026-12-01T00:00:00Z", "x", "open")
    client.set(f"{q.stream}:watermark:{REPO}", "2026-12-22T00:00:00Z")  # nothing newer
    Poller(OneIssueReader(issue), q, [REPO]).poll_once()  # type: ignore[arg-type]
    assert flush(exporter) == []


# ---- the webhook path -----------------------------------------------------------------------


class MemoryQueue:
    def __init__(self) -> None:
        self.jobs: list[dict[str, str]] = []

    def claim_once(self, key: str, ttl_s: int = 0) -> bool:
        return True

    def enqueue(self, fields: dict[str, str], dedupe_key: str | None = None) -> bool:
        self.jobs.append(tracing.inject(fields))
        return True


def test_the_webhook_span_is_the_parent_the_job_carries(exporter: Memory) -> None:
    from fastapi import FastAPI

    app = FastAPI()
    mq = MemoryQueue()
    app.include_router(make_router(mq, "s3cret", frozenset({REPO})))  # type: ignore[arg-type]
    body = json.dumps(
        {
            "action": "opened",
            "repository": {"full_name": REPO},
            "issue": {
                "number": 5,
                "title": f"T {MARKER}",
                "body": f"B {MARKER}",
                "created_at": "2026-12-22T12:00:00Z",
                "updated_at": "2026-12-22T12:00:00Z",
            },
        }
    ).encode()
    r = TestClient(app).post(
        "/webhook/github",
        content=body,
        headers={
            "x-hub-signature-256": sign("s3cret", body),
            "x-github-event": "issues",
            "x-github-delivery": "d1",
            "content-type": "application/json",
        },
    )
    assert r.status_code == 202
    spans = {s.name: s for s in flush(exporter)}
    hook = spans["webhook.receive"]
    assert mq.jobs[0]["traceparent"].split("-")[1] == format(hook.context.trace_id, "032x")
    assert mq.jobs[0]["traceparent"].split("-")[2] == format(hook.context.span_id, "016x")


# ---- privacy (O2) and isolation (O5) --------------------------------------------------------


def every_string(spans: list[ReadableSpan]) -> str:
    out: list[Any] = []
    for s in spans:
        out += [s.name, dict(s.attributes or {}), s.status.description]
        for e in s.events:
            out += [e.name, dict(e.attributes or {})]
    return json.dumps(out, default=str)


def test_no_span_holds_the_issue_text_not_even_when_a_step_fails(
    exporter: Memory, client: redis.Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    q = make_queue(client)
    issue = Issue(REPO, 7, f"T {MARKER}", f"B {MARKER}", "2026-12-22T12:00:00Z", "x", "open")
    reader = OneIssueReader(issue)
    client.set(f"{q.stream}:watermark:{REPO}", "2026-12-01T00:00:00Z")
    Poller(reader, q, [REPO]).poll_once()  # type: ignore[arg-type]

    def boom(t: str, b: str) -> dict[str, Any]:
        raise ValueError(f"cannot parse {t} {b}")  # a message that holds the issue text

    monkeypatch.setattr(store, "save_result", lambda *a, **k: None)
    eng = TriageEngine(boom, lambda t, b: [], lambda t, b, n: [])
    w = Worker(q, reader, eng, Conn)  # type: ignore[arg-type]
    assert w.run_once(block_ms=200) == "error"
    spans = flush(exporter)
    blob = every_string(spans)
    assert MARKER not in blob
    failing = [s for s in spans if s.name == "triage.classify"][0]
    assert failing.attributes["error.type"] == "ValueError"  # type: ignore[index]
    assert failing.events == ()  # no recorded exception, so no message and no stack trace


def test_the_http_server_spans_hold_no_request_body(exporter: Memory) -> None:
    def connect() -> Any:
        raise RuntimeError("no database in this test")

    app = create_app(None, connect, purge_on_start=False, engine=fake_engine(), settings=Settings())

    @asynccontextmanager
    async def no_lifespan(_: Any) -> Any:
        yield

    app.router.lifespan_context = no_lifespan  # type: ignore[assignment]
    tracing.instrument_app(app)
    c = TestClient(app)
    assert (
        c.post("/triage", json={"title": f"T {MARKER}", "body": f"B {MARKER}"}).status_code == 200
    )
    c.get("/health")
    spans = flush(exporter)
    names = {s.name for s in spans}
    assert {"triage.classify", "triage.extract", "dup.search"} <= names
    assert MARKER not in every_string(spans)
    assert not any("/health" in str((s.attributes or {}).get("http.target", "")) for s in spans)


def test_an_exporter_that_fails_does_not_break_the_caller() -> None:
    class Failing(SpanExporter):
        def export(self, spans: Any) -> SpanExportResult:
            raise ConnectionError("collector down")

        def shutdown(self) -> None:
            return None

    tracing.setup("test", exporter=Failing())
    try:
        with tracing.span("x"):
            pass
        p = tracing.provider()
        assert p is not None
        p.force_flush()  # the failure stays inside the exporter thread
    finally:
        tracing.use_provider(None)
