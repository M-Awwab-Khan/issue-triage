"""Phase 7.2: metrics of the worker, the poller and the prediction side of the API (rules O2, O4).

No Redis or Postgres needed: the queue, the reader and the store are replaced by small fakes.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, generate_latest

from triage.serve.app import create_app
from triage.service import obs, store
from triage.service.core import TriageEngine
from triage.service.github_read import Issue, RateLimited
from triage.service.obs import (
    SAFE_LABEL_KEYS,
    PollerMetrics,
    PredictionMetrics,
    QueueCollector,
    WorkerMetrics,
)
from triage.service.poller import Poller
from triage.service.queue import Job
from triage.service.worker import Worker

MARKER = "ZEBRAMARKER8841"
REPO = "o/r"


def result(suggested: list[str] | None = None, top: float = 0.9) -> dict[str, Any]:
    sug = ["topic:core"] if suggested is None else suggested
    return {
        "areas": [{"label": "topic:core", "score": top}],
        "areas_suggested": sug,
        "type": {"label": "bug", "scores": {"bug": 0.8, "discussion": 0.2}},
        "models": {"label_model": "model_fp32.onnx"},
        "timings_ms": {"total": 1.0},
    }


def text(reg: CollectorRegistry) -> str:
    return generate_latest(reg).decode()


def label_keys(reg: CollectorRegistry) -> set[str]:
    keys: set[str] = set()
    for fam in reg.collect():
        for s in fam.samples:
            keys |= set(s.labels)
    return keys


# ---- predictions ------------------------------------------------------------------------------


def test_predictions_confidence_and_abstentions_are_counted() -> None:
    reg = CollectorRegistry()
    pm = PredictionMetrics(reg)
    pm.record(result())
    pm.record(result(suggested=[], top=0.2))
    t = text(reg)
    assert (
        'triage_predictions_total{label="topic:core",model_version="model_fp32.onnx",'
        'target="area"} 1.0' in t
    )
    assert (
        'triage_predictions_total{label="bug",model_version="model_fp32.onnx",target="type"} 2.0'
        in t
    )
    assert 'triage_abstentions_total{target="area"} 1.0' in t
    assert 'triage_confidence_count{target="area"} 2.0' in t
    assert 'triage_confidence_count{target="type"} 2.0' in t


def test_the_abstention_series_exists_before_the_first_issue() -> None:
    reg = CollectorRegistry()
    PredictionMetrics(reg)
    assert 'triage_abstentions_total{target="area"} 0.0' in text(reg)


# ---- the worker -------------------------------------------------------------------------------


class FakeQueue:
    def __init__(self, jobs: list[Job]) -> None:
        self.jobs = jobs
        self.acked: list[str] = []

    def next(self, consumer: str, block_ms: int = 1000) -> Job | None:
        return self.jobs.pop(0) if self.jobs else None

    def ack(self, job: Job) -> None:
        self.acked.append(job.message_id)

    def depth(self) -> dict[str, int]:
        return {"stream": len(self.jobs), "pending": 0, "dead": 0}


def issue(n: int, state: str = "open") -> Issue:
    return Issue(REPO, n, f"title {MARKER}", f"body {MARKER}", "2026-12-22T12:00:00Z", "x", state)


class FakeReader:
    def __init__(self, issues: dict[int, Issue], fail: bool = False) -> None:
        self.issues, self.fail = issues, fail

    def get_issue(self, repo: str, number: int) -> Issue | None:
        if self.fail:
            raise RuntimeError("boom")
        return self.issues.get(number)


class FakeEngine:
    def __init__(self) -> None:
        self.left_out: list[int | None] = []

    def run(self, title: str, body: str, issue_number: int | None = None) -> dict[str, Any]:
        self.left_out.append(issue_number)
        return result()


class Conn:
    def __enter__(self) -> Conn:
        return self

    def __exit__(self, *a: object) -> None:
        return None


def job(n: int) -> Job:
    f = {
        "repo": REPO,
        "issue_number": str(n),
        "source_stamp": "s",
        "created_at": "2026-12-22T12:00:00Z",
        "source": "poll",
    }
    return Job(f"{n}-0", f, 1)


def make_worker(
    monkeypatch: pytest.MonkeyPatch, jobs: list[Job], issues: dict[int, Issue], fail: bool = False
) -> tuple[Worker, WorkerMetrics]:
    monkeypatch.setattr(store, "save_result", lambda *a, **k: None)
    q = FakeQueue(jobs)
    wm = WorkerMetrics(q.depth)
    w = Worker(
        q,  # type: ignore[arg-type]
        FakeReader(issues, fail),  # type: ignore[arg-type]
        FakeEngine(),  # type: ignore[arg-type]
        Conn,
        metrics=wm,
    )
    return w, wm


def test_the_worker_counts_outcomes_times_jobs_and_records_the_end_to_end_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w, wm = make_worker(monkeypatch, [job(1), job(2), job(3)], {1: issue(1), 3: issue(3, "closed")})
    assert [w.run_once(), w.run_once(), w.run_once()] == ["ok", "skipped", "skipped"]
    t = text(wm.registry)
    assert 'triage_worker_jobs_total{outcome="ok"} 1.0' in t
    assert 'triage_worker_jobs_total{outcome="skipped"} 2.0' in t
    assert 'triage_worker_jobs_total{outcome="error"} 0.0' in t
    assert "triage_job_duration_seconds_count 3.0" in t
    assert f'triage_e2e_seconds_count{{repo="{REPO}"}} 1.0' in t  # only the stored result counts
    assert 'triage_predictions_total{label="topic:core"' in t
    assert "triage_worker_last_success_timestamp_seconds 1." in t


def test_a_failing_job_is_counted_as_an_error_and_not_acknowledged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w, wm = make_worker(monkeypatch, [job(1)], {1: issue(1)}, fail=True)
    assert w.run_once() == "error"
    assert w.queue.acked == []  # type: ignore[attr-defined]
    assert 'triage_worker_jobs_total{outcome="error"} 1.0' in text(wm.registry)


def test_queue_depth_is_read_at_scrape_time_and_survives_a_broken_queue() -> None:
    state = {"stream": 4, "pending": 1, "dead": 0}
    reg = CollectorRegistry()
    reg.register(QueueCollector(lambda: state))
    assert 'triage_queue_depth{state="stream"} 4.0' in text(reg)
    state["stream"] = 7
    assert 'triage_queue_depth{state="stream"} 7.0' in text(reg)

    def broken() -> dict[str, int]:
        raise ConnectionError("redis down")

    reg2 = CollectorRegistry()
    reg2.register(QueueCollector(broken))
    assert "triage_queue_depth{" not in text(reg2)  # no series, and the scrape did not raise


# ---- the poller -------------------------------------------------------------------------------


class PollQueue:
    stream = "triage:jobs"

    def __init__(self) -> None:
        self.store: dict[str, str] = {"triage:jobs:watermark:o/r": "2026-12-01T00:00:00Z"}
        self.queued: list[dict[str, str]] = []
        self.r = self

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def set(self, key: str, value: str) -> None:
        self.store[key] = value

    def enqueue(self, fields: dict[str, str], dedupe_key: str | None = None) -> bool:
        self.queued.append(fields)
        return True


class PollReader:
    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode

    def list_new_issues(
        self, repo: str, etag: str | None = None, per_page: int = 30
    ) -> tuple[list[Issue], str | None, bool]:
        if self.mode == "limited":
            raise RateLimited(30.0)
        if self.mode == "error":
            raise RuntimeError("x")
        return [issue(5)], 'W/"1"', True


def test_the_poller_counts_polls_new_issues_and_the_newest_issue_time() -> None:
    pm = PollerMetrics([REPO])
    q = PollQueue()
    p = Poller(PollReader(), q, [REPO], metrics=pm)  # type: ignore[arg-type]
    assert p.poll_once() == {REPO: 1}
    t = text(pm.registry)
    assert 'triage_polls_total{outcome="ok"} 1.0' in t
    assert f'triage_poller_enqueued_total{{repo="{REPO}"}} 1.0' in t
    assert f'triage_newest_issue_timestamp_seconds{{repo="{REPO}"}} 1.7' in t
    assert "triage_poller_last_success_timestamp_seconds 1." in t


@pytest.mark.parametrize(("mode", "outcome"), [("limited", "rate_limited"), ("error", "error")])
def test_poll_failures_are_counted_by_kind(mode: str, outcome: str) -> None:
    pm = PollerMetrics([REPO])
    Poller(PollReader(mode), PollQueue(), [REPO], metrics=pm).poll_once()  # type: ignore[arg-type]
    assert f'triage_polls_total{{outcome="{outcome}"}} 1.0' in text(pm.registry)


# ---- privacy (rule O2) -----------------------------------------------------------------------


def test_no_series_carries_a_label_outside_the_allowlist_and_no_issue_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w, wm = make_worker(monkeypatch, [job(1)], {1: issue(1)})
    w.run_once()
    pm = PollerMetrics([REPO])
    Poller(PollReader(), PollQueue(), [REPO], metrics=pm).poll_once()  # type: ignore[arg-type]
    for reg in (wm.registry, pm.registry):
        assert label_keys(reg) <= SAFE_LABEL_KEYS
        assert MARKER not in text(reg)


def test_the_api_metrics_hold_predictions_but_never_the_text_of_the_request() -> None:
    def labels(t: str, b: str) -> dict[str, Any]:
        r = result()
        return {k: r[k] for k in ("areas", "areas_suggested", "type")} | {
            "flags": {},
        }

    eng = TriageEngine(
        labels,
        lambda t, b: [{"label": "VERSION", "text": f"4.3 {MARKER}", "rule": "r"}],
        lambda t, b, n: [],
        models={"label_model": "model_fp32.onnx"},
    )

    def connect() -> Any:
        raise RuntimeError("no database in this test")

    app = create_app(None, connect, purge_on_start=False, engine=eng)

    @asynccontextmanager
    async def no_lifespan(_: Any) -> Any:
        yield

    app.router.lifespan_context = no_lifespan  # type: ignore[assignment]
    c = TestClient(app)
    assert (
        c.post("/triage", json={"title": f"T {MARKER}", "body": f"B {MARKER}"}).status_code == 200
    )
    body = c.get("/metrics").text
    assert 'triage_predictions_total{label="topic:core"' in body
    assert MARKER not in body


def test_parse_ts() -> None:
    assert obs.parse_ts("2026-12-22T12:00:00Z") == 1797940800.0
    assert obs.parse_ts("garbage") is None


def test_only_a_godot_issue_is_left_out_of_its_own_similar_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The index holds Godot issues, so issue 5 of another repository must not hide Godot's 5."""
    monkeypatch.setattr(store, "save_result", lambda *a, **k: None)
    q = FakeQueue([job(5)])
    eng = FakeEngine()
    wm = WorkerMetrics(q.depth)
    w = Worker(
        q,  # type: ignore[arg-type]
        FakeReader({5: issue(5)}),  # type: ignore[arg-type]
        eng,  # type: ignore[arg-type]
        lambda: Conn(),
        "c1",
        metrics=wm,
    )
    assert w.run_once() == "ok"
    assert eng.left_out == [None]  # REPO here is not godotengine/godot
    from triage.service.github_write import INDEX_REPO

    q2 = FakeQueue([Job("9-0", {**job(5).fields, "repo": INDEX_REPO}, 1)])
    eng2 = FakeEngine()
    w2 = Worker(
        q2,  # type: ignore[arg-type]
        FakeReader({5: Issue(INDEX_REPO, 5, "t", "b", "2026-12-22T12:00:00Z", "x", "open")}),  # type: ignore[arg-type]
        eng2,  # type: ignore[arg-type]
        lambda: Conn(),
        "c1",
        metrics=WorkerMetrics(q2.depth),
    )
    assert w2.run_once() == "ok"
    assert eng2.left_out == [5]
