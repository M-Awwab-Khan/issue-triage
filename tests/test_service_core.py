"""Phase 6.2 tests: rules D4 (limits, degraded health), D8 (no issue text stored), the core.

The API tests use a fake engine and fake pipeline. The store tests need Postgres and skip
without it;
one smoke test runs the real models and skips when the model files are missing.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from triage.serve.app import create_app
from triage.service import health, store
from triage.service.core import TriageEngine
from triage.service.http import KeyedRateLimiter, Settings

MARKER = "ZEBRAMARKER8841"  # a string that appears in the issue text and must not appear in results


def fake_labels(title: str, body: str) -> dict[str, Any]:
    return {
        "areas": [{"label": "topic:core", "score": 0.9}],
        "areas_suggested": ["topic:core"],
        "type": {"label": "bug", "scores": {"bug": 0.8, "discussion": 0.1}},
        "flags": {"crash": {"score": 0.7, "on": True}},
    }


def fake_fields(title: str, body: str) -> list[dict[str, Any]]:
    return [{"label": "VERSION", "text": "4.3", "rule": "r"}]


def fake_similar(title: str, body: str, exclude: int | None) -> list[dict[str, Any]]:
    return [{"issue_number": 42, "similarity": 0.88, "snippet": f"text with {MARKER}"}]


def engine() -> TriageEngine:
    return TriageEngine(fake_labels, fake_fields, fake_similar, models={"label_model": "x"})


def app_with(
    eng: TriageEngine | None = None,
    settings: Settings | None = None,
    checks: dict[str, health.Check] | None = None,
) -> TestClient:
    def connect() -> Any:  # never used by these routes
        raise RuntimeError("no database in this test")

    app = create_app(
        None, connect, purge_on_start=False, engine=eng, settings=settings, checks=checks
    )
    app.router.lifespan_context = _no_lifespan  # type: ignore[assignment]
    return TestClient(app)


from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def _no_lifespan(_: Any) -> Any:
    yield


# ---- the core ---------------------------------------------------------------------------------


def test_the_result_holds_model_outputs_and_never_the_issue_text() -> None:
    res = engine().run(f"Crash {MARKER}", f"Details {MARKER} and more")
    dumped = json.dumps(res)
    assert MARKER not in dumped  # not the title, not the body, not the similar-issue snippet
    assert res["areas_suggested"] == ["topic:core"]
    assert res["similar"] == [{"issue_number": 42, "similarity": 0.88}]
    assert "weak" in res["type"]["note"] and set(res["timings_ms"]) == {
        "labels",
        "fields",
        "similar",
        "total",
    }


def test_the_similar_search_gets_the_title_the_start_of_the_body_and_the_issue_to_leave_out() -> (
    None
):
    seen: list[tuple[str, str, int | None]] = []
    eng = TriageEngine(fake_labels, fake_fields, lambda t, b, n: seen.append((t, b, n)) or [])
    eng.run("T", "b" * 9000, 77)
    title, body, own = seen[0]
    assert title == "T" and body == "b" * 6000 and own == 77
    eng.run("T", "x")
    assert seen[1][2] is None


def test_the_result_names_the_index_the_similar_search_read() -> None:
    from triage.dedup.serve import IndexInfo

    eng = TriageEngine(
        fake_labels,
        fake_fields,
        fake_similar,
        models={"similar_model": "m"},
        index_info=lambda: IndexInfo("m", "2026-12-13", 64806),
    )
    models = eng.run("T", "b")["models"]
    assert models["similar_model"] == "m"
    assert models["similar_index"] == {"built_from": "2026-12-13", "size": 64806}


# ---- the endpoints ----------------------------------------------------------------------------


def test_triage_endpoint_returns_the_result_and_validates_input() -> None:
    c = app_with(engine())
    ok = c.post("/triage", json={"title": "Crash", "body": "x"})
    assert ok.status_code == 200 and ok.json()["areas_suggested"] == ["topic:core"]
    assert c.post("/triage", json={"title": ""}).status_code == 422
    assert c.post("/triage", json={"title": "t" * 301}).status_code == 422
    assert c.post("/triage", json={"title": "t", "body": "b" * 20_001}).status_code == 422
    assert c.post("/triage", json={"body": "no title"}).status_code == 422


def test_triage_without_an_engine_is_503_and_an_engine_error_is_generic() -> None:
    assert app_with(None).post("/triage", json={"title": "t"}).status_code == 503

    def boom(t: str, b: str) -> dict[str, Any]:
        raise RuntimeError(f"secret detail {MARKER}")

    bad = TriageEngine(boom, fake_fields, fake_similar)
    r = app_with(bad).post("/triage", json={"title": "t"})
    assert r.status_code == 500 and MARKER not in r.text and "secret" not in r.text


def test_oversized_bodies_are_refused_before_any_work() -> None:
    c = app_with(engine(), Settings(max_body_bytes=1000))
    big = c.post("/triage", content=b"x" * 5000, headers={"content-type": "application/json"})
    assert big.status_code == 413

    # no Content-Length (chunked): counted as the bytes arrive
    def chunks() -> Iterator[bytes]:
        for _ in range(10):
            yield b"y" * 500

    chunked = c.post("/triage", content=chunks(), headers={"content-type": "application/json"})
    assert chunked.status_code == 413
    assert c.post("/triage", json={"title": "ok"}).status_code == 200


def test_the_rate_limit_refuses_with_429_and_recovers() -> None:
    now = [0.0]
    limiter = KeyedRateLimiter(3, 60.0, lambda: now[0])
    assert [limiter.retry_after("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert limiter.retry_after("a") > 0 and limiter.retry_after("b") == 0.0  # per client
    now[0] = 61.0
    assert limiter.retry_after("a") == 0.0  # the window has passed


def test_rate_limit_through_the_app_exempts_health_and_metrics() -> None:
    c = app_with(engine(), Settings(rate_per_minute=2))
    codes = [c.post("/triage", json={"title": "t"}).status_code for _ in range(4)]
    assert codes == [200, 200, 429, 429]
    refused = c.post("/triage", json={"title": "t"})
    assert refused.headers["retry-after"].isdigit()
    for path in ("/health", "/ready", "/metrics"):
        assert c.get(path).status_code in (200, 503)  # never 429


def test_the_forwarded_header_is_trusted_only_when_configured() -> None:
    hdr = {"x-forwarded-for": "203.0.113.9"}
    plain = app_with(engine(), Settings(rate_per_minute=1))
    plain.post("/triage", json={"title": "t"}, headers=hdr)
    assert (
        plain.post(
            "/triage", json={"title": "t"}, headers={"x-forwarded-for": "198.51.100.1"}
        ).status_code
        == 429
    )
    proxied = app_with(engine(), Settings(rate_per_minute=1, trust_proxy=True))
    proxied.post("/triage", json={"title": "t"}, headers=hdr)
    other = proxied.post(
        "/triage", json={"title": "t"}, headers={"x-forwarded-for": "198.51.100.1"}
    )
    assert other.status_code == 200  # a different client behind the proxy


def test_health_degrades_instead_of_crashing_when_a_model_file_is_missing(tmp_path: Path) -> None:
    present = tmp_path / "there.onnx"
    present.write_text("x")
    checks = {
        "label_model": health.file_check(present),
        "docs": health.file_check(tmp_path / "gone.npz"),
    }
    c = app_with(engine(), checks=checks)
    h = c.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "degraded"
    assert h.json()["checks"] == {"label_model": "ok", "docs": "missing file: gone.npz"}
    assert c.get("/ready").status_code == 503
    # the process is still serving
    assert c.post("/triage", json={"title": "t"}).status_code == 200
    present_all = {"label_model": health.file_check(present)}
    assert app_with(engine(), checks=present_all).get("/ready").status_code == 200


def test_database_check_reports_the_type_not_the_message() -> None:
    def connect() -> Any:
        raise ConnectionError("password=hunter2 host=10.0.0.5")

    out = health.database_check(connect)()
    assert "ConnectionError" in out and "hunter2" not in out


def test_metrics_count_requests_by_path_and_status() -> None:
    c = app_with(engine(), Settings(max_body_bytes=1000))
    c.post("/triage", json={"title": "t"})
    c.post("/triage", content=b"x" * 5000, headers={"content-type": "application/json"})
    text = c.get("/metrics").text
    assert 'triage_http_requests_total{method="POST",path="/triage",status="200"} 1.0' in text
    assert 'path="/triage",status="413"' in text
    assert (
        "triage_body_too_large_total 1.0" in text and 'triage_jobs_total{outcome="ok"} 1.0' in text
    )
    assert "triage_http_request_seconds_bucket" in text


def test_unknown_paths_do_not_create_unbounded_metric_labels() -> None:
    c = app_with(engine())
    for i in range(5):
        c.get(f"/nope-{i}")
    assert 'path="other"' in c.get("/metrics").text and "nope-3" not in c.get("/metrics").text


# ---- Postgres: the results table (D8) ---------------------------------------------------------


@pytest.fixture
def conn() -> Iterator[Any]:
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
        c.execute("DELETE FROM triage_results WHERE repo = 'test/repo'")
        c.commit()
        yield c
        c.execute("DELETE FROM triage_results WHERE repo = 'test/repo'")
        c.commit()


def test_a_stored_row_has_no_issue_text_and_a_rerun_leaves_one_row(conn: Any) -> None:
    res = engine().run(f"Title {MARKER}", f"Body {MARKER}")
    assert store.save_result(conn, "test/repo", 7, "2026-01-01T00:00:00Z", res) is True
    assert store.save_result(conn, "test/repo", 7, "2026-01-01T00:00:00Z", res) is False
    n = conn.execute("SELECT count(*) FROM triage_results WHERE repo = 'test/repo'").fetchone()[0]
    assert n == 1
    row = conn.execute(
        "SELECT repo::text || result::text FROM triage_results WHERE repo='test/repo'"
    )
    assert MARKER not in row.fetchone()[0]
    sql = "SELECT column_name FROM information_schema.columns WHERE table_name = 'triage_results'"
    cols = {r[0] for r in conn.execute(sql)}
    assert cols == {"id", "repo", "issue_number", "source_stamp", "result", "created_at"}
    got = store.latest(conn, "test/repo", 7)
    assert got is not None and got["result"]["areas_suggested"] == ["topic:core"]
    # an edited issue (new stamp) is a new row
    assert store.save_result(conn, "test/repo", 7, "2026-01-02T00:00:00Z", res) is True


def test_retention_purges_old_results_and_keeps_new_ones(conn: Any) -> None:
    res = engine().run("t", "b")
    store.save_result(conn, "test/repo", 1, "old", res)
    store.save_result(conn, "test/repo", 2, "new", res)
    conn.execute(
        "UPDATE triage_results SET created_at = now() - interval '31 days' "
        "WHERE repo = 'test/repo' AND issue_number = 1"
    )
    conn.commit()
    assert store.purge_older_than(conn, 30) >= 1
    assert (
        store.latest(conn, "test/repo", 1) is None
        and store.latest(conn, "test/repo", 2) is not None
    )


# ---- the real models --------------------------------------------------------------------------


def test_real_engine_smoke() -> None:
    from triage.mcp_server.labels import onnx_path

    similar = Path("data/interim/dedup")
    if (
        not onnx_path().exists()
        or not (similar / "similar_index.npz").exists()
        or not (similar / "minilm-ft-s42.pt").exists()
    ):
        pytest.skip("model files not available")
    res = TriageEngine.from_real().run(
        "Editor crashes when I rotate a Node3D",
        "Godot v4.3.stable on Windows 11, Vulkan. The editor crashes with a null pointer when "
        f"rotating a Node3D in the 3D viewport. {MARKER}",
    )
    assert res["areas"] and res["areas_suggested"] and res["similar"]
    assert any(f["label"] == "VERSION" for f in res["fields"])
    assert res["models"]["similar_model"] == "minilm-ft-s42"
    assert res["models"]["similar_index"]["size"] > 60000
    assert MARKER not in json.dumps(res)
