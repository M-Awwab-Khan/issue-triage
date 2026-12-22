"""Phase 7.5: log lines carry the trace id and are shipped without ever blocking the job."""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider

from triage.service import logs, tracing


class _Sink(BaseHTTPRequestHandler):
    bodies: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        n = int(self.headers["content-length"])
        _Sink.bodies.append(json.loads(self.rfile.read(n)))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a: Any) -> None:  # silence
        pass


@pytest.fixture()
def sink():
    _Sink.bodies = []
    srv = HTTPServer(("127.0.0.1", 0), _Sink)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def _logger(handler: logging.Handler) -> logging.Logger:
    lg = logging.getLogger(f"test.logs.{id(handler)}")
    lg.setLevel(logging.INFO)
    lg.propagate = False
    lg.addHandler(handler)
    return lg


def _lines(sink_bodies: list[dict[str, Any]]) -> list[tuple[str, dict[str, str]]]:
    out = []
    for body in sink_bodies:
        for s in body["streams"]:
            out += [(v[1], s["stream"]) for v in s["values"]]
    return out


def test_line_carries_the_current_trace_id_and_dash_outside_a_span(sink: str) -> None:
    h = logs.LokiHandler(sink, "svc", interval=0.05)
    h.addFilter(logs.TraceIdFilter())
    h.setFormatter(logging.Formatter(logs.FORMAT))
    lg = _logger(h)
    provider = TracerProvider()
    tracing.use_provider(provider)
    try:
        with tracing.span("t") as s:
            tid = format(s.get_span_context().trace_id, "032x")
            lg.info("inside")
        lg.info("outside")
        for _ in range(100):
            if h.sent >= 2:
                break
            time.sleep(0.05)
    finally:
        tracing.use_provider(None)
        h.close()
    got = [line for line, _ in _lines(_Sink.bodies)]
    assert any(line.endswith(f"trace_id={tid} inside") for line in got)
    assert any("trace_id=- outside" in line for line, _ in _lines(_Sink.bodies))
    assert all(st["service"] == "svc" for _, st in _lines(_Sink.bodies))


def test_loki_down_never_blocks_and_counts_drops() -> None:
    h = logs.LokiHandler("http://127.0.0.1:9", "svc", max_queue=5, interval=0.05, timeout=0.2)
    lg = _logger(h)
    t0 = time.perf_counter()
    for i in range(200):
        lg.info("line %d", i)
    elapsed = time.perf_counter() - t0
    time.sleep(0.4)
    h.close()
    assert elapsed < 0.5  # 200 calls with nothing listening: they only append to a queue
    assert h.dropped > 0 and h.sent == 0


def test_exception_adds_the_type_name_not_the_message(sink: str) -> None:
    h = logs.LokiHandler(sink, "svc", interval=0.05)
    h.setFormatter(logging.Formatter("%(message)s"))
    lg = _logger(h)
    try:
        raise ValueError("SECRET-CANARY-TEXT")
    except ValueError:
        lg.exception("job failed")
    for _ in range(100):
        if h.sent:
            break
        time.sleep(0.05)
    h.close()
    text = json.dumps(_Sink.bodies)
    assert "exc_type=ValueError" in text
    assert "SECRET-CANARY-TEXT" not in text


def test_setup_without_url_adds_no_network_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOKI_URL", raising=False)
    root = logging.Logger("isolated")
    assert logs.setup("svc", root) is None
    assert root.handlers and all(
        any(isinstance(f, logs.TraceIdFilter) for f in h.filters) for h in root.handlers
    )


def test_setup_is_off_when_tracing_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOKI_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("TRACING", "off")
    assert logs.setup("svc", logging.Logger("isolated2")) is None
