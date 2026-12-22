"""Phase 7.5: logs that carry the trace id, shipped to Loki (decisions.md, rules O2, O5).

Two jobs:
1. Every log line gets `trace_id=<32 hex>` (or `-` outside a span), on stdout too, so a line seen in
   `docker logs` can be pasted into Grafana's Tempo search, and a trace can jump to its log lines.
2. A handler pushes the lines to Loki's HTTP push API from a background thread. Same isolation
   rule as spans (O5): the handler only appends to a bounded in-memory queue and never waits; when
   Loki is slow or down the queue fills and new lines are dropped (counted), the job is untouched.

What is logged is whatever the application logs through `logging`: ids, counts, outcomes. Issue
text is never logged by the application (rule O2; the canary scan of 7.3 covered all containers).
Exceptions are logged by the application with `logger.exception` only where it already did; the
handler does not add tracebacks to the Loki line (a traceback can quote input), only the type.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import urllib.request

from opentelemetry import trace

FORMAT = "%(asctime)s %(levelname)s %(name)s trace_id=%(trace_id)s %(message)s"


def current_trace_id() -> str:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else "-"


class TraceIdFilter(logging.Filter):
    """Adds `record.trace_id`; never rejects a record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = current_trace_id()
        return True


class LokiHandler(logging.Handler):
    """Batches records and POSTs them to Loki (`/loki/api/v1/push`, JSON). Labels are the few
    low-cardinality ones (service, level); the trace id stays in the line, not in a label."""

    def __init__(
        self,
        url: str,
        service: str,
        max_queue: int = 2000,
        batch: int = 100,
        interval: float = 2.0,
        timeout: float = 3.0,
    ) -> None:
        super().__init__(level=logging.INFO)
        self.url = url.rstrip("/") + "/loki/api/v1/push"
        self.service = service
        self.q: queue.Queue[tuple[str, str, str]] = queue.Queue(maxsize=max_queue)
        self.batch, self.interval, self.timeout = batch, interval, timeout
        self.dropped = 0
        self.sent = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="loki-push", daemon=True)
        self._t.start()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            etype = record.exc_info[0].__name__ if record.exc_info and record.exc_info[0] else ""
            # format a copy without the traceback: its text can quote the input that failed
            safe = logging.makeLogRecord({**record.__dict__, "exc_info": None, "exc_text": None})
            line = self.format(safe)
            if etype:
                line += f" exc_type={etype}"
            self.q.put_nowait((str(time.time_ns()), record.levelname.lower(), line))
        except queue.Full:
            self.dropped += 1
        except Exception:  # noqa: BLE001 (logging must never raise into the job)
            self.dropped += 1

    def _drain(self) -> list[tuple[str, str, str]]:
        items: list[tuple[str, str, str]] = []
        while len(items) < self.batch:
            try:
                items.append(self.q.get_nowait())
            except queue.Empty:
                break
        return items

    def _push(self, items: list[tuple[str, str, str]]) -> None:
        streams: dict[str, list[list[str]]] = {}
        for ts, level, line in items:
            streams.setdefault(level, []).append([ts, line])
        body = {
            "streams": [
                {"stream": {"service": self.service, "level": lvl}, "values": vals}
                for lvl, vals in streams.items()
            ]
        }
        req = urllib.request.Request(  # noqa: S310 (fixed internal URL from the environment)
            self.url,
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout):  # noqa: S310
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._stop.wait(self.interval)
            while True:
                items = self._drain()
                if not items:
                    break
                try:
                    self._push(items)
                    self.sent += len(items)
                except Exception:  # noqa: BLE001 (Loki down: drop this batch, keep running)
                    self.dropped += len(items)
                    break

    def close(self) -> None:
        self._stop.set()
        super().close()


def setup(service: str, root: logging.Logger | None = None) -> LokiHandler | None:
    """Stdout format with trace ids for every process; the Loki handler only when `LOKI_URL` is
    set and `TRACING` is not off. Returns the handler (None if not installed)."""
    root = root or logging.getLogger()
    root.setLevel(logging.INFO)
    f = TraceIdFilter()
    fmt = logging.Formatter(FORMAT)
    if not root.handlers:
        root.addHandler(logging.StreamHandler())
    for h in root.handlers:
        h.addFilter(f)
        h.setFormatter(fmt)
    url = os.environ.get("LOKI_URL", "")
    if not url or os.environ.get("TRACING", "on").lower() in ("off", "0", "false"):
        return None
    handler = LokiHandler(url, service)
    handler.addFilter(f)
    handler.setFormatter(fmt)
    root.addHandler(handler)
    return handler
