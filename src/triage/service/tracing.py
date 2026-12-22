"""Phase 7.3: OpenTelemetry tracing (decisions.md, "Phase 7 design", rules O1, O2, O3, O5).

How one trace covers the whole path. A trace is a tree of spans that share a trace id. The webhook
handler (or the poller) makes a span, and `JobQueue.enqueue` writes that span's identity into the
job as a `traceparent` field (the W3C Trace Context format: version, trace id, span id, flags) plus
the enqueue time. The worker may run in another process much later; it reads the field back,
makes a `queue.wait` span that starts at the enqueue time, and runs the job under a `worker.job`
span that is a child of the same span. So webhook, queue wait, models and GitHub write are one tree.

What it deliberately does NOT do:
- No issue text in any span: attributes are ids, counts, sizes, versions, label names (rule O2).
  Exceptions are recorded by type name only, because an exception message can contain input.
- No Redis auto-instrumentation: the worker blocks on Redis once a second, which would create
  about 86,000 useless spans a day. The queue hop is traced by hand, as above.
- No effect on the job when the collector is down: spans leave through a bounded background queue
  (`BatchSpanProcessor`); when the queue is full spans are dropped, never waited for (rule O5).
- With `TRACING=off` (or no endpoint) nothing is installed: the tracer is a no-op and the job
  fields stay unchanged (rule O3 compares the two modes).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

log = logging.getLogger("triage.tracing")

TRACEPARENT = "traceparent"
ENQUEUED_NS = "enqueued_ns"
_propagator = TraceContextTextMapPropagator()
_provider: TracerProvider | None = None


def enabled() -> bool:
    return os.environ.get("TRACING", "on").lower() not in ("off", "0", "false")


def setup(service_name: str, exporter: SpanExporter | None = None) -> TracerProvider | None:
    """Install the tracer provider for this process. Returns None (and installs nothing) when
    tracing is off or no endpoint is configured. `exporter` is for tests."""
    global _provider
    if exporter is None:
        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
        if not enabled() or not endpoint:
            log.info("tracing off")
            return None
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        # a short timeout: a slow collector costs the background thread, never the job
        exporter = OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces", timeout=3)
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(
        BatchSpanProcessor(
            exporter,
            max_queue_size=2048,
            schedule_delay_millis=2000,
            export_timeout_millis=5000,
        )
    )
    _provider = provider
    log.info("tracing on service=%s", service_name)
    return provider


def use_provider(provider: TracerProvider | None) -> None:
    """Tests: route this module's spans to a provider of their own (None: back to no-op)."""
    global _provider
    _provider = provider


def provider() -> TracerProvider | None:
    return _provider


def tracer() -> trace.Tracer:
    return trace.get_tracer("triage", tracer_provider=_provider or trace.NoOpTracerProvider())


@contextmanager
def span(
    name: str,
    attributes: Mapping[str, Any] | None = None,
    context: Context | None = None,
    kind: SpanKind = SpanKind.INTERNAL,
) -> Iterator[Span]:
    """A span that records an exception by TYPE NAME only (never its message: it may hold input)."""
    with tracer().start_as_current_span(
        name,
        context=context,
        kind=kind,
        attributes=dict(attributes or {}),
        record_exception=False,
        set_status_on_exception=False,
    ) as s:
        try:
            yield s
        except Exception as e:
            s.set_status(Status(StatusCode.ERROR, type(e).__name__))
            s.set_attribute("error.type", type(e).__name__)
            raise


# ---- carrying the trace through the queue ----------------------------------------------------


def inject(fields: dict[str, str]) -> dict[str, str]:
    """`fields` plus the current span's identity, if there is a valid current span; otherwise
    `fields` unchanged (so tracing off leaves every job exactly as before)."""
    current = trace.get_current_span().get_span_context()
    if not current.is_valid:
        return fields
    carrier: dict[str, str] = {}
    _propagator.inject(carrier)
    return {**fields, TRACEPARENT: carrier[TRACEPARENT], ENQUEUED_NS: str(time.time_ns())}


def extract(fields: Mapping[str, str]) -> Context | None:
    """The context carried by a job, or None if it carries none."""
    tp = fields.get(TRACEPARENT)
    if not tp:
        return None
    ctx = _propagator.extract({TRACEPARENT: tp})
    return ctx if trace.get_current_span(ctx).get_span_context().is_valid else None


def record_queue_wait(fields: Mapping[str, str], ctx: Context) -> None:
    """A `queue.wait` span from the enqueue time to now, as a child of the enqueuing span."""
    try:
        start = int(fields.get(ENQUEUED_NS, ""))
    except ValueError:
        return
    s = tracer().start_span("queue.wait", context=ctx, start_time=start)
    s.end()


@contextmanager
def suppressed() -> Iterator[None]:
    """Run a block without creating spans (the poller's list calls: a trace per poll is noise)."""
    token = otel_context.attach(otel_context.set_value("suppress_instrumentation", True))
    try:
        yield
    finally:
        otel_context.detach(token)


# ---- auto-instrumentation --------------------------------------------------------------------


def instrument_app(app: Any) -> None:
    """FastAPI server spans (not for /health, /ready, /metrics, which Prometheus polls) and the
    libraries the service calls. Safe to call when tracing is off: it does nothing."""
    if _provider is None:
        return
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=_provider, excluded_urls="/health,/ready,/metrics"
    )
    instrument_libraries()


def instrument_libraries() -> None:
    """GitHub calls (httpx) and SQL (psycopg). Their spans carry the URL path and the statement
    text, never the request or response bodies."""
    if _provider is None:
        return
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.instrumentation.psycopg import PsycopgInstrumentor

    HTTPXClientInstrumentor().instrument(tracer_provider=_provider)
    PsycopgInstrumentor().instrument(tracer_provider=_provider)


def shutdown() -> None:
    """Flush what is queued (called on a clean exit; a hard stop loses at most two seconds)."""
    if _provider is not None:
        _provider.shutdown()
