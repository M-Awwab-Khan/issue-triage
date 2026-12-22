"""Phase 7.4: tokens, computed cost and latency of model calls (rules O2, O4)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from prometheus_client import CollectorRegistry, generate_latest

from triage.serve.pipeline import Pipeline
from triage.service import llm_obs, tracing
from triage.service.obs import SAFE_LABEL_KEYS, LlmMetrics

MARKER = "ZEBRAMARKER8841"
PRICES = {"wiro:m1": (0.06, 0.36)}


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


def spans_of(mem: Memory) -> list[ReadableSpan]:
    p = tracing.provider()
    assert p is not None
    p.force_flush()
    return mem.spans


def text(reg: CollectorRegistry) -> str:
    return generate_latest(reg).decode()


def reply(model: str = "m1", pin: int = 1000, pout: int = 500) -> dict[str, Any]:
    return {
        "content": f"the reply mentions {MARKER}",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": pin, "completion_tokens": pout},
        "model": model,
        "seconds": 1.0,
    }


def make(
    rep: Any, prices: dict[str, tuple[float, float]] | None = None
) -> tuple[Any, LlmMetrics, CollectorRegistry]:
    reg = CollectorRegistry()
    m = LlmMetrics(reg)

    def fake(msgs: list[dict[str, str]], schema: dict[str, Any], name: str, mt: int) -> Any:
        if isinstance(rep, Exception):
            raise rep
        return rep

    return llm_obs.instrument(fake, m, PRICES if prices is None else prices), m, reg


# ---- cost and tokens --------------------------------------------------------------------------


def test_tokens_cost_and_latency_are_recorded_by_direction_and_purpose() -> None:
    llm, _, reg = make(reply())
    llm([{"role": "user", "content": "q"}], {}, "answer", 100)
    llm([{"role": "user", "content": "q"}], {}, "rewrite", 100)
    t = text(reg)
    assert 'llm_tokens_total{direction="input",provider="wiro",purpose="answer"} 1000.0' in t
    assert 'llm_tokens_total{direction="output",provider="wiro",purpose="answer"} 500.0' in t
    # 1000 * 0.06/1e6 + 500 * 0.36/1e6 = 0.00006 + 0.00018 = 0.00024 per call
    assert 'llm_cost_usd_total{provider="wiro",purpose="answer"} 0.00024' in t
    assert 'llm_requests_total{outcome="ok",provider="wiro",purpose="rewrite"} 1.0' in t
    assert 'llm_request_duration_seconds_count{provider="wiro",purpose="answer"} 1.0' in t


def test_a_model_without_a_price_row_adds_no_cost_and_is_counted() -> None:
    llm, _, reg = make(reply(model="unknown"))
    llm([], {}, "answer", 10)
    t = text(reg)
    assert 'llm_unpriced_requests_total{provider="wiro"} 1.0' in t
    assert 'llm_cost_usd_total{provider="wiro",purpose="answer"} 0.0' in t
    assert 'llm_tokens_total{direction="input",provider="wiro",purpose="answer"} 1000.0' in t


def test_an_error_reply_and_a_raising_client_are_counted_as_errors(exporter: Memory) -> None:
    llm, _, reg = make({"error": "HTTP 500", "model": "m1"})
    llm([], {}, "answer", 10)
    bad, _, reg2 = make(ConnectionError(f"cannot reach host with {MARKER}"))
    with pytest.raises(ConnectionError):
        bad([], {}, "rewrite", 10)
    assert 'llm_requests_total{outcome="error",provider="wiro",purpose="answer"} 1.0' in text(reg)
    assert 'llm_requests_total{outcome="error",provider="wiro",purpose="rewrite"} 1.0' in text(reg2)
    failing = [s for s in spans_of(exporter) if s.name == "llm.generate"][-1]
    assert failing.attributes["error.type"] == "ConnectionError"  # type: ignore[index]
    assert failing.events == ()  # the exception message (it held the canary) is not recorded


def test_split_usage_handles_odd_shapes() -> None:
    assert llm_obs.split_usage({"prompt_tokens": 5, "completion_tokens": 7}) == (5, 7)
    assert llm_obs.split_usage({"total_tokens": 9}) == (9, 0)
    assert llm_obs.split_usage({"prompt_tokens": -3, "completion_tokens": 2}) == (0, 2)
    assert llm_obs.split_usage(None) == (0, 0)
    assert llm_obs.split_usage({"prompt_tokens": "x"}) == (0, 0)


def test_the_price_table_in_the_repository_loads_and_a_bad_file_gives_none(tmp_path: Path) -> None:
    prices = llm_obs.load_prices()
    assert prices["wiro:alibaba/qwen-4-35b-a3b"] == (0.06, 0.36)
    bad = tmp_path / "p.json"
    bad.write_text("not json")
    assert llm_obs.load_prices(bad) == {}
    assert llm_obs.load_prices(tmp_path / "missing.json") == {}


# ---- spans and privacy ------------------------------------------------------------------------


def test_the_llm_span_has_tokens_and_cost_but_never_the_messages_or_the_reply(
    exporter: Memory,
) -> None:
    llm, _, reg = make(reply())
    llm([{"role": "user", "content": f"question {MARKER}"}], {"schema": MARKER}, "answer", 100)
    (s,) = [x for x in spans_of(exporter) if x.name == "llm.generate"]
    a = dict(s.attributes or {})
    assert a["llm.tokens.input"] == 1000 and a["llm.tokens.output"] == 500
    assert a["llm.cost_usd"] == pytest.approx(0.00024)
    assert a["llm.provider"] == "wiro" and a["llm.model"] == "m1" and a["prompt.version"] == "p3"
    blob = json.dumps([s.name, a, [dict(e.attributes or {}) for e in s.events]], default=str)
    assert MARKER not in blob and MARKER not in text(reg)


def test_llm_metric_label_names_stay_inside_the_allowlist() -> None:
    llm, _, reg = make(reply())
    llm([], {}, "answer", 10)
    llm([], {}, "something-new", 10)  # an unknown purpose is folded into "other"
    keys: set[str] = set()
    for fam in reg.collect():
        for s in fam.samples:
            keys |= set(s.labels)
    assert keys <= SAFE_LABEL_KEYS
    assert 'purpose="other"' in text(reg) and "something-new" not in text(reg)


# ---- in the answer pipeline -------------------------------------------------------------------


def test_the_pipeline_traces_retrieval_and_the_model_call_in_one_trace(exporter: Memory) -> None:
    llm, _, _ = make(reply())
    pipe = Pipeline(llm, llm_obs.traced_search(lambda q: ([], 0.0)), tau=0.5)
    with tracing.span("request"):
        events = list(
            pipe.stream("and how do I do it?", [{"role": "user", "text": "about signals"}])
        )
    assert events[-1]["event"] == "done" and events[-1]["reason"] == "low_confidence"
    by = {s.name: s for s in spans_of(exporter)}
    assert {"request", "rag.retrieve", "llm.generate"} <= set(by)
    assert len({by[n].context.trace_id for n in ("request", "rag.retrieve", "llm.generate")}) == 1
    assert by["rag.retrieve"].attributes["rag.chunks"] == 0  # type: ignore[index]
    assert by["llm.generate"].attributes["llm.purpose"] == "rewrite"  # type: ignore[index]
