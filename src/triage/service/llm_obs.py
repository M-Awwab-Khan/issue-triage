"""Phase 7.4: tokens, cost and latency of every model call (decisions.md, "Phase 7 design", O4, O9).

`instrument(llm, metrics)` wraps the pipeline's model function. Around each call it
- starts an `llm.generate` span with the provider, model, prompt version, purpose, token counts,
  computed cost and finish reason (never the messages and never the reply: rule O2);
- adds the token counts and the computed cost to Prometheus counters and the duration to a
  histogram.

Cost is COMPUTED from the token counts and a price table kept in the repository
(`configs/llm_prices.json`), not read from the provider's invoice or from the `cost` field of the
reply (that field was sometimes empty, see results.md). A model with no price row adds no cost
and is counted in `llm_unpriced_requests_total`, so a missing price is visible, not silently zero.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from triage.rag import answer as ans
from triage.service import tracing
from triage.service.obs import LlmMetrics

log = logging.getLogger("triage.llm")

ROOT = Path(__file__).resolve().parents[3]
PRICES_PATH = ROOT / "configs" / "llm_prices.json"
PROVIDER = "wiro"
# purpose (the `name` the pipeline passes) -> prompt version, recorded on the span
PROMPT_VERSIONS = {"rewrite": "r1", "answer": ans.PROMPT_VERSION}


def load_prices(path: Path = PRICES_PATH) -> dict[str, tuple[float, float]]:
    """{"provider:model": (input USD per million tokens, output USD per million tokens)}."""
    try:
        raw = json.loads(path.read_text("utf-8"))["prices"]
    except (OSError, ValueError, KeyError):
        log.warning("no usable price table at %s: costs will not be computed", path)
        return {}
    return {
        k: (float(v["input_per_million_usd"]), float(v["output_per_million_usd"]))
        for k, v in raw.items()
    }


def split_usage(usage: Mapping[str, Any] | None) -> tuple[int, int]:
    """(input, output) tokens from the service's `usage`; unknown or negative counts become 0."""
    u = usage or {}
    p, c = u.get("prompt_tokens"), u.get("completion_tokens")
    if isinstance(p, int) and isinstance(c, int):
        return max(p, 0), max(c, 0)
    total = u.get("total_tokens")  # only a total reported: counted as input, outputs unknown (0)
    return (max(total, 0) if isinstance(total, int) else 0), 0


def cost_usd(
    model_key: str, tokens_in: int, tokens_out: int, prices: dict[str, tuple[float, float]]
) -> float | None:
    row = prices.get(model_key)
    if row is None:
        return None
    return (tokens_in * row[0] + tokens_out * row[1]) / 1_000_000


def traced_search(search: Any) -> Any:
    """Wrap the pipeline's search function in a `rag.retrieve` span (query length, chunks, top
    score; never the query text). Done here, around the callable, so the answer pipeline's own
    code stays untouched: its behaviour is guarded by the eval gate (eval/watch.yaml)."""

    def wrapped(query: str) -> Any:
        with tracing.span("rag.retrieve", {"rag.query_chars": len(query)}) as sp:
            chunks, score = search(query)
            sp.set_attribute("rag.chunks", min(len(chunks), ans.K))
            sp.set_attribute("rag.top_score", round(float(score), 4))
            return chunks, score

    return wrapped


def instrument(
    llm: Any,
    metrics: LlmMetrics,
    prices: dict[str, tuple[float, float]] | None = None,
    provider: str = PROVIDER,
) -> Any:
    table = load_prices() if prices is None else prices

    def wrapped(msgs: list[dict[str, str]], schema: dict[str, Any], name: str, mt: int) -> Any:
        purpose = name if name in PROMPT_VERSIONS else "other"
        t0 = time.perf_counter()
        with tracing.span(
            "llm.generate",
            {
                "llm.provider": provider,
                "llm.purpose": purpose,
                "prompt.version": PROMPT_VERSIONS.get(name, ""),
                "llm.max_tokens": mt,
            },
        ) as sp:
            try:
                rep = llm(msgs, schema, name, mt)
            except Exception:
                metrics.record(provider, "", purpose, "error", time.perf_counter() - t0, 0, 0, None)
                raise
            seconds = time.perf_counter() - t0
            model = str(rep.get("model", ""))
            tin, tout = split_usage(rep.get("usage"))
            cost = cost_usd(f"{provider}:{model}", tin, tout, table)
            outcome = "error" if "error" in rep else "ok"
            sp.set_attribute("llm.model", model)
            sp.set_attribute("llm.tokens.input", tin)
            sp.set_attribute("llm.tokens.output", tout)
            sp.set_attribute("llm.outcome", outcome)
            if rep.get("finish_reason"):
                sp.set_attribute("llm.finish_reason", str(rep["finish_reason"]))
            if cost is not None:
                sp.set_attribute("llm.cost_usd", cost)
                sp.set_attribute("llm.cost_basis", "computed from list prices")
            metrics.record(provider, model, purpose, outcome, seconds, tin, tout, cost)
            return rep

    return wrapped
