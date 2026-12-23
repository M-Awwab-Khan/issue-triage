"""Phase 7.2: Prometheus metrics for the worker, the poller and the prediction side of the API
(decisions.md, "Phase 7 design", rules O2 and O4).

Privacy (O2): labels are drawn from small fixed sets (area names, type names, outcomes, the
configured repositories). Never an issue number, a title, a body or a user name, so the series
count stays bounded and no issue text can reach Prometheus. `SAFE_LABEL_KEYS` is what a test
checks every series against.

The worker and the poller are separate processes, so each serves its own registry on a small HTTP
port inside the Compose network (not published to the host); Prometheus scrapes them by name.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    start_http_server,
)
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

log = logging.getLogger("triage.obs")

# The only label names any series of ours may carry (rule O2).
SAFE_LABEL_KEYS = frozenset(
    {"target", "label", "model_version", "outcome", "repo", "source", "state", "path", "method"}
    | {"provider", "direction", "purpose"}
    | {"status", "le", "quantile"}
    | {"window", "stat"}
    | {"feature"}  # a drift feature name: a fixed list of ten
    # Rule O2 amended for one series only (decisions.md 8.3b + 8.4b): triage_burst_detail carries
    # counts and issue links (a public repository and a number), only while a burst is active.
    | {"observed", "expected", "issues"}
)

CONFIDENCE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
# a job is a fraction of a second warm and tens of seconds cold (the first one loads the models)
JOB_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80)
# issue created -> result stored: seconds to minutes
E2E_BUCKETS = (1, 2, 5, 10, 20, 30, 60, 120, 300, 900, 3600)


def parse_ts(ts: str) -> float | None:
    """GitHub timestamps such as 2026-12-22T12:59:21Z as epoch seconds, or None if unreadable."""
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except (ValueError, AttributeError):
        return None


class PredictionMetrics:
    """What the models said, as counters and a histogram. Used by the worker and the API."""

    def __init__(self, registry: CollectorRegistry) -> None:
        self.predictions = Counter(
            "triage_predictions_total",
            "Predicted labels (areas: the suggested ones; type: the top class)",
            ["target", "label", "model_version"],
            registry=registry,
        )
        self.confidence = Histogram(
            "triage_confidence",
            "Top score of the prediction (area: highest area probability; type: top class)",
            ["target"],
            buckets=CONFIDENCE_BUCKETS,
            registry=registry,
        )
        self.abstentions = Counter(
            "triage_abstentions_total",
            "Issues for which the model suggested no area",
            ["target"],
            registry=registry,
        )
        # make the series exist (at zero) before the first issue, so a dashboard is never empty
        self.abstentions.labels("area")

    def record(self, result: dict[str, Any]) -> None:
        version = str(result.get("models", {}).get("label_model", "unknown"))
        suggested = result.get("areas_suggested") or []
        for label in suggested:
            self.predictions.labels("area", str(label), version).inc()
        if not suggested:
            self.abstentions.labels("area").inc()
        areas = result.get("areas") or []
        if areas:
            self.confidence.labels("area").observe(float(areas[0]["score"]))
        typ = result.get("type") or {}
        if typ.get("label"):
            self.predictions.labels("type", str(typ["label"]), version).inc()
            scores = typ.get("scores") or {}
            if scores:
                self.confidence.labels("type").observe(float(max(scores.values())))


class LlmMetrics:
    """Tokens, computed cost and latency of model calls (Phase 7.4). Labels: provider, purpose
    (rewrite, answer, other), direction (input, output), outcome (ok, error): all fixed sets."""

    def __init__(self, registry: CollectorRegistry, providers: tuple[str, ...] = ("wiro",)) -> None:
        self.tokens = Counter(
            "llm_tokens_total",
            "Tokens sent to and received from the model",
            ["provider", "direction", "purpose"],
            registry=registry,
        )
        self.cost = Counter(
            "llm_cost_usd_total",
            "Cost in US dollars COMPUTED from token counts and list prices (not an invoice)",
            ["provider", "purpose"],
            registry=registry,
        )
        self.requests = Counter(
            "llm_requests_total",
            "Model calls",
            ["provider", "purpose", "outcome"],
            registry=registry,
        )
        self.seconds = Histogram(
            "llm_request_duration_seconds",
            "Time of one model call, retries inside the client included",
            ["provider", "purpose"],
            buckets=(0.5, 1, 2, 3, 5, 8, 13, 21, 34, 60, 120),
            registry=registry,
        )
        self.unpriced = Counter(
            "llm_unpriced_requests_total",
            "Calls whose model has no row in the price table (their cost is not counted)",
            ["provider"],
            registry=registry,
        )
        for p in providers:  # series at zero, so dashboards and rate() have something to read
            self.unpriced.labels(p)
            for purpose in ("rewrite", "answer"):
                self.cost.labels(p, purpose)
                self.seconds.labels(p, purpose)
                for d in ("input", "output"):
                    self.tokens.labels(p, d, purpose)
                for o in ("ok", "error"):
                    self.requests.labels(p, purpose, o)

    def record(
        self,
        provider: str,
        model: str,
        purpose: str,
        outcome: str,
        seconds: float,
        tokens_in: int,
        tokens_out: int,
        cost: float | None,
    ) -> None:
        self.requests.labels(provider, purpose, outcome).inc()
        self.seconds.labels(provider, purpose).observe(seconds)
        self.tokens.labels(provider, "input", purpose).inc(tokens_in)
        self.tokens.labels(provider, "output", purpose).inc(tokens_out)
        if cost is not None:
            self.cost.labels(provider, purpose).inc(cost)
        elif outcome == "ok":
            self.unpriced.labels(provider).inc()


class QueueCollector(Collector):
    """Reads the queue depth when Prometheus scrapes, so the value is never stale."""

    def __init__(self, depth: Callable[[], dict[str, int]]) -> None:
        self.depth = depth

    def collect(self) -> Iterable[GaugeMetricFamily]:
        g = GaugeMetricFamily(
            "triage_queue_depth",
            "Jobs by state: stream (waiting or in flight), pending (delivered, not acknowledged), "
            "dead (dead-lettered)",
            labels=["state"],
        )
        try:
            for state, n in self.depth().items():
                g.add_metric([state], n)
        except Exception as e:  # Redis down: report nothing rather than fail the scrape
            log.warning("queue depth unavailable: %s", type(e).__name__)
        yield g


class WorkerMetrics:
    def __init__(self, depth: Callable[[], dict[str, int]]) -> None:
        self.registry = CollectorRegistry()
        self.prediction = PredictionMetrics(self.registry)
        self.jobs = Counter(
            "triage_worker_jobs_total",
            "Jobs handled",
            ["outcome"],
            registry=self.registry,
        )
        for outcome in ("ok", "skipped", "error"):
            self.jobs.labels(outcome)
        self.job_seconds = Histogram(
            "triage_job_duration_seconds",
            "Time to handle one job (fetch, models, store, write back)",
            buckets=JOB_BUCKETS,
            registry=self.registry,
        )
        self.e2e = Histogram(
            "triage_e2e_seconds",
            "Issue created_at to result stored (includes queue wait and the poll interval)",
            ["repo"],
            buckets=E2E_BUCKETS,
            registry=self.registry,
        )
        self.last_ok = Gauge(
            "triage_worker_last_success_timestamp_seconds",
            "Unix time of the last job that completed",
            registry=self.registry,
        )
        self.registry.register(QueueCollector(depth))

    def job_done(self, outcome: str, seconds: float) -> None:
        self.jobs.labels(outcome).inc()
        self.job_seconds.observe(seconds)
        if outcome == "ok":
            self.last_ok.set(time.time())

    def stored(self, repo: str, created_at: str, result: dict[str, Any]) -> None:
        """Called after a result is stored: predictions, and the end-to-end time."""
        self.prediction.record(result)
        t0 = parse_ts(created_at)
        if t0 is not None:
            self.e2e.labels(repo).observe(max(time.time() - t0, 0.0))


class PollerMetrics:
    def __init__(self, repos: list[str]) -> None:
        self.registry = CollectorRegistry()
        self.polls = Counter(
            "triage_polls_total", "Polls by outcome", ["outcome"], registry=self.registry
        )
        for outcome in ("ok", "rate_limited", "error"):
            self.polls.labels(outcome)
        self.queued = Counter(
            "triage_poller_enqueued_total",
            "New issues the poller queued",
            ["repo"],
            registry=self.registry,
        )
        self.newest_ts = Gauge(
            "triage_newest_issue_timestamp_seconds",
            "Creation time (Unix) of the newest issue seen; Prometheus computes the lag as "
            "time() minus this (rule triage:ingest_lag_seconds), so it keeps growing between polls",
            ["repo"],
            registry=self.registry,
        )
        self.last_poll = Gauge(
            "triage_poller_last_success_timestamp_seconds",
            "Unix time of the last poll that reached GitHub",
            registry=self.registry,
        )
        for r in repos:
            self.queued.labels(r)

    def newest_seen(self, repo: str, created_at: str) -> None:
        t = parse_ts(created_at)
        if t is not None:
            self.newest_ts.labels(repo).set(t)


def serve(registry: CollectorRegistry, port: int) -> None:
    """Expose a registry on 0.0.0.0:<port> inside the container network (not published)."""
    start_http_server(port, registry=registry)  # noqa: S104 - container network only
    log.info("metrics on :%d", port)
