"""Phase 7.2: write the Grafana dashboards as JSON (committed in deploy/observability/dashboards).

Grafana dashboards are JSON, which is long and unreadable to review by hand. The panels are listed
here as (title, queries, unit) and expanded into JSON, so a change is a few lines in this file.
Run:  python scripts/phase7/make_dashboards.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path("deploy/observability/dashboards")
DS = {"type": "prometheus", "uid": "prometheus"}


def panel(
    pid: int,
    title: str,
    queries: list[tuple[str, str]],
    x: int,
    y: int,
    w: int = 12,
    h: int = 8,
    unit: str = "short",
    kind: str = "timeseries",
    desc: str = "",
) -> dict[str, Any]:
    return {
        "id": pid,
        "type": kind,
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "targets": [
            {"refId": chr(65 + i), "expr": expr, "legendFormat": legend, "datasource": DS}
            for i, (expr, legend) in enumerate(queries)
        ],
    }


def dashboard(uid: str, title: str, panels: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "uid": uid,
        "title": title,
        "schemaVersion": 39,
        "version": 1,
        "editable": False,
        "refresh": "30s",
        "time": {"from": "now-6h", "to": "now"},
        "tags": ["issue-triage"],
        "panels": panels,
    }


def q(p: float, metric: str, by: str = "", window: str = "6h") -> str:
    group = f"le, {by}" if by else "le"
    return f"histogram_quantile({p}, sum by ({group}) (rate({metric}_bucket[{window}])))"


def _service_panels() -> list[dict[str, Any]]:
    return [
        panel(
            1,
            "Targets up (1 = scraped)",
            [("up", "{{job}}")],
            0,
            0,
            8,
            6,
            kind="stat",
            desc="One series per scraped process: api, worker, poller, prometheus.",
        ),
        panel(
            2,
            "Queue depth",
            [("triage_queue_depth", "{{state}}")],
            8,
            0,
            8,
            6,
            desc="stream = waiting or in flight, pending = delivered not acknowledged, dead = dead-lettered.",
        ),
        panel(
            3,
            "Seconds since the last job finished OK",
            [("time() - triage_worker_last_success_timestamp_seconds", "worker")],
            16,
            0,
            8,
            6,
            unit="s",
            desc="Grows while no issue arrives; read together with the queue depth.",
        ),
        panel(
            4,
            "Jobs per outcome (last 6 h)",
            [("sum by (outcome) (increase(triage_worker_jobs_total[1h]))", "{{outcome}} per hour")],
            0,
            6,
            12,
        ),
        panel(
            5,
            "Job duration p50 / p95",
            [
                (q(0.5, "triage_job_duration_seconds"), "p50"),
                (q(0.95, "triage_job_duration_seconds"), "p95"),
            ],
            12,
            6,
            12,
            unit="s",
            desc="Fetch, models, store and write back. The first job after a start includes loading the models.",
        ),
        panel(
            6,
            "Issue created to result stored, p50 / p95 by repository",
            [
                (q(0.5, "triage_e2e_seconds", "repo"), "p50 {{repo}}"),
                (q(0.95, "triage_e2e_seconds", "repo"), "p95 {{repo}}"),
            ],
            0,
            14,
            12,
            unit="s",
            desc="Includes the poll interval and the queue wait. Rule D5: median 30 s, p95 60 s.",
        ),
        panel(
            7,
            "Age of the newest issue seen",
            [("triage:ingest_lag_seconds", "{{repo}}")],
            12,
            14,
            12,
            unit="s",
            desc="Large on a quiet repository; not an error by itself.",
        ),
        panel(
            8,
            "Polls per outcome (per minute)",
            [("sum by (outcome) (rate(triage_polls_total[5m])) * 60", "{{outcome}}")],
            0,
            22,
            12,
        ),
        panel(
            9,
            "API requests per minute by path and status",
            [
                (
                    "sum by (path, status) (rate(triage_http_requests_total[5m])) * 60",
                    "{{path}} {{status}}",
                )
            ],
            12,
            22,
            12,
        ),
        panel(
            10,
            "API latency p95 by path",
            [(q(0.95, "triage_http_request_seconds", "path", "15m"), "{{path}}")],
            0,
            30,
            12,
            unit="s",
        ),
        panel(
            11,
            "Webhook deliveries and refusals (last 6 h)",
            [
                (
                    "sum by (outcome) (increase(triage_webhook_deliveries_total[1h]))",
                    "webhook {{outcome}}",
                ),
                ("increase(triage_rate_limited_total[1h])", "rate limited"),
                ("increase(triage_body_too_large_total[1h])", "body too large"),
            ],
            12,
            30,
            12,
        ),
    ]


def _relayout(panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Two columns, stat panels first row: keeps a split dashboard tidy without hand-set coordinates."""
    y = 0
    for i, p in enumerate(panels):
        col = i % 2
        p["gridPos"] = {"x": 12 * col, "y": y, "w": 12, "h": 8}
        if col == 1:
            y += 8
    return panels


def logs_panel(pid: int, title: str, expr: str, y: int) -> dict[str, Any]:
    ds = {"type": "loki", "uid": "loki"}
    return {
        "id": pid,
        "type": "logs",
        "title": title,
        "description": "Log lines carry trace_id=...; click it to open the trace in Tempo.",
        "datasource": ds,
        "gridPos": {"x": 0, "y": y, "w": 24, "h": 10},
        "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending"},
        "targets": [{"refId": "A", "expr": expr, "datasource": ds}],
    }


def service() -> dict[str, Any]:
    """Health of the processes and the HTTP surface (the queue and jobs are on the ingest board)."""
    keep = {1, 9, 10, 11}
    ps = _relayout([p for p in _service_panels() if p["id"] in keep])
    y = 8 * ((len(ps) + 1) // 2)
    ps.append(
        logs_panel(20, "Warnings and errors (all services)", '{level=~"warning|error|critical"}', y)
    )
    return dashboard("triage-service", "Triage service: health and API", ps)


def ingest() -> dict[str, Any]:
    """The path from GitHub to a stored result: queue, jobs, latency, polls, and the worker log."""
    keep = {2, 3, 4, 5, 6, 7, 8}
    ps = _relayout([p for p in _service_panels() if p["id"] in keep])
    y = 8 * ((len(ps) + 1) // 2)
    ps.append(
        logs_panel(21, "Worker and poller log", '{service=~"triage-worker|triage-poller"}', y)
    )
    return dashboard("triage-ingest", "Triage ingest: queue, jobs and latency", ps)


def model() -> dict[str, Any]:
    ps = [
        panel(
            1,
            "Suggested areas (last 6 h)",
            [
                (
                    'sum by (label) (increase(triage_predictions_total{target="area"}[6h]))',
                    "{{label}}",
                )
            ],
            0,
            0,
            12,
            kind="barchart",
        ),
        panel(
            2,
            "Predicted type (last 6 h)",
            [
                (
                    'sum by (label) (increase(triage_predictions_total{target="type"}[6h]))',
                    "{{label}}",
                )
            ],
            12,
            0,
            12,
            kind="barchart",
            desc="The type head is weak (macro-F1 about 0.37): shown, never applied.",
        ),
        panel(
            3,
            "Confidence p50 / p10 / p90",
            [
                (q(0.5, "triage_confidence", "target"), "p50 {{target}}"),
                (q(0.1, "triage_confidence", "target"), "p10 {{target}}"),
                (q(0.9, "triage_confidence", "target"), "p90 {{target}}"),
            ],
            0,
            8,
            12,
            desc="Top score per issue (area: highest area probability). A drift in this is Phase 8 material.",
        ),
        panel(
            4,
            "Issues with no suggested area (abstentions, last 6 h)",
            [
                ('increase(triage_abstentions_total{target="area"}[6h])', "abstained"),
                ('sum(increase(triage_predictions_total{target="type"}[6h]))', "issues predicted"),
            ],
            12,
            8,
            12,
        ),
    ]
    return dashboard("triage-model", "Triage model: predictions and confidence", ps)


def llm() -> dict[str, Any]:
    ps = [
        panel(
            1,
            "Cost, last 24 h (computed)",
            [("sum(increase(llm_cost_usd_total[24h]))", "USD")],
            0,
            0,
            6,
            6,
            unit="currencyUSD",
            kind="stat",
            desc="Computed from token counts and the list prices in configs/llm_prices.json; not an invoice.",
        ),
        panel(
            2,
            "Model calls, last 24 h",
            [("sum by (outcome) (increase(llm_requests_total[24h]))", "{{outcome}}")],
            6,
            0,
            6,
            6,
            kind="stat",
        ),
        panel(
            3,
            "Calls with no price row (cost not counted)",
            [("sum(increase(llm_unpriced_requests_total[24h]))", "unpriced")],
            12,
            0,
            6,
            6,
            kind="stat",
            desc="Should be 0. A non-zero value means a model is used that has no row in the price table.",
        ),
        panel(
            4,
            "Average cost per call, last 24 h",
            [
                (
                    'sum(increase(llm_cost_usd_total[24h])) / clamp_min(sum(increase(llm_requests_total{outcome="ok"}[24h])), 1)',
                    "USD per call",
                )
            ],
            18,
            0,
            6,
            6,
            unit="currencyUSD",
            kind="stat",
        ),
        panel(
            5,
            "Cost per hour by purpose",
            [("sum by (purpose) (increase(llm_cost_usd_total[1h]))", "{{purpose}}")],
            0,
            6,
            12,
            unit="currencyUSD",
        ),
        panel(
            6,
            "Tokens per hour by direction and purpose",
            [
                (
                    "sum by (direction, purpose) (increase(llm_tokens_total[1h]))",
                    "{{direction}} {{purpose}}",
                )
            ],
            12,
            6,
            12,
        ),
        panel(
            7,
            "Model call latency p50 / p95 by purpose",
            [
                (q(0.5, "llm_request_duration_seconds", "purpose", "24h"), "p50 {{purpose}}"),
                (q(0.95, "llm_request_duration_seconds", "purpose", "24h"), "p95 {{purpose}}"),
            ],
            0,
            14,
            12,
            unit="s",
            desc="Includes the client retries.",
        ),
        panel(
            8,
            "Answer requests per hour by status",
            [
                (
                    'sum by (status) (increase(triage_http_requests_total{path="/ask"}[1h]))',
                    "{{status}}",
                )
            ],
            12,
            14,
            12,
        ),
    ]
    return dashboard("triage-llm", "Triage LLM: tokens, cost and latency", ps)


def quality() -> dict[str, Any]:
    """Phase 8.2: live quality against the maintainers' labels, next to the offline score."""

    def band(target: str, window: str) -> list[tuple[str, str]]:
        sel = f'target="{target}", window="{window}"'
        return [
            (f'triage_live_macro_f1{{{sel}, stat="value"}}', "{{source}} macro-F1"),
            (f'triage_live_macro_f1{{{sel}, stat="low"}}', "{{source}} 95% low"),
            (f'triage_live_macro_f1{{{sel}, stat="high"}}', "{{source}} 95% high"),
            (f'triage_offline_macro_f1{{target="{target}"}}', "offline, whole test period"),
            (
                f'triage_offline_window_macro_f1{{target="{target}", window="{window}", stat="p2_5"}}',
                "offline, same-size windows: 2.5th percentile",
            ),
            (
                f'triage_offline_window_macro_f1{{target="{target}", window="{window}", stat="p97_5"}}',
                "offline, same-size windows: 97.5th percentile",
            ),
        ]

    note = (
        "Agreement with the maintainers' labels at the 3-day cutoff, not truth. replay = recent "
        "labelled issues run through the model now; live = issues the service triaged itself. "
        "A line is absent when the window has fewer than 30 scored issues. The two offline window "
        "lines are the range the same model scored on windows of this size in its test period: "
        "compare a live window with that range, not with the single whole-period number."
    )
    ps = [
        panel(1, "Area macro-F1, last 30 days", band("area", "30d"), 0, 0, desc=note),
        panel(2, "Type macro-F1, last 30 days", band("type", "30d"), 12, 0, desc=note),
        panel(3, "Area macro-F1, last 7 days", band("area", "7d"), 0, 8, desc=note),
        panel(4, "Type macro-F1, last 7 days", band("type", "7d"), 12, 8, desc=note),
        panel(
            5,
            "Issues scored and label coverage (30 days)",
            [
                ('triage_live_scored_issues{window="30d"}', "{{target}} {{source}} n"),
                ('triage_live_coverage{window="30d"} * 100', "{{target}} {{source}} % labelled"),
            ],
            0,
            16,
            desc="Coverage = share of scored issues that have a label of that kind at the cutoff.",
        ),
        panel(
            6,
            "Area precision@1 (30 days)",
            [('triage_live_area_precision_at_1{window="30d"}', "{{source}}")],
            12,
            16,
        ),
        panel(
            7,
            "Per-class F1, 30 days (classes with at least 10 true positives)",
            [('triage_live_class_f1{window="30d"}', "{{target}} {{label}} {{source}}")],
            0,
            24,
            w=24,
            kind="bargauge",
        ),
        panel(
            8,
            "Input drift: PSI of each feature, trailing 14 days against 2025-H1",
            [("triage_input_psi", "{{repo}} {{feature}}")],
            0,
            32,
            desc="A feature at PSI 0.2 or more counts as drifted; one drifted feature of ten is "
            "dataset drift; InputDrift fires after 3 consecutive daily verdicts. Absent until the "
            "window holds 100 issues.",
        ),
        panel(
            9,
            "Consecutive drift days and share of drifted features",
            [
                ("triage_input_drift_days", "{{repo}} consecutive days"),
                ("triage_input_drift_share * 10", "{{repo}} drifted features (of 10)"),
            ],
            12,
            32,
        ),
        panel(
            10,
            "Issues created today (UTC) against the burst threshold",
            [
                ("triage_issues_today", "{{repo}} today so far"),
                ("triage_issues_burst_threshold", "{{repo}} M0 threshold (28-day mean + 2 sd)"),
            ],
            0,
            40,
            desc="IssueBurst fires when today's count so far exceeds the threshold.",
        ),
    ]
    return dashboard("triage-quality", "Triage quality: live against offline", ps)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, d in {
        "service.json": service(),
        "ingest.json": ingest(),
        "model.json": model(),
        "llm.json": llm(),
        "quality.json": quality(),
    }.items():
        (OUT / name).write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("wrote", OUT / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
