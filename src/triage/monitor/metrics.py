"""Phase 8.2: Prometheus gauges for live quality (rules L2, L3, L5).

Series are replaced as a whole on every update: a value that is no longer publishable (too few
issues, rule L3) disappears instead of staying at its old number. `source` is always present, so a
replayed number can never be read as a prospective one (rule L5). Labels come from a fixed set.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Gauge

from triage.monitor.scoring import Score, publishable_classes

# offline reference values of the served model (results.md, Phase 2 final run, test period 2025 on)
OFFLINE_MACRO_F1 = {"area": 0.670, "type": 0.371}
# range of the same macro-F1 over windows of the same size (scripts/phase8/l1_full.py)
BAND_PATH = Path(__file__).resolve().parents[3] / "configs" / "reference_band.json"


class LiveQualityMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.macro = Gauge(
            "triage_live_macro_f1",
            "Live macro-F1 against maintainers' labels at the 3-day cutoff; stat is value, low or "
            "high (bootstrap 95% interval); absent below 30 scored issues",
            ["target", "source", "window", "stat"],
            registry=r,
        )
        self.p_at_1 = Gauge(
            "triage_live_area_precision_at_1",
            "Share of area-labelled issues whose top suggested area is a true area",
            ["source", "window"],
            registry=r,
        )
        self.class_f1 = Gauge(
            "triage_live_class_f1",
            "Per-class live F1; absent below 10 true positives in the window",
            ["target", "label", "source", "window"],
            registry=r,
        )
        self.scored = Gauge(
            "triage_live_scored_issues",
            "Issues with a truth for this target in the window",
            ["target", "source", "window"],
            registry=r,
        )
        self.coverage = Gauge(
            "triage_live_coverage",
            "Share of scored issues that have a truth for this target (the rest are unlabelled)",
            ["target", "source", "window"],
            registry=r,
        )
        self.offline = Gauge(
            "triage_offline_macro_f1",
            "Offline macro-F1 of the served model on the test period (results.md)",
            ["target"],
            registry=r,
        )
        for target, v in OFFLINE_MACRO_F1.items():
            self.offline.labels(target).set(v)
        self.band = Gauge(
            "triage_offline_window_macro_f1",
            "Offline macro-F1 of the served model over every 7-day or 30-day window of the test "
            "period (stat: p2_5, median, p97_5); the fair comparison for a live window of that "
            "size",
            ["target", "window", "stat"],
            registry=r,
        )
        if BAND_PATH.exists():
            for window, per_target in json.loads(BAND_PATH.read_text(encoding="utf-8"))[
                "windows"
            ].items():
                for target in ("area", "type"):
                    for stat in ("p2_5", "median", "p97_5"):
                        self.band.labels(target, window, stat).set(per_target[target][stat])
        self.last_run = Gauge(
            "triage_live_last_run_timestamp_seconds",
            "Unix time of the last scoring pass",
            registry=r,
        )
        self.processed = Counter(
            "triage_live_issues_processed_total",
            "Issues handled by the scorer, by outcome",
            ["outcome"],
            registry=r,
        )
        for o in ("scored", "not_mature", "skipped", "rate_limited", "error"):
            self.processed.labels(o)
        self._owned: dict[tuple[str, str], list[tuple[Gauge, tuple[str, ...]]]] = {}

    def _set(
        self, key: tuple[str, str], gauge: Gauge, labels: tuple[str, ...], value: float
    ) -> None:
        gauge.labels(*labels).set(value)
        self._owned.setdefault(key, []).append((gauge, labels))

    def replace(self, source: str, window: str, area: Score | None, type_: Score | None) -> None:
        key = (source, window)
        for gauge, labels in self._owned.pop(key, []):
            gauge.remove(*labels)
        for score in (area, type_):
            if score is None:
                continue
            t = score.target
            self._set(key, self.scored, (t, source, window), score.n)
            self._set(key, self.coverage, (t, source, window), score.coverage)
            if not score.published:
                continue
            self._set(key, self.macro, (t, source, window, "value"), score.macro_f1)
            self._set(key, self.macro, (t, source, window, "low"), score.macro_low)
            self._set(key, self.macro, (t, source, window, "high"), score.macro_high)
            if score.p_at_1 is not None:
                self._set(key, self.p_at_1, (source, window), score.p_at_1)
            for label, f1 in publishable_classes(score).items():
                self._set(key, self.class_f1, (t, label, source, window), f1)

    def ran(self) -> None:
        self.last_run.set(time.time())
