"""Phase 8.2: live quality scores, computed by the SAME functions as the offline scores.

`triage.eval.multilabel.evaluate_multilabel` (areas) and `triage.eval.metrics.evaluate` (type) are
the functions that produced the offline numbers in results.md, so a live score equals an offline
score on the same issues by construction (rule L1 checks that this is true end to end).

What changes live is the sample size, so the publication rules of L3 apply: an overall score needs
at least `MIN_ISSUES` scored issues, a per-class score at least `MIN_CLASS` true positives in the
window; below that the value is absent, not zero. Every published value carries a bootstrap 95%
interval (issues are the resampled units: a 30-day window is too short to resample by week).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from triage.eval.metrics import evaluate
from triage.eval.multilabel import evaluate_multilabel
from triage.nn.encode import TYPES

MIN_ISSUES = 30
MIN_CLASS = 10
N_BOOT = 1000


@dataclass(frozen=True)
class ScoredIssue:
    repo: str
    number: int
    source: str  # "live" or "replay" (never mixed in one number)
    model_version: str
    created_at: datetime
    pred_type: str
    pred_areas: tuple[str, ...]
    top_area: str
    true_type: str | None
    true_areas: tuple[str, ...]


@dataclass(frozen=True)
class Score:
    target: str  # "area" or "type"
    n: int  # issues with a truth for this target
    n_window: int  # all scored issues in the window
    macro_f1: float
    macro_low: float
    macro_high: float
    published: bool  # n >= MIN_ISSUES
    p_at_1: float | None = None
    micro_f1: float | None = None
    accuracy: float | None = None
    per_class: dict[str, tuple[float, int]] = field(default_factory=dict)  # label -> (f1, support)

    @property
    def coverage(self) -> float:
        return self.n / self.n_window if self.n_window else 0.0


def pred_from_result(result: dict[str, object]) -> tuple[str, tuple[str, ...], str]:
    """(predicted type, suggested areas, top area) from a stored triage result."""
    type_: Any = result["type"]
    areas: Any = result["areas"]
    suggested: Any = result["areas_suggested"]
    return str(type_["label"]), tuple(str(a) for a in suggested), str(areas[0]["label"])


def score_area(
    rows: list[ScoredIssue], areas: list[str], *, n_boot: int = N_BOOT, seed: int = 0
) -> Score | None:
    use = [r for r in rows if r.true_areas]
    if not use:
        return None
    index = {a: i for i, a in enumerate(areas)}
    y = np.zeros((len(use), len(areas)), dtype=bool)
    p = np.zeros_like(y)
    top = np.zeros(len(use), dtype=np.int64)
    for i, r in enumerate(use):
        for a in r.true_areas:
            y[i, index[a]] = True
        for a in r.pred_areas:
            p[i, index[a]] = True
        top[i] = index[r.top_area]
    ev = evaluate_multilabel(y, p, top, areas, n_boot=n_boot, seed=seed)
    f1s = ev.per_label["f1"].to_dict()
    supports = ev.per_label["support"].to_dict()
    per_class = {str(a): (float(f1s[a]), int(supports[a])) for a in areas if supports[a] > 0}
    iv = ev.ci["macro_f1"]
    return Score(
        "area", len(use), len(rows), ev.macro_f1, iv.low, iv.high, len(use) >= MIN_ISSUES,
        p_at_1=ev.p_at_1, micro_f1=ev.micro_f1, per_class=per_class,
    )  # fmt: skip


def score_type(rows: list[ScoredIssue], *, n_boot: int = N_BOOT, seed: int = 0) -> Score | None:
    use = [r for r in rows if r.true_type is not None]
    if not use:
        return None
    truth = [str(r.true_type) for r in use]
    ev = evaluate(truth, [r.pred_type for r in use], TYPES, n_boot=n_boot, seed=seed)
    f1c = ev.per_class["f1"].to_dict()
    supc = ev.per_class["support"].to_dict()
    per_class = {c: (float(f1c[c]), int(supc[c])) for c in TYPES if supc[c] > 0}
    iv = ev.ci["macro_f1"]
    return Score(
        "type", len(use), len(rows), ev.macro_f1, iv.low, iv.high, len(use) >= MIN_ISSUES,
        accuracy=ev.accuracy, per_class=per_class,
    )  # fmt: skip


def publishable_classes(score: Score) -> dict[str, float]:
    """Per-class F1 values that may be exported (support at least MIN_CLASS)."""
    return {c: f1 for c, (f1, support) in score.per_class.items() if support >= MIN_CLASS}
