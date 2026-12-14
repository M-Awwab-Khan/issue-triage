"""Multi-label metrics for the area task, with the same bootstrap as the type metrics.

An issue can carry several areas (editor + gui + platforms), so there is no single confusion matrix.
Instead every area gets its own yes/no counts:

    tp_a = issues that have area a and where we predicted a
    fp_a = issues without a where we predicted a
    fn_a = issues with a where we did not predict a

From those counts:

    f1_a       = 2 * tp_a / (2 * tp_a + fp_a + fn_a)         per-area F1 (same formula as the type
    task)
    micro_f1   = F1 of the counts summed over all areas      big areas (editor) dominate
    macro_f1   = mean of f1_a over the areas present          every area counts the same (headline)
    precision@1 = share of issues whose single top-scored area is one of its true areas
                                                              "if I show the maintainer one
                                                              suggestion,
                                                              is it right?"

Why macro-F1 is the headline again: the areas are as unbalanced as the types (editor on a third of
the
issues, assetlib on 19 in all). Micro-F1 mostly measures editor and rendering. Macro-F1 punishes a
model
that ignores the small areas. Precision@1 is reported because it is what a triage suggestion looks
like.

Conventions (choices, written down):
- Undefined ratios are 0 (an area never predicted has F1 0 if it exists, never a free point).
- Macro-F1 averages over the areas that have at least one true example in the evaluation set. That
set is
  FIXED from the point estimate and reused in every bootstrap resample and in paired comparisons,
  so a
  resample that happens to miss a rare area does not change what is being averaged.
- A prediction that is empty for an issue is allowed in the F1 numbers; precision@1 needs a `top`
area
  for every issue (the model's highest-scored area), which is also how the F1 predictions are built:
  the top area is always included in the predicted set.

Bootstrap: the same idea as metrics.py. Per ISO week we keep one vector of counts (tp, fp, fn per
area,
plus precision@1 hits and the number of issues); a resample draws whole weeks with replacement and
adds
their vectors, so each resample costs one array sum. `paired_difference` draws one set of weeks and
scores two models on it, which is what "A beats B" needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from triage.eval.metrics import Interval, _check_ci_args, _interval

_CHUNK_ELEMENTS = 4_000_000


def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    """2tp / (2tp + fp + fn), 0 where that is 0/0. Works on any shape."""
    den = 2.0 * tp + fp + fn
    out = np.zeros(np.broadcast(tp, den).shape, dtype=float)
    np.divide(2.0 * tp, den, out=out, where=den != 0)
    return out


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, 0 where den is 0."""
    out = np.zeros(np.shape(num), dtype=float)
    np.divide(num, den, out=out, where=den != 0)
    return out


def _check_inputs(y: np.ndarray, p: np.ndarray, top: np.ndarray) -> None:
    if y.ndim != 2 or y.shape != p.shape:
        raise ValueError("y_true and y_pred must be 2-D boolean arrays of the same shape")
    if len(top) != len(y):
        raise ValueError(f"top has {len(top)} items but there are {len(y)} issues")
    if len(y) == 0:
        raise ValueError("cannot evaluate an empty set")
    if top.min() < 0 or top.max() >= y.shape[1]:
        raise ValueError("top must be an area index in 0..n_areas-1")


def _group_stats(
    y: np.ndarray, p: np.ndarray, top: np.ndarray, groups: np.ndarray | None
) -> np.ndarray:
    """Per group: [tp (L), fp (L), fn (L), hits, n]. Shape (G, 3L + 2). No groups: one per issue."""
    n_issues, n_areas = y.shape
    if groups is None:
        groups = np.arange(n_issues)
    _, g = np.unique(groups, return_inverse=True)
    n_groups = int(g.max()) + 1
    hit = y[np.arange(n_issues), top]
    per_issue = np.concatenate(
        [
            (y & p).astype(np.int64),
            (~y & p).astype(np.int64),
            (y & ~p).astype(np.int64),
            hit[:, None].astype(np.int64),
            np.ones((n_issues, 1), dtype=np.int64),
        ],
        axis=1,
    )
    out = np.zeros((n_groups, 3 * n_areas + 2), dtype=np.int64)
    np.add.at(out, g, per_issue)
    return out


def _metrics_from_stats(
    stats: np.ndarray, present: np.ndarray, n_areas: int
) -> dict[str, np.ndarray]:
    """Metrics from summed stats, shape (..., 3L + 2). Leading dimensions are resamples."""
    tp = stats[..., :n_areas]
    fp = stats[..., n_areas : 2 * n_areas]
    fn = stats[..., 2 * n_areas : 3 * n_areas]
    hits, n = stats[..., 3 * n_areas], stats[..., 3 * n_areas + 1]
    f1 = _f1(tp, fp, fn)
    return {
        "macro_f1": f1[..., present].mean(axis=-1),
        "micro_f1": _f1(tp.sum(axis=-1), fp.sum(axis=-1), fn.sum(axis=-1)),
        "p_at_1": np.divide(hits, n, out=np.zeros(np.shape(hits), dtype=float), where=n != 0),
        "f1": f1,
    }


def _draw(per_group: list[np.ndarray], n_boot: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Draw groups with replacement n_boot times and sum their stat vectors (same draw for every
    model)."""
    n_groups, width = per_group[0].shape
    out = [np.empty((n_boot, width), dtype=np.int64) for _ in per_group]
    chunk = max(1, _CHUNK_ELEMENTS // max(1, n_groups * width))
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n_groups, size=(m, n_groups))
        for o, counts in zip(out, per_group, strict=True):
            o[start : start + m] = counts[idx].sum(axis=1)
    return out


@dataclass(frozen=True)
class MultiLabelEvaluation:
    labels: tuple[str, ...]
    per_label: pd.DataFrame  # index = area; columns precision, recall, f1, support, n_predicted
    macro_f1: float
    micro_f1: float
    p_at_1: float
    n: int
    ci: dict[str, Interval]  # keys: macro_f1, micro_f1, p_at_1, f1_<area>

    def to_metrics(self, prefix: str = "") -> dict[str, float]:
        """Flat name -> number mapping (what MLflow logs); interval ends get `_ci_low/_ci_high`."""
        out = {
            f"{prefix}macro_f1": self.macro_f1,
            f"{prefix}micro_f1": self.micro_f1,
            f"{prefix}p_at_1": self.p_at_1,
            f"{prefix}n": float(self.n),
        }
        f1, support = self.per_label["f1"].to_numpy(), self.per_label["support"].to_numpy()
        for i, a in enumerate(self.labels):
            out[f"{prefix}f1_{a}"] = float(f1[i])
            out[f"{prefix}support_{a}"] = float(support[i])
        for name, iv in self.ci.items():
            out[f"{prefix}{name}_ci_low"] = iv.low
            out[f"{prefix}{name}_ci_high"] = iv.high
        return out


def evaluate_multilabel(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top: np.ndarray,
    labels: Sequence[str],
    *,
    groups: Sequence[object] | np.ndarray | None = None,
    n_boot: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> MultiLabelEvaluation:
    """Point metrics plus percentile bootstrap intervals; `groups` (ISO weeks) are resampled as
    units.

    y_true, y_pred: boolean arrays (issues, areas). top: index of the highest-scored area per issue.
    """
    _check_ci_args(n_boot, ci_level)
    y, p, top = np.asarray(y_true, bool), np.asarray(y_pred, bool), np.asarray(top, dtype=np.int64)
    _check_inputs(y, p, top)
    n_areas = y.shape[1]
    if len(labels) != n_areas:
        raise ValueError(f"{len(labels)} labels for {n_areas} columns")
    g = None if groups is None else np.asarray(groups)
    present = y.sum(axis=0) > 0
    per_group = _group_stats(y, p, top, g)
    point = _metrics_from_stats(per_group.sum(axis=0), present, n_areas)
    tp, fp, fn = (
        (y & p).sum(0).astype(float),
        (~y & p).sum(0).astype(float),
        (y & ~p).sum(0).astype(float),
    )
    per_label = pd.DataFrame(
        {
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "f1": point["f1"],
            "support": y.sum(0),
            "n_predicted": p.sum(0),
        },
        index=list(labels),
    )
    (boot,) = _draw([per_group], n_boot, np.random.default_rng(seed))
    b = _metrics_from_stats(boot, present, n_areas)
    ci = {k: _interval(b[k], ci_level) for k in ("macro_f1", "micro_f1", "p_at_1")}
    for i, a in enumerate(labels):
        if present[i]:
            ci[f"f1_{a}"] = _interval(b["f1"][:, i], ci_level)
    return MultiLabelEvaluation(
        labels=tuple(labels),
        per_label=per_label,
        macro_f1=float(point["macro_f1"]),
        micro_f1=float(point["micro_f1"]),
        p_at_1=float(point["p_at_1"]),
        n=len(y),
        ci=ci,
    )


@dataclass(frozen=True)
class MultiLabelDifference:
    """Model A minus model B on the same issues, for each headline metric."""

    macro_f1: float
    micro_f1: float
    p_at_1: float
    ci: dict[str, Interval]  # keys: macro_f1, micro_f1, p_at_1

    @property
    def a_beats_b(self) -> bool:
        """True only if the whole macro-F1 interval is above 0."""
        return self.ci["macro_f1"].low > 0.0


def paired_difference_multilabel(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    top_a: np.ndarray,
    pred_b: np.ndarray,
    top_b: np.ndarray,
    *,
    groups: Sequence[object] | np.ndarray | None = None,
    n_boot: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> MultiLabelDifference:
    """Bootstrap interval for (metric of A) - (metric of B), resampling shared groups."""
    _check_ci_args(n_boot, ci_level)
    y = np.asarray(y_true, bool)
    pa, pb = np.asarray(pred_a, bool), np.asarray(pred_b, bool)
    ta, tb = np.asarray(top_a, dtype=np.int64), np.asarray(top_b, dtype=np.int64)
    _check_inputs(y, pa, ta)
    _check_inputs(y, pb, tb)
    n_areas = y.shape[1]
    g = None if groups is None else np.asarray(groups)
    present = y.sum(axis=0) > 0
    sa, sb = _group_stats(y, pa, ta, g), _group_stats(y, pb, tb, g)
    point_a = _metrics_from_stats(sa.sum(axis=0), present, n_areas)
    point_b = _metrics_from_stats(sb.sum(axis=0), present, n_areas)
    boot_a, boot_b = _draw([sa, sb], n_boot, np.random.default_rng(seed))
    ba, bb = (
        _metrics_from_stats(boot_a, present, n_areas),
        _metrics_from_stats(boot_b, present, n_areas),
    )
    names = ("macro_f1", "micro_f1", "p_at_1")
    return MultiLabelDifference(
        macro_f1=float(point_a["macro_f1"] - point_b["macro_f1"]),
        micro_f1=float(point_a["micro_f1"] - point_b["micro_f1"]),
        p_at_1=float(point_a["p_at_1"] - point_b["p_at_1"]),
        ci={k: _interval(ba[k] - bb[k], ci_level) for k in names},
    )
