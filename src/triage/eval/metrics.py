"""Classification metrics, built from the confusion matrix, with bootstrap confidence intervals.

Everything here starts from ONE object, the confusion matrix C, where C[i, j] is the number of
issues whose true class is i and whose predicted class is j. All metrics are simple functions of C:

    precision_c = C[c, c] / (column sum of c)   "when I predict c, how often am I right?"
    recall_c    = C[c, c] / (row sum of c)      "of the real c, how many did I find?"
    f1_c        = 2 * tp / (2 * tp + fp + fn)   harmonic mean of precision and recall
    accuracy    = trace(C) / C.sum()            "how often is the prediction right overall?"
    macro_f1    = mean of f1_c over classes     every class counts the same

Why macro-F1 is the headline metric here. The classes are very unbalanced (bug is about 86% of the
training issues, documentation about 2%). Accuracy rewards always answering "bug" (86% with no
skill), and the micro/weighted averages are dominated by bug. Macro-F1 averages the per-class F1
with equal weight, so a model that never finds documentation or enhancement issues is punished
for it. Accuracy is still reported, as context.

Conventions (written down because they are choices):
- Undefined ratios are 0. If a class is never predicted its precision is 0/0, and if a class has no
  true examples its recall is 0/0; both count as 0 (scikit-learn's `zero_division=0`). That is
  conservative: it never rewards a model for staying silent.
- Macro averages run over ALL classes given, including a class with no examples in the sample.
- Labels outside `classes` raise ValueError, so a typo can never silently become "wrong".

Uncertainty. A single F1 from a small class is noisy (documentation has about 50 validation
examples per fold). `evaluate` therefore also returns percentile bootstrap confidence intervals:
resample the evaluation set with replacement many times, recompute the metric each time, and take
the middle 95% of the results. Two details matter:
- Resampling can be by GROUP (for example the ISO week an issue was created in) instead of by
  single issue. Issues in the same week are not independent (a release brings a burst of similar
  reports), and resampling single issues would then make the interval too narrow. Resampling whole
  groups keeps that dependence inside each resampled unit.
- `paired_difference` resamples ONE set of groups and scores two models on it, so the interval
  for "A minus B" reflects how the models differ on the same issues, which is what a claim like
  "A beats the baseline" needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Cap on elements held at once while resampling, so memory stays small for large evaluation sets.
_CHUNK_ELEMENTS = 4_000_000


@dataclass(frozen=True)
class Interval:
    low: float
    high: float


def encode(labels: Sequence[str] | np.ndarray, classes: Sequence[str]) -> np.ndarray:
    """Class names to integer codes 0..k-1. Unknown labels raise ValueError."""
    index = {c: i for i, c in enumerate(classes)}
    arr = np.asarray(labels, dtype=object)
    try:
        return np.fromiter((index[x] for x in arr), dtype=np.int64, count=len(arr))
    except KeyError as e:
        raise ValueError(f"label {e.args[0]!r} is not in classes {list(classes)}") from None


def confusion_matrix(
    y_true: Sequence[str] | np.ndarray, y_pred: Sequence[str] | np.ndarray, classes: Sequence[str]
) -> np.ndarray:
    """C[i, j] = number of issues with true class i predicted as class j (rows true, cols pred)."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} items but y_pred has {len(y_pred)}")
    k = len(classes)
    t, p = encode(y_true, classes), encode(y_pred, classes)
    return np.bincount(t * k + p, minlength=k * k).reshape(k, k)


def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, with 0 where den is 0 (the zero-division convention above)."""
    out = np.zeros(np.broadcast(num, den).shape, dtype=float)
    np.divide(num, den, out=out, where=den != 0)
    return out


def prf_from_confusion(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall, F1 and support per class, for one matrix (k, k) or a stack (..., k, k).

    f1 = 2*tp / (2*tp + fp + fn) is the same number as 2PR/(P+R) but needs no special case when
    both P and R are 0.
    """
    tp = np.einsum("...ii->...i", conf).astype(float)
    predicted = conf.sum(axis=-2)  # column sums: tp + fp
    support = conf.sum(axis=-1)  # row sums: tp + fn
    precision = _safe_divide(tp, predicted)
    recall = _safe_divide(tp, support)
    f1 = _safe_divide(2 * tp, predicted + support)  # 2tp + fp + fn = predicted + support
    return precision, recall, f1, support


def accuracy_from_confusion(conf: np.ndarray) -> np.ndarray:
    return _safe_divide(np.einsum("...ii->...", conf).astype(float), conf.sum(axis=(-2, -1)))


def macro_f1_from_confusion(conf: np.ndarray) -> np.ndarray:
    return prf_from_confusion(conf)[2].mean(axis=-1)


# --- bootstrap -------------------------------------------------------------------------------


def _group_confusions(
    t: np.ndarray, p: np.ndarray, groups: np.ndarray | None, k: int
) -> np.ndarray:
    """One confusion matrix per group, shape (G, k, k). With no groups, every issue is its own."""
    if groups is None:
        groups = np.arange(len(t))
    _, g = np.unique(groups, return_inverse=True)
    n_groups = int(g.max()) + 1 if len(g) else 0
    flat = g * k * k + t * k + p
    return np.bincount(flat, minlength=n_groups * k * k).reshape(n_groups, k, k)


def _resample(
    per_group: list[np.ndarray], n_boot: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Draw groups with replacement, `n_boot` times, and sum their confusion matrices.

    Every array in `per_group` (for example one per model) is summed over the SAME drawn groups,
    which is what makes paired comparisons paired.
    """
    n_groups, k, _ = per_group[0].shape
    out = [np.empty((n_boot, k, k), dtype=np.int64) for _ in per_group]
    chunk = max(1, _CHUNK_ELEMENTS // max(1, n_groups * k * k))
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n_groups, size=(m, n_groups))
        for o, counts in zip(out, per_group, strict=True):
            o[start : start + m] = counts[idx].sum(axis=1)
    return out


def _interval(values: np.ndarray, ci_level: float) -> Interval:
    tail = (1.0 - ci_level) / 2.0 * 100.0
    lo, hi = np.percentile(values, [tail, 100.0 - tail])
    return Interval(float(lo), float(hi))


def _check_ci_args(n_boot: int, ci_level: float) -> None:
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100 for a usable interval")
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must be strictly between 0 and 1")


# --- evaluation ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Evaluation:
    classes: tuple[str, ...]
    confusion: np.ndarray
    per_class: pd.DataFrame  # index = class; columns precision, recall, f1, support, n_predicted
    macro_f1: float
    accuracy: float
    ci: dict[
        str, Interval
    ]  # keys: macro_f1, accuracy, f1_<class>, precision_<class>, recall_<class>

    def to_metrics(self, prefix: str = "") -> dict[str, float]:
        """Flat name -> number mapping (what MLflow logs); interval ends get `_ci_low/_ci_high`."""
        out: dict[str, float] = {
            f"{prefix}macro_f1": self.macro_f1,
            f"{prefix}accuracy": self.accuracy,
            f"{prefix}n": float(self.confusion.sum()),
        }
        cols = {m: self.per_class[m].to_numpy() for m in ("precision", "recall", "f1", "support")}
        for i, c in enumerate(self.classes):
            out[f"{prefix}precision_{c}"] = float(cols["precision"][i])
            out[f"{prefix}recall_{c}"] = float(cols["recall"][i])
            out[f"{prefix}f1_{c}"] = float(cols["f1"][i])
            out[f"{prefix}support_{c}"] = float(cols["support"][i])
        for name, iv in self.ci.items():
            out[f"{prefix}{name}_ci_low"] = iv.low
            out[f"{prefix}{name}_ci_high"] = iv.high
        return out


def evaluate(
    y_true: Sequence[str] | np.ndarray,
    y_pred: Sequence[str] | np.ndarray,
    classes: Sequence[str],
    *,
    groups: Sequence[object] | np.ndarray | None = None,
    n_boot: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> Evaluation:
    """Point metrics plus bootstrap intervals. `groups` (e.g. ISO week) are resampled as units."""
    _check_ci_args(n_boot, ci_level)
    k = len(classes)
    t, p = encode(y_true, classes), encode(y_pred, classes)
    if len(t) != len(p):
        raise ValueError(f"y_true has {len(t)} items but y_pred has {len(p)}")
    if len(t) == 0:
        raise ValueError("cannot evaluate an empty set")
    conf = confusion_matrix(y_true, y_pred, classes)
    precision, recall, f1, support = prf_from_confusion(conf)
    per_class = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "n_predicted": conf.sum(axis=0),
        },
        index=list(classes),
    )

    g = None if groups is None else np.asarray(groups)
    (boot,) = _resample([_group_confusions(t, p, g, k)], n_boot, np.random.default_rng(seed))
    b_prec, b_rec, b_f1, _ = prf_from_confusion(boot)
    ci = {
        "macro_f1": _interval(b_f1.mean(axis=-1), ci_level),
        "accuracy": _interval(accuracy_from_confusion(boot), ci_level),
    }
    for i, c in enumerate(classes):
        ci[f"precision_{c}"] = _interval(b_prec[:, i], ci_level)
        ci[f"recall_{c}"] = _interval(b_rec[:, i], ci_level)
        ci[f"f1_{c}"] = _interval(b_f1[:, i], ci_level)
    return Evaluation(
        classes=tuple(classes),
        confusion=conf,
        per_class=per_class,
        macro_f1=float(f1.mean()),
        accuracy=float(accuracy_from_confusion(conf)),
        ci=ci,
    )


@dataclass(frozen=True)
class PairedDifference:
    """Model A minus model B on the same issues."""

    macro_f1: float
    macro_f1_ci: Interval
    accuracy: float
    accuracy_ci: Interval

    @property
    def a_beats_b(self) -> bool:
        """True only if the whole macro-F1 interval is above 0 (not just the point estimate)."""
        return self.macro_f1_ci.low > 0.0


def paired_difference(
    y_true: Sequence[str] | np.ndarray,
    pred_a: Sequence[str] | np.ndarray,
    pred_b: Sequence[str] | np.ndarray,
    classes: Sequence[str],
    *,
    groups: Sequence[object] | np.ndarray | None = None,
    n_boot: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> PairedDifference:
    """Bootstrap interval for (macro-F1 of A) - (macro-F1 of B), resampling shared groups."""
    _check_ci_args(n_boot, ci_level)
    k = len(classes)
    t = encode(y_true, classes)
    a, b = encode(pred_a, classes), encode(pred_b, classes)
    if not len(t) == len(a) == len(b):
        raise ValueError("y_true, pred_a and pred_b must have the same length")
    g = None if groups is None else np.asarray(groups)
    boot_a, boot_b = _resample(
        [_group_confusions(t, a, g, k), _group_confusions(t, b, g, k)],
        n_boot,
        np.random.default_rng(seed),
    )
    conf_a, conf_b = (
        confusion_matrix(y_true, pred_a, classes),
        confusion_matrix(y_true, pred_b, classes),
    )
    return PairedDifference(
        macro_f1=float(macro_f1_from_confusion(conf_a) - macro_f1_from_confusion(conf_b)),
        macro_f1_ci=_interval(
            macro_f1_from_confusion(boot_a) - macro_f1_from_confusion(boot_b), ci_level
        ),
        accuracy=float(accuracy_from_confusion(conf_a) - accuracy_from_confusion(conf_b)),
        accuracy_ci=_interval(
            accuracy_from_confusion(boot_a) - accuracy_from_confusion(boot_b), ci_level
        ),
    )
