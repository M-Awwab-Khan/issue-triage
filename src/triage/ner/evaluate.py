"""Entity-level evaluation for NER (Phase 3.8).

A predicted span counts as correct only if it matches a reference span; each reference span can be
matched once (a one-to-one match), so duplicated predictions are false positives.

  exact    same label, same start, same end
  relaxed  same label and the overlap is at least half the length of the LONGER of the two spans

Scores are micro-averaged over all spans (every entity counts once) or per label. Uncertainty is a
bootstrap over ISSUES: whole issues are resampled, because spans in one issue are not independent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

Span = tuple[str, int, int]
LABELS = ("VERSION", "OS", "RENDERER", "GPU", "ERROR_MESSAGE", "COMPONENT")


def _overlap(a: Span, b: Span) -> int:
    return max(0, min(a[2], b[2]) - max(a[1], b[1]))


def match_counts(
    ref: Sequence[Span], pred: Sequence[Span], mode: str = "exact"
) -> dict[str, tuple[int, int, int]]:
    """(tp, fp, fn) per label for one issue."""
    out = {k: [0, 0, 0] for k in LABELS}
    for label in LABELS:
        r = [s for s in ref if s[0] == label]
        p = [s for s in pred if s[0] == label]
        pairs = []
        for i, a in enumerate(r):
            for j, b in enumerate(p):
                ov = _overlap(a, b)
                if mode == "exact":
                    ok = a[1] == b[1] and a[2] == b[2]
                else:
                    ok = ov > 0 and 2 * ov >= max(a[2] - a[1], b[2] - b[1])
                if ok:
                    pairs.append((-ov, i, j))
        used_r: set[int] = set()
        used_p: set[int] = set()
        for _, i, j in sorted(pairs):  # best overlap first, one-to-one
            if i not in used_r and j not in used_p:
                used_r.add(i)
                used_p.add(j)
        out[label] = [len(used_r), len(p) - len(used_p), len(r) - len(used_r)]
    return {k: (v[0], v[1], v[2]) for k, v in out.items()}


def counts_table(
    ref: Mapping[str, Sequence[Span]], pred: Mapping[str, Sequence[Span]], mode: str
) -> tuple[list[str], np.ndarray]:
    """Array (issues, labels, 3) of tp, fp, fn, with the issue ids in row order."""
    ids = sorted(ref)
    arr = np.zeros((len(ids), len(LABELS), 3), dtype=np.int64)
    for i, n in enumerate(ids):
        c = match_counts(ref[n], pred.get(n, []), mode)
        for k, label in enumerate(LABELS):
            arr[i, k] = c[label]
    return ids, arr


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def micro_f1(arr: np.ndarray) -> float:
    t = arr.sum(axis=(0, 1))
    return prf(*t)[2]


def label_f1(arr: np.ndarray, label: str) -> float:
    return prf(*arr[:, LABELS.index(label)].sum(axis=0))[2]


def bootstrap(
    stat: Callable[[np.ndarray], float], n_issues: int, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    """95% interval of `stat(idx)` over resamples of issue indices."""
    rng = np.random.default_rng(seed)
    vals = [stat(rng.integers(0, n_issues, n_issues)) for _ in range(n_boot)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
