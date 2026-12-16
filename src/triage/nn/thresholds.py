"""Per-area decision thresholds, tuned without looking at the rows they are scored on.

A threshold picked on the same issues that are then scored is optimistic (it fits the noise). So
the validation weeks are cut into time blocks; the thresholds used for a block are tuned on all the
OTHER blocks ("cross-fitting"). Every validation issue is then predicted with thresholds that never
saw it. No torch here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def f1_per_area(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    tp = (pred & truth).sum(axis=0)
    return np.asarray(2 * tp / np.maximum(pred.sum(axis=0) + truth.sum(axis=0), 1))


def decode(prob: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Areas with prob >= their threshold; the top-scored area is always included, as elsewhere."""
    top = prob.argmax(axis=1)
    pred = prob >= thresholds[None, :]
    pred[np.arange(len(pred)), top] = True
    return pred, top


def tune(
    prob: np.ndarray,
    truth: np.ndarray,
    *,
    per_area: bool,
    min_positives: int = 10,
    default: float = 0.5,
    grid: np.ndarray = GRID,
) -> np.ndarray:
    """One threshold per area chosen to maximise F1 on these rows.

    per_area=False: a single threshold for every area (the best one on the grid for macro-F1).
    per_area=True: each area on its own, but an area with fewer than `min_positives` positive rows
    here keeps `default`: too few examples to pick a threshold from.
    Ties go to the grid value closest to `default`.
    """
    n_areas = prob.shape[1]
    order = np.argsort(np.abs(grid - default), kind="stable")  # closest to default first
    scores = np.stack([f1_per_area(decode(prob, np.full(n_areas, g))[0], truth) for g in grid])
    present = truth.sum(axis=0) > 0
    if not per_area:
        best = order[int(np.argmax(scores[order][:, present].mean(axis=1)))]
        return np.full(n_areas, grid[best])
    out = np.full(n_areas, default)
    for a in range(n_areas):
        if truth[:, a].sum() >= min_positives:
            out[a] = grid[order[int(np.argmax(scores[order][:, a]))]]
    return out


def block_of(weeks: Sequence[object] | np.ndarray, n_blocks: int) -> np.ndarray:
    """Block index per row: the sorted distinct weeks are cut into `n_blocks` consecutive runs."""
    w = np.asarray(weeks)
    uniq = np.unique(w)
    edges = np.array_split(np.arange(len(uniq)), n_blocks)
    which = np.empty(len(uniq), dtype=int)
    for b, idx in enumerate(edges):
        which[idx] = b
    return which[np.searchsorted(uniq, w)]


def crossfit(
    prob: np.ndarray,
    truth: np.ndarray,
    weeks: Sequence[object] | np.ndarray,
    *,
    per_area: bool,
    n_blocks: int = 2,
    min_positives: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(predictions, top index, thresholds used per row), all with out-of-block thresholds."""
    blk = block_of(weeks, n_blocks)
    pred = np.zeros(prob.shape, dtype=bool)
    top = np.zeros(len(prob), dtype=np.int64)
    used = np.zeros(prob.shape)
    for b in range(n_blocks):
        inside = blk == b
        thr = tune(prob[~inside], truth[~inside], per_area=per_area, min_positives=min_positives)
        pred[inside], top[inside] = decode(prob[inside], thr)
        used[inside] = thr
    return pred, top, used
