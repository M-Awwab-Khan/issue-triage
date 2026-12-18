"""Reordering a first-stage candidate list with second-stage scores.

`cand[i]` is query i's candidates, best first by the first stage. `scores[i]` is a second-stage
(cross-encoder) score for each of them, higher = more likely a duplicate. Only the first `k`
candidates are reordered: the rest keep their place, because a reranker with budget for k pairs
never sees them. k=50 reorders the whole list.
"""

from __future__ import annotations

import numpy as np


def reorder(cand: np.ndarray, scores: np.ndarray, k: int | None = None) -> np.ndarray:
    """Candidates with the first k sorted by descending score (ties keep first-stage order)."""
    k = cand.shape[1] if k is None else k
    if not 1 <= k <= cand.shape[1]:
        raise ValueError("k must be between 1 and the list length")
    out = cand.copy()
    for i in range(len(cand)):
        order = np.argsort(-scores[i, :k], kind="stable")
        out[i, :k] = cand[i, :k][order]
    return out


def rrf(cand: np.ndarray, scores: np.ndarray, k: int | None = None, c: int = 60) -> np.ndarray:
    """Reciprocal rank fusion of the first-stage order and the second-stage order.

    Each candidate scores 1/(c + rank_first) + 1/(c + rank_second); the list is sorted by that sum.
    It has no weights to tune (c=60 is the value from the original paper), so it cannot be fitted
    to the small validation set.
    """
    k = cand.shape[1] if k is None else k
    if not 1 <= k <= cand.shape[1]:
        raise ValueError("k must be between 1 and the list length")
    out = cand.copy()
    first = np.arange(1, k + 1)
    for i in range(len(cand)):
        second = np.empty(k, dtype=np.int64)
        second[np.argsort(-scores[i, :k], kind="stable")] = first
        fused = 1.0 / (c + first) + 1.0 / (c + second)
        out[i, :k] = cand[i, :k][np.argsort(-fused, kind="stable")]
    return out
