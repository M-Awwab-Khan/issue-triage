"""First-stage candidates (exact search) and the rank of the best relevant issue inside a list.

The reranker in 3.3 only reorders a fixed list of candidates produced by the first stage. A query's
candidates are the top K issues among those created strictly before it (rows are creation-ordered,
so that is rows 0..p-1 for the query at row p).
"""

from __future__ import annotations

import numpy as np


def exact_top(vec: np.ndarray, q_rows: np.ndarray, k: int = 50) -> np.ndarray:
    """(n_queries, k) row ids of the best earlier issues, best first; -1 pads if fewer than k exist.

    `vec` must have unit-length rows, so the dot product is the cosine similarity.
    """
    out = np.full((len(q_rows), k), -1, dtype=np.int64)
    for i, p in enumerate(q_rows):
        p = int(p)
        if p == 0:
            continue
        s = vec[:p] @ vec[p]
        m = min(k, p)
        top = np.argpartition(-s, m - 1)[:m]
        out[i, :m] = top[np.argsort(-s[top], kind="stable")]
    return out


def rank_in_lists(cand: np.ndarray, relevant: list[np.ndarray], fallback: np.ndarray) -> np.ndarray:
    """1-based position of the best relevant issue within each candidate list.

    When no relevant issue is in the list, `fallback` (its rank from the full first-stage search,
    which is above the list length) is kept: a reranker cannot move what it never sees.
    """
    ranks = fallback.astype(np.int64).copy()
    for i, (lst, rel) in enumerate(zip(cand, relevant, strict=True)):
        hit = np.flatnonzero(np.isin(lst, rel))
        if len(hit):
            ranks[i] = hit[0] + 1
    return ranks
