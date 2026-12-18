"""Retrieval metrics (recall@k, MRR) with bootstrap intervals over whole weeks.

Input is, per query, the rank of its best-ranked relevant issue (1 = first). From it:
    recall@k = share of queries whose best relevant issue is in the top k
    MRR      = mean of 1 / rank
Queries from the same week are not independent (a release brings a burst of duplicate reports), so
the bootstrap resamples whole ISO weeks, as the classification metrics do.
"""

from __future__ import annotations

import numpy as np

KS = (1, 5, 10, 50)


def per_query_values(ranks: np.ndarray, ks: tuple[int, ...] = KS) -> dict[str, np.ndarray]:
    r = np.asarray(ranks, dtype=np.float64)
    out = {f"recall@{k}": (r <= k).astype(np.float64) for k in ks}
    out["mrr"] = 1.0 / r
    return out


def _interval(
    values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int, level: float
) -> tuple[float, float, float]:
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")
    _, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[idx].sum(1) / counts[idx].sum(1)
    a = (1 - level) / 2
    return float(values.mean()), float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


def evaluate(
    ranks: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    level: float = 0.95,
    ks: tuple[int, ...] = KS,
) -> dict[str, tuple[float, float, float]]:
    """metric -> (value, low, high)."""
    g = np.asarray(groups)
    return {m: _interval(v, g, n_boot, seed, level) for m, v in per_query_values(ranks, ks).items()}


def paired_difference(
    ranks_a: np.ndarray,
    ranks_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    level: float = 0.95,
    ks: tuple[int, ...] = KS,
) -> dict[str, tuple[float, float, float]]:
    """(A - B) per metric on the same queries; the interval resamples the same weeks for both."""
    if len(ranks_a) != len(ranks_b):
        raise ValueError("both rank arrays must cover the same queries")
    va, vb = per_query_values(ranks_a, ks), per_query_values(ranks_b, ks)
    g = np.asarray(groups)
    return {m: _interval(va[m] - vb[m], g, n_boot, seed, level) for m in va}
