"""Phase 4.3: retrieval scoring, rank fusion and the rank of the expected source.

Every method gives a score matrix (questions x chunks); higher is better. Fusion and metrics work on
those matrices, so BM25, dense vectors and (later) Postgres full-text scores are interchangeable.
"""

from __future__ import annotations

import numpy as np

from triage.dedup.retrieval import bm25 as bm25_representation

KS = (1, 5, 10, 20)


def bm25_scores(chunks: list[str], questions: list[str]) -> np.ndarray:
    """BM25 of each question against each chunk; vocabulary and idf fitted on the chunks only."""
    n = len(chunks)
    texts = [*chunks, *questions]
    fit = np.zeros(len(texts), dtype=bool)
    fit[:n] = True
    rep = bm25_representation(texts, fit, min_df=1, max_df=1.0)
    return np.asarray((rep.queries[n:] @ rep.docs[:n].T).todense())


def dense_scores(q: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Cosine (the vectors are L2-normalised) between question and chunk vectors."""
    out: np.ndarray = q @ d.T
    return out


def rank_positions(scores: np.ndarray) -> np.ndarray:
    """(questions, chunks) -> 1-based rank of every chunk for every question (1 = best)."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)[None, :]
    return ranks


def rrf(score_list: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion: score(d) = sum over methods of 1 / (k + rank of d in that method).

    Uses only ranks, so methods with different score scales (BM25 vs cosine) combine without
    any weighting."""
    fused = np.zeros(score_list[0].shape)
    for s in score_list:
        fused += 1.0 / (k + rank_positions(s))
    return fused


def best_rank(scores: np.ndarray, relevant: np.ndarray) -> np.ndarray:
    """Per question: 1 + number of non-relevant chunks scoring at least as high as the best
    relevant one (ties count against the method, so an all-zero BM25 row is not a lucky hit).

    `relevant` is a boolean (questions, chunks) mask."""
    best = np.where(relevant, scores, -np.inf).max(axis=1, keepdims=True)
    above = (~relevant) & (scores >= best)
    return (1 + above.sum(axis=1)).astype(np.int64)


def relevance(
    chunk_ids: list[str], chunk_paths: list[str], q_chunk: list[str], page: bool
) -> np.ndarray:
    """Boolean (questions, chunks): the source chunk, or every chunk of the source page."""
    if page:
        paths = np.array(chunk_paths)
        want = np.array([p.split("::")[0] for p in q_chunk])
        by_page: np.ndarray = want[:, None] == paths[None, :]
        return by_page
    ids = np.array(chunk_ids)
    by_chunk: np.ndarray = np.array(q_chunk)[:, None] == ids[None, :]
    return by_chunk


def summarise(ranks: np.ndarray, ks: tuple[int, ...] = KS) -> dict[str, float]:
    out = {f"recall@{k}": float((ranks <= k).mean()) for k in ks}
    out["mrr"] = float((1.0 / ranks).mean())
    return out


def bootstrap(
    ranks: np.ndarray, metric: str, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    """95% percentile interval of a metric, resampling questions."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ranks), size=(n_boot, len(ranks)))
    vals = [summarise(ranks[i])[metric] for i in idx]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap(
    ranks_a: np.ndarray, ranks_b: np.ndarray, metric: str, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """a minus b on the same questions: (difference, low, high)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ranks_a), size=(n_boot, len(ranks_a)))
    d = [summarise(ranks_a[i])[metric] - summarise(ranks_b[i])[metric] for i in idx]
    base = summarise(ranks_a)[metric] - summarise(ranks_b)[metric]
    return base, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
