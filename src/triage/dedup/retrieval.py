"""Sparse retrieval baselines (TF-IDF cosine, BM25) and the as-of-query ranking harness.

Both baselines are written as two matrices over the same issues, `queries` and `docs`, so that the
score of query q against issue d is `queries[q] @ docs[d]`. Dense embeddings (3.2) will use the
same shape, and the ranking code below does not care which kind it gets.

Vocabulary and inverse document frequencies are fitted on a chosen subset of issues (those created
before the validation period), not on the whole corpus: an index built at that time would not know
words that appear later (new class names, new versions). The fit subset is an argument so the
choice is visible and tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


@dataclass(frozen=True)
class Representation:
    """Row i of both matrices belongs to issue i (the same, creation-ordered index space)."""

    queries: Any  # (N, dim) scipy sparse or numpy
    docs: Any  # (N, dim)


def tfidf(
    texts: list[str],
    fit_mask: np.ndarray,
    max_features: int = 300_000,
    min_df: int = 2,
    max_df: float = 0.5,
) -> Representation:
    """Cosine of sublinear TF-IDF (word 1-2-grams), IDF fitted on the `fit_mask` issues."""
    vec = TfidfVectorizer(
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
    )
    vec.fit([t for t, m in zip(texts, fit_mask, strict=True) if m])
    x = vec.transform(texts)  # rows are L2-normalised, so the dot product is the cosine
    return Representation(x, x)


def bm25(
    texts: list[str],
    fit_mask: np.ndarray,
    k1: float = 1.2,
    b: float = 0.75,
    max_features: int = 300_000,
    min_df: int = 2,
    max_df: float = 0.5,
) -> Representation:
    """Okapi BM25 with the Lucene-style idf `ln(1 + (n - df + 0.5) / (df + 0.5))`.

    score(q, d) = sum over terms t present in q of idf(t) * tf(t, d) * (k1 + 1) /
                  (tf(t, d) + k1 * (1 - b + b * len(d) / avglen)).
    Query terms count once (binary). Vocabulary, idf and average length come from the fit subset.
    """
    vec = CountVectorizer(min_df=min_df, max_df=max_df, max_features=max_features)
    vec.fit([t for t, m in zip(texts, fit_mask, strict=True) if m])
    counts = vec.transform(texts).tocsr().astype(np.float64)
    fit_counts = counts[np.flatnonzero(fit_mask)]
    n = fit_counts.shape[0]
    df = np.asarray((fit_counts > 0).sum(axis=0)).ravel()
    idf = np.log1p((n - df + 0.5) / (df + 0.5))
    length = np.asarray(counts.sum(axis=1)).ravel()
    avg = float(np.asarray(fit_counts.sum(axis=1)).mean())
    docs = counts.copy()
    rows = np.repeat(np.arange(docs.shape[0]), np.diff(docs.indptr))
    tf = docs.data.copy()
    docs.data = idf[docs.indices] * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * length[rows] / avg))
    q = (counts > 0).astype(np.float64)
    return Representation(q, docs)


def rank_of_best_relevant(
    rep: Representation,
    query_rows: np.ndarray,
    relevant_rows: list[np.ndarray],
    chunk: int = 256,
) -> np.ndarray:
    """Rank (1 = first) of the best-ranked relevant issue for each query, among earlier issues only.

    Rows are creation-ordered, so the candidates of the query at row p are rows 0..p-1: strictly
    earlier issues, never the query itself. Ties are counted against the method (the relevant issue
    is ranked behind every candidate with an equal score), so a constant scorer cannot look good.
    """
    ranks = np.zeros(len(query_rows), dtype=np.int64)
    for start in range(0, len(query_rows), chunk):
        rows = query_rows[start : start + chunk]
        block = rep.queries[rows] @ rep.docs.T
        block = block.toarray() if sp.issparse(block) else np.asarray(block)
        for j, p in enumerate(rows):
            rel = relevant_rows[start + j]
            if len(rel) == 0 or rel.max() >= p:
                raise ValueError("a relevant issue must be created before its query")
            s = block[j, :p]
            best = s[rel].max()
            ranks[start + j] = int((s >= best).sum())
    return ranks
