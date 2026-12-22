import numpy as np

from triage.rag import retrieve as r


def test_rank_positions_and_rrf() -> None:
    s = np.array([[0.1, 0.9, 0.5]])
    assert r.rank_positions(s).tolist() == [[3, 1, 2]]
    a = np.array([[3.0, 2.0, 1.0]])  # ranks 1, 2, 3
    b = np.array([[1.0, 2.0, 3.0]])  # ranks 3, 2, 1
    f = r.rrf([a, b], k=60)
    # the two items that are first in one list tie, and beat the item that is second in both
    # (1/61 + 1/63 > 2/62: a top rank counts for more than steady middle ranks)
    assert np.isclose(f[0, 0], f[0, 2]) and f[0, 0] > f[0, 1]


def test_best_rank_counts_ties_against_the_method() -> None:
    scores = np.array([[0.0, 0.0, 0.0, 0.0]])
    rel = np.array([[False, True, False, False]])
    assert r.best_rank(scores, rel).tolist() == [4]
    scores2 = np.array([[0.2, 0.9, 0.5, 0.95]])
    assert r.best_rank(scores2, rel).tolist() == [2]


def test_relevance_chunk_and_page_level() -> None:
    ids = ["a.rst::x::0", "a.rst::y::0", "b.rst::x::0"]
    paths = ["a.rst", "a.rst", "b.rst"]
    chunk = r.relevance(ids, paths, ["a.rst::y::0"], page=False)
    page = r.relevance(ids, paths, ["a.rst::y::0"], page=True)
    assert chunk.tolist() == [[False, True, False]]
    assert page.tolist() == [[True, True, False]]


def test_bm25_prefers_the_chunk_with_the_rare_term() -> None:
    # every term must now appear in three chunks to count, so the toy corpus is repeated three times
    chunks = ["the node moves along a path", "signals connect nodes", "ragdoll bones collide"] * 3
    s = r.bm25_scores(chunks, ["ragdoll collide"])
    assert int(np.argmax(s[0])) == 2


def test_summarise_and_bootstrap() -> None:
    ranks = np.array([1, 2, 10, 30])
    m = r.summarise(ranks)
    assert m["recall@1"] == 0.25 and m["recall@10"] == 0.75
    assert np.isclose(m["mrr"], (1 + 0.5 + 0.1 + 1 / 30) / 4)
    lo, hi = r.bootstrap(ranks, "mrr")
    assert lo <= m["mrr"] <= hi
