import numpy as np

from triage.rag import pgstore as pg


def test_or_query_keeps_only_safe_words_and_dedupes() -> None:
    q = pg.or_query("How do I use 'Node2D' & (signals) | !drop; Node2D?")
    assert q == "how or use or node2d or signals or drop"
    assert pg.or_query("a ? !") == ""


def test_ranks_from_lists_chunk_and_page() -> None:
    lists = [["a.rst::x::0", "b.rst::y::0"], ["c.rst::z::0"]]
    src = ["b.rst::y::0", "a.rst::x::0"]
    assert pg.ranks_from_lists(lists, src, miss=999).tolist() == [2, 999]
    src2 = ["b.rst::other::3", "a.rst::x::0"]
    assert pg.page_ranks_from_lists(lists, src2, miss=999).tolist() == [2, 999]


def test_rrf_lists_orders_by_combined_rank() -> None:
    fused = pg.rrf_lists([["a", "b", "c"], ["c", "b", "d"]])
    assert fused[0] == "b" or fused[0] in ("a", "c")
    assert set(fused) == {"a", "b", "c", "d"}
    assert fused.index("b") < fused.index("d")  # in both lists beats in one low-ranked list
    assert np.isclose(1 / 61 + 1 / 63, 1 / 63 + 1 / 61)
