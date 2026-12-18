import json

import numpy as np
import pandas as pd
import pytest

from triage.dedup.evaluate import evaluate, paired_difference, per_query_values
from triage.dedup.pairs import build_pairs, build_queries, components, extract_links, split_queries
from triage.dedup.retrieval import Representation, bm25, rank_of_best_relevant, tfidf
from triage.dedup.text import retrieval_text, strip_template


def _payload(events: list[dict]) -> str:
    return json.dumps({"timelineItems": {"nodes": events}})


def _closed(of: int) -> dict:
    return {"__typename": "ClosedEvent", "duplicateOf": {"number": of}}


def _marked(dup: int, canon: int) -> dict:
    return {
        "__typename": "MarkedAsDuplicateEvent",
        "duplicate": {"number": dup},
        "canonical": {"number": canon},
    }


T = {
    n: pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=d)
    for n, d in {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 9: 9}.items()
}


def test_links_from_both_sides_and_ordering_by_creation_time() -> None:
    assert extract_links(5, json.loads(_payload([_closed(2)]))) == [(5, 2, "closed")]
    assert extract_links(2, json.loads(_payload([_marked(5, 2)]))) == [(5, 2, "marked")]
    rows = [
        (5, _payload([_closed(2)])),  # 5 closed as a duplicate of 2
        (2, _payload([_marked(5, 2)])),  # the same pair seen from the original's side
        (1, _payload([_closed(3)])),  # 1 is OLDER than 3: the later issue (3) is still the query
        (4, _payload([_closed(99)])),  # 99 is not in the dataset: dropped
        (9, _payload([_closed(9)])),  # a self link: dropped
    ]
    pairs = build_pairs(rows, T)
    got = {(int(r.query), int(r.target)): r.source for r in pairs.itertuples()}
    assert got == {(5, 2): "both", (3, 1): "closed"}


def test_relevance_is_the_earlier_members_of_the_component() -> None:
    pairs = pd.DataFrame(
        {
            "query": [2, 3, 5],
            "target": [1, 1, 4],
            "query_created": [T[2], T[3], T[5]],
            "target_created": [T[1], T[1], T[4]],
            "source": ["closed"] * 3,
        }
    )
    comp = components(pairs)
    assert comp[1] == comp[2] == comp[3] and comp[4] == comp[5] and comp[1] != comp[4]
    q = build_queries(pairs, T)
    rel = {int(n): set(r.tolist()) for n, r in zip(q.number, q.relevant, strict=True)}
    # 3's duplicate 2 is also a duplicate of 1, so both count; 2 does not count for 2's own query
    assert rel == {2: {1}, 3: {1, 2}, 5: {4}}
    direct = build_queries(pairs, T, relevance="direct")
    assert {int(n): set(r.tolist()) for n, r in zip(direct.number, direct.relevant, strict=True)}[
        3
    ] == {1}
    with pytest.raises(ValueError, match="relevance"):
        build_queries(pairs, T, relevance="other")


def test_a_later_member_is_never_relevant_to_an_earlier_query() -> None:
    pairs = pd.DataFrame(
        {
            "query": [2, 3],
            "target": [1, 1],
            "query_created": [T[2], T[3]],
            "target_created": [T[1], T[1]],
            "source": ["closed", "closed"],
        }
    )
    q = build_queries(pairs, T)
    rel = {int(n): set(r.tolist()) for n, r in zip(q.number, q.relevant, strict=True)}
    assert 3 not in rel[2]


def test_split_by_query_time() -> None:
    pairs = pd.DataFrame(
        {
            "query": [2, 9],
            "target": [1, 1],
            "query_created": [T[2], T[9]],
            "target_created": [T[1], T[1]],
            "source": ["closed"] * 2,
        }
    )
    q = build_queries(pairs, T)
    s = split_queries(q, pd.Timestamp("2024-01-05", tz="UTC"), pd.Timestamp("2024-01-08", tz="UTC"))
    assert (
        s["train"].tolist() == [0] and s["validation"].tolist() == [] and s["test"].tolist() == [1]
    )


def test_template_is_stripped() -> None:
    body = (
        "### Tested versions\n\n4.4\n\n### System information\n\nWindows 11, RTX 4070\n\n"
        "### Issue description\n\nCrash when saving.\n"
    )
    clean = strip_template(body)
    assert "Windows" not in clean and "###" not in clean
    assert "Crash when saving." in clean and "4.4" in clean
    assert retrieval_text("T", body, "title") == "T"
    assert "###" in retrieval_text("T", body, "full") and "###" not in retrieval_text("T", body)
    assert retrieval_text(None, float("nan")) == ""
    with pytest.raises(ValueError, match="mode"):
        retrieval_text("T", body, "other")


def test_bm25_matches_the_formula_by_hand() -> None:
    texts = ["alpha beta", "alpha gamma gamma", "beta gamma"]
    rep = bm25(texts, np.ones(3, bool), k1=1.2, b=0.75, min_df=1, max_df=1.0)
    scores = rep.queries[[0]] @ rep.docs.T
    got = scores.toarray()[0]
    n, avg = 3, (2 + 3 + 2) / 3

    def idf(df: int) -> float:
        return float(np.log(1 + (n - df + 0.5) / (df + 0.5)))

    def term(tf: float, length: int, df: int) -> float:
        return idf(df) * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg))

    # query "alpha beta": both terms have df 2
    assert got[1] == pytest.approx(term(1, 3, 2))  # doc 1 has only "alpha" among the query terms
    assert got[2] == pytest.approx(term(1, 2, 2))  # doc 2 has only "beta"
    assert got[0] == pytest.approx(2 * term(1, 2, 2))  # doc 0 has both


def test_tfidf_is_a_cosine_and_fit_uses_only_the_chosen_issues() -> None:
    texts = ["crash on save", "crash on save", "shader glitch"]
    rep = tfidf(texts, np.array([True, True, False]), min_df=1, max_df=1.0)
    s = (rep.queries[[0]] @ rep.docs.T).toarray()[0]
    assert (
        s[0] == pytest.approx(1.0) and s[1] == pytest.approx(1.0) and s[2] == 0.0
    )  # "shader" unseen


def test_rank_uses_only_earlier_issues_and_counts_ties_against_the_method() -> None:
    docs = np.array([[1.0], [0.0], [0.5], [0.9], [0.0]])
    rep = Representation(np.ones((5, 1)), docs)
    # query at row 3, relevant row 0 (score 1.0): the best candidate, rank 1
    assert rank_of_best_relevant(rep, np.array([3]), [np.array([0])]).tolist() == [1]
    # query at row 3, relevant row 2 (0.5): row 0 scores higher, row 1 lower: rank 2
    assert rank_of_best_relevant(rep, np.array([3]), [np.array([2])]).tolist() == [2]
    # row 4 (score 0.0, later than the query at row 3) is not a candidate and never counted
    assert rank_of_best_relevant(rep, np.array([3]), [np.array([1])]).tolist() == [3]
    # a constant scorer: rank = number of candidates (ties against the method)
    flat = Representation(np.ones((5, 1)), np.ones((5, 1)))
    assert rank_of_best_relevant(flat, np.array([4]), [np.array([1])]).tolist() == [4]
    with pytest.raises(ValueError, match="before its query"):
        rank_of_best_relevant(rep, np.array([2]), [np.array([3])])


def test_metrics_by_hand_and_bootstrap() -> None:
    ranks = np.array([1, 2, 11, 60])
    v = per_query_values(ranks)
    assert (
        v["recall@1"].mean() == 0.25
        and v["recall@10"].mean() == 0.5
        and v["recall@50"].mean() == 0.75
    )
    assert v["mrr"].mean() == pytest.approx((1 + 0.5 + 1 / 11 + 1 / 60) / 4)
    weeks = np.array(["w1", "w1", "w2", "w3"])
    r = evaluate(ranks, weeks, n_boot=200, seed=1)
    value, low, high = r["mrr"]
    assert low <= value <= high
    same = paired_difference(ranks, ranks, weeks, n_boot=200)
    assert all(x == (0.0, 0.0, 0.0) for x in same.values())
    with pytest.raises(ValueError, match="n_boot"):
        evaluate(ranks, weeks, n_boot=10)
    with pytest.raises(ValueError, match="same queries"):
        paired_difference(ranks, ranks[:2], weeks)


def test_pooling_cls_vs_mean_ignores_padding() -> None:
    import torch

    from triage.dedup.embed import pool

    hidden = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])  # the third token is padding
    assert pool(hidden, mask, "cls").tolist() == [[1.0, 0.0]]
    assert pool(hidden, mask, "mean").tolist() == [[2.0, 0.0]]
    with pytest.raises(ValueError, match="pooling"):
        pool(hidden, mask, "max")


def test_rerank_reorders_only_the_first_k_and_rrf_fuses_orders() -> None:
    from triage.dedup.candidates import rank_in_lists
    from triage.dedup.rerank import reorder, rrf

    cand = np.array([[10, 11, 12, 13]])
    scores = np.array([[0.1, 0.9, 0.5, 5.0]])  # the reranker likes 13 most, but only sees 3 pairs
    assert reorder(cand, scores).tolist() == [[13, 11, 12, 10]]
    assert reorder(cand, scores, k=3).tolist() == [[11, 12, 10, 13]]
    assert reorder(cand, np.zeros((1, 4))).tolist() == [
        [10, 11, 12, 13]
    ]  # ties keep first-stage order
    # fusion: 11 is 2nd for both stages; 13 is 4th then 1st; 10 is 1st then 4th. 11 wins on the sum
    fused = rrf(cand, scores)[0].tolist()
    assert fused[0] == 11 and fused[3] == 12 and sorted(fused) == [10, 11, 12, 13]
    assert rrf(cand, np.array([[4.0, 3.0, 2.0, 1.0]])).tolist() == [[10, 11, 12, 13]]
    with pytest.raises(ValueError, match="k must"):
        reorder(cand, scores, k=5)
    # rank inside a list; a list without a relevant issue keeps its fallback rank
    ranks = rank_in_lists(
        np.array([[5, 6, 7], [5, 6, 7]]), [np.array([7, 99]), np.array([42])], np.array([9, 77])
    )
    assert ranks.tolist() == [3, 77]


def test_contrastive_loss_masks_the_querys_own_duplicate_group() -> None:
    import torch

    from triage.dedup.finetune import contrastive_loss

    # two queries; documents: positive of q0, positive of q1, and a hard negative
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]])
    none = torch.tensor([-1, -1])
    free = contrastive_loss(q, d, none, torch.tensor([-1, -1, -1]), scale=1.0)
    manual = torch.nn.functional.cross_entropy(q @ d.T, torch.arange(2))
    assert torch.isclose(free, manual)
    # the hard negative (doc 2) is in q0's duplicate group: it must be removed from q0's softmax
    masked = contrastive_loss(q, d, torch.tensor([7, -1]), torch.tensor([7, -1, 7]), scale=1.0)
    s0 = (q @ d.T)[0, :2]  # q0 now competes only with doc 1
    s1 = (q @ d.T)[1]
    expected = (-torch.log_softmax(s0, 0)[0] + -torch.log_softmax(s1, 0)[1]) / 2
    assert torch.isclose(masked, expected)
    # a query's own positive is never masked even though it shares the group id
    own = contrastive_loss(q, d, torch.tensor([7, 8]), torch.tensor([7, 8, -1]), scale=1.0)
    assert torch.isfinite(own)
