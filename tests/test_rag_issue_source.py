import numpy as np

from triage.rag import issue_source as s


def test_build_text_caps_lengths():
    t = s.build_text("T", "b" * 5000, ["x" * 2000, "y" * 2000, "z" * 2000])
    assert t.count("Maintainer reply:") == 3
    assert len(t) < 1000 + 1500 + 200
    assert t.startswith("T\n\n" + "b" * 1000)


def test_resolve_links_exact_unique_and_ambiguous():
    paths = {"a/b.rst", "c/d.rst", "e/d.rst", "x/only.rst"}
    by_name = {"b.rst": {"a/b.rst"}, "d.rst": {"c/d.rst", "e/d.rst"}, "only.rst": {"x/only.rst"}}
    text = (
        "see docs.godotengine.org/en/stable/a/b.html and "
        "docs.godotengine.org/en/latest/old/only.html and docs.godotengine.org/en/3.5/z/d.html"
    )
    assert s.resolve_links(text, paths, by_name) == {"a/b.rst", "x/only.rst"}


def test_eligible_time_and_self():
    created = np.array([1, 2, 9])
    last = np.array([3, 4, 10])
    number = np.array([10, 11, 12])
    got = s.eligible(np.array([5, 5]), np.array([99, 10]), created, last, number)
    assert got.tolist() == [[True, True, False], [False, True, False]]


def test_page_scores_max_per_page():
    sc = np.array([[1.0, 5.0, 2.0]])
    assert s.page_scores(sc, np.array([0, 0, 1]), 3)[0].tolist() == [5.0, 2.0, -np.inf]


def test_votes_and_fusion_promote_voted_page():
    issue_scores = np.array([[0.9, 0.8, -np.inf]])
    votes = s.issue_votes(issue_scores, [[0], [0, 1], [2]], n_pages=3, top=2)
    assert votes[0, 0] == 1 / 61 and votes[0, 1] == 1 / 62 and votes[0, 2] == 0
    docs = np.array([[0.1, 0.5, 0.4]])  # docs alone would rank page 1 first
    fused = s.fuse_pages(docs, votes)
    assert fused[0].argmax() == 1  # voted by the second issue and first in the docs ranking
    assert fused[0, 0] > fused[0, 2]  # page 0 was last in docs but gained from the first vote
