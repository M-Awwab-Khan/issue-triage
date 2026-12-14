import numpy as np
import pytest
from sklearn import metrics as skm

from triage.eval import multilabel as ML

AREAS = ["a", "b", "c"]


def test_hand_computed_example() -> None:
    """Every number below can be derived on paper from the per-area counts."""
    #        a  b  c
    y = np.array(
        [
            [1, 1, 0],  # issue 0 has areas a and b
            [0, 1, 0],  # issue 1
            [0, 0, 1],  # issue 2
            [1, 0, 0],  # issue 3
        ],
        dtype=bool,
    )
    p = np.array(
        [
            [1, 0, 0],  # found a, missed b
            [0, 1, 1],  # found b, extra c
            [0, 0, 0],  # missed c entirely
            [1, 0, 0],  # found a
        ],
        dtype=bool,
    )
    top = np.array([0, 1, 2, 0])  # issue 2's top area is c, which is a true area; and so on
    ev = ML.evaluate_multilabel(y, p, top, AREAS, n_boot=100)
    # a: tp 2 fp 0 fn 0 -> f1 1.0 | b: tp 1 fp 0 fn 1 -> 2/3 | c: tp 0 fp 1 fn 1 -> 0
    assert ev.per_label["f1"].tolist() == pytest.approx([1.0, 2 / 3, 0.0])
    assert ev.per_label["precision"].tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert ev.per_label["recall"].tolist() == pytest.approx([1.0, 1 / 2, 0.0])
    assert ev.macro_f1 == pytest.approx((1.0 + 2 / 3 + 0.0) / 3)
    # micro: tp 3, fp 1, fn 2 -> 6 / (6 + 1 + 2)
    assert ev.micro_f1 == pytest.approx(6 / 9)
    # precision@1: tops are a, b, c, a; all four are true areas of their issue
    assert ev.p_at_1 == pytest.approx(1.0)
    assert ev.n == 4


def test_precision_at_1_counts_only_the_top_area() -> None:
    y = np.array([[1, 0], [0, 1], [1, 1]], dtype=bool)
    p = np.ones_like(y)  # predicting everything does not help p@1; only the top counts
    top = np.array([1, 1, 0])  # wrong, right, right
    ev = ML.evaluate_multilabel(y, p, top, ["a", "b"], n_boot=100)
    assert ev.p_at_1 == pytest.approx(2 / 3)


@pytest.mark.parametrize("seed", range(6))
def test_matches_scikit_learn(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, k = 500, 6
    y = rng.random((n, k)) < np.linspace(0.4, 0.03, k)  # unbalanced areas
    p = np.where(rng.random((n, k)) < 0.75, y, rng.random((n, k)) < 0.2)
    top = rng.integers(0, k, size=n)
    ev = ML.evaluate_multilabel(y, p, top, [f"a{i}" for i in range(k)], n_boot=100)
    present = y.sum(0) > 0
    assert ev.micro_f1 == pytest.approx(skm.f1_score(y, p, average="micro", zero_division=0))
    assert ev.macro_f1 == pytest.approx(
        skm.f1_score(y[:, present], p[:, present], average="macro", zero_division=0)
    )
    assert ev.per_label["f1"].to_numpy() == pytest.approx(
        skm.f1_score(y, p, average=None, zero_division=0)
    )


def test_macro_f1_ignores_areas_with_no_true_example() -> None:
    y = np.array([[1, 0], [1, 0]], dtype=bool)  # area b never occurs
    p = np.array([[1, 1], [1, 0]], dtype=bool)  # and is predicted once (a false positive)
    ev = ML.evaluate_multilabel(y, p, np.array([0, 0]), ["a", "b"], n_boot=100)
    assert ev.macro_f1 == pytest.approx(1.0)  # only area a counts, and it is perfect
    assert ev.micro_f1 == pytest.approx(4 / 5)  # the false positive still costs micro-F1
    assert "f1_b" not in ev.ci


def test_interval_contains_point_and_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    n, k = 800, 5
    y = rng.random((n, k)) < 0.25
    p = np.where(rng.random((n, k)) < 0.8, y, ~y)
    top = rng.integers(0, k, size=n)
    weeks = np.arange(n) // 20
    names = [f"a{i}" for i in range(k)]
    e1 = ML.evaluate_multilabel(y, p, top, names, groups=weeks, n_boot=300, seed=1)
    e2 = ML.evaluate_multilabel(y, p, top, names, groups=weeks, n_boot=300, seed=1)
    assert e1.ci == e2.ci
    for name in ("macro_f1", "micro_f1", "p_at_1"):
        iv = e1.ci[name]
        assert iv.low <= getattr(e1, name) <= iv.high
        assert iv.high > iv.low


def test_more_data_gives_a_narrower_interval() -> None:
    def width(n: int) -> float:
        rng = np.random.default_rng(3)
        y = rng.random((n, 4)) < 0.3
        p = np.where(rng.random((n, 4)) < 0.8, y, ~y)
        top = rng.integers(0, 4, size=n)
        iv = ML.evaluate_multilabel(y, p, top, list("abcd"), n_boot=400, seed=0).ci["macro_f1"]
        return iv.high - iv.low

    assert width(4000) < width(400)


def test_paired_identical_models_have_zero_difference() -> None:
    rng = np.random.default_rng(1)
    y = rng.random((300, 4)) < 0.3
    p = rng.random((300, 4)) < 0.3
    top = rng.integers(0, 4, size=300)
    d = ML.paired_difference_multilabel(y, p, top, p, top, groups=np.arange(300) // 10, n_boot=200)
    assert d.macro_f1 == 0.0
    assert d.ci["macro_f1"] == ML.Interval(0.0, 0.0)
    assert not d.a_beats_b  # an interval that is exactly zero is not "above zero"


def test_paired_clearly_better_model_beats_the_worse_one() -> None:
    rng = np.random.default_rng(2)
    n, k = 1500, 4
    y = rng.random((n, k)) < 0.3
    good = np.where(rng.random((n, k)) < 0.9, y, ~y)
    bad = np.where(rng.random((n, k)) < 0.55, y, ~y)
    top_good = np.where(y.any(1), y.argmax(1), 0)
    top_bad = rng.integers(0, k, size=n)
    d = ML.paired_difference_multilabel(
        y, good, top_good, bad, top_bad, groups=np.arange(n) // 25, n_boot=300
    )
    assert d.a_beats_b
    assert d.macro_f1 > 0.1 and d.p_at_1 > 0.1
    reverse = ML.paired_difference_multilabel(
        y, bad, top_bad, good, top_good, groups=np.arange(n) // 25, n_boot=300
    )
    assert not reverse.a_beats_b
    assert reverse.macro_f1 == pytest.approx(-d.macro_f1)


def test_input_validation() -> None:
    y = np.zeros((3, 2), dtype=bool)
    with pytest.raises(ValueError, match="same shape"):
        ML.evaluate_multilabel(y, np.zeros((3, 3), dtype=bool), np.zeros(3, int), ["a", "b"])
    with pytest.raises(ValueError, match="top"):
        ML.evaluate_multilabel(y, y, np.array([0, 1, 2]), ["a", "b"])
    with pytest.raises(ValueError, match="labels"):
        ML.evaluate_multilabel(y, y, np.zeros(3, int), ["a"])
    with pytest.raises(ValueError, match="empty"):
        ML.evaluate_multilabel(y[:0], y[:0], np.zeros(0, int), ["a", "b"])
    with pytest.raises(ValueError, match="n_boot"):
        ML.evaluate_multilabel(y, y, np.zeros(3, int), ["a", "b"], n_boot=10)


def test_a_beats_b_needs_the_whole_interval_above_zero() -> None:
    """A is ahead by a point estimate, but only on a few issues, so the interval still reaches
    below 0."""
    rng = np.random.default_rng(5)
    n, k = 200, 3
    y = rng.random((n, k)) < 0.3
    b = np.where(rng.random((n, k)) < 0.8, y, ~y)
    a = b.copy()
    flip = np.flatnonzero((a != y).any(axis=1))[:4]  # fix four of B's mistakes, nothing else
    a[flip] = y[flip]
    top = np.where(y.any(1), y.argmax(1), 0)
    d = ML.paired_difference_multilabel(y, a, top, b, top, groups=np.arange(n) // 10, n_boot=500)
    assert d.macro_f1 > 0.0
    assert d.ci["macro_f1"].low <= 0.0
    assert not d.a_beats_b
