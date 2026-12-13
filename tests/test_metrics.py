import numpy as np
import pytest
from sklearn import metrics as skm

from triage.eval import metrics as M

CLASSES = ["bug", "discussion", "documentation", "enhancement"]


def test_hand_computed_example() -> None:
    """Every number below can be derived on paper from the confusion matrix."""
    classes = ["a", "b", "c"]
    y_true = ["a"] * 4 + ["b"] * 2 + ["c"] * 4
    y_pred = ["a", "a", "b", "c", "b", "c", "c", "c", "a", "c"]
    conf = M.confusion_matrix(y_true, y_pred, classes)
    #            pred a  pred b  pred c
    # true a        2       1       1
    # true b        0       1       1
    # true c        1       0       3
    assert conf.tolist() == [[2, 1, 1], [0, 1, 1], [1, 0, 3]]
    precision, recall, f1, support = M.prf_from_confusion(conf)
    # precision = diagonal / column sums (3, 2, 5); recall = diagonal / row sums (4, 2, 4)
    assert precision == pytest.approx([2 / 3, 1 / 2, 3 / 5])
    assert recall == pytest.approx([2 / 4, 1 / 2, 3 / 4])
    # f1 = 2tp / (predicted + support) = 4/7, 2/4, 6/9
    assert f1 == pytest.approx([4 / 7, 1 / 2, 6 / 9])
    assert support.tolist() == [4, 2, 4]
    assert M.macro_f1_from_confusion(conf) == pytest.approx((4 / 7 + 1 / 2 + 6 / 9) / 3)
    assert M.accuracy_from_confusion(conf) == pytest.approx(6 / 10)


@pytest.mark.parametrize("seed", range(8))
def test_matches_scikit_learn_on_random_data(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 400
    # imbalanced truth, and predictions that never use "documentation" and are noisy
    y_true = rng.choice(CLASSES, size=n, p=[0.8, 0.1, 0.05, 0.05])
    y_pred = np.where(
        rng.random(n) < 0.7, y_true, rng.choice(["bug", "discussion", "enhancement"], size=n)
    )
    p, r, f, s = skm.precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average=None, zero_division=0
    )
    conf = M.confusion_matrix(y_true, y_pred, CLASSES)
    mp, mr, mf, ms = M.prf_from_confusion(conf)
    assert mp == pytest.approx(p) and mr == pytest.approx(r) and mf == pytest.approx(f)
    assert ms.tolist() == s.tolist()
    assert conf.tolist() == skm.confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()
    assert M.macro_f1_from_confusion(conf) == pytest.approx(
        skm.f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    )
    assert M.accuracy_from_confusion(conf) == pytest.approx(skm.accuracy_score(y_true, y_pred))


def test_a_class_never_predicted_scores_zero_not_nan() -> None:
    y_true = ["bug", "bug", "discussion", "discussion"]
    y_pred = ["bug", "bug", "bug", "bug"]  # never predicts discussion
    precision, recall, f1, _ = M.prf_from_confusion(
        M.confusion_matrix(y_true, y_pred, ["bug", "discussion"])
    )
    assert precision.tolist() == [0.5, 0.0]  # 0/0 counted as 0
    assert recall.tolist() == [1.0, 0.0]
    assert f1[1] == 0.0 and not np.isnan(f1).any()


def test_a_class_with_no_examples_counts_as_zero_in_the_macro_average() -> None:
    """Documented convention: macro averages over all classes given, even an empty one."""
    y = ["bug", "bug", "bug"]
    conf = M.confusion_matrix(y, y, ["bug", "discussion"])
    assert M.macro_f1_from_confusion(conf) == pytest.approx(0.5)  # (1.0 + 0.0) / 2


def test_bad_input_fails_loudly() -> None:
    with pytest.raises(ValueError, match="not in classes"):
        M.confusion_matrix(["bug"], ["bugg"], CLASSES)  # a typo must not become "just wrong"
    with pytest.raises(ValueError, match="items"):
        M.confusion_matrix(["bug", "bug"], ["bug"], CLASSES)
    with pytest.raises(ValueError, match="empty"):
        M.evaluate([], [], CLASSES)
    with pytest.raises(ValueError, match="n_boot"):
        M.evaluate(["bug"], ["bug"], CLASSES, n_boot=10)
    with pytest.raises(ValueError, match="ci_level"):
        M.evaluate(["bug"], ["bug"], CLASSES, ci_level=1.5)


def noisy(n: int, accuracy: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y_true = rng.choice(CLASSES, size=n, p=[0.7, 0.15, 0.08, 0.07])
    wrong = rng.random(n) > accuracy
    y_pred = np.where(wrong, rng.choice(CLASSES, size=n), y_true)
    return y_true, y_pred


def test_evaluate_point_metrics_and_reproducibility() -> None:
    y_true, y_pred = noisy(500, 0.8)
    a = M.evaluate(y_true, y_pred, CLASSES, n_boot=300, seed=1)
    b = M.evaluate(y_true, y_pred, CLASSES, n_boot=300, seed=1)
    c = M.evaluate(y_true, y_pred, CLASSES, n_boot=300, seed=2)
    assert a.ci == b.ci  # same seed, same interval
    assert a.ci["macro_f1"] != c.ci["macro_f1"]  # different seed, different resamples
    assert a.macro_f1 == pytest.approx(
        skm.f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    )


def test_interval_brackets_the_point_estimate_and_shrinks_with_more_data() -> None:
    small = M.evaluate(*noisy(200, 0.8), CLASSES, n_boot=400, seed=0)
    large = M.evaluate(*noisy(5000, 0.8), CLASSES, n_boot=400, seed=0)
    for ev in (small, large):
        iv = ev.ci["macro_f1"]
        assert iv.low <= ev.macro_f1 <= iv.high
    width = lambda ev: ev.ci["macro_f1"].high - ev.ci["macro_f1"].low  # noqa: E731
    assert width(large) < width(small) / 2  # 25x the data: interval is much tighter


def test_perfect_predictions_have_a_degenerate_interval() -> None:
    y_true, _ = noisy(300, 1.0)
    ev = M.evaluate(y_true, y_true, CLASSES, n_boot=200)
    assert ev.macro_f1 == 1.0 and ev.accuracy == 1.0
    assert ev.ci["accuracy"] == M.Interval(1.0, 1.0)


def test_small_class_interval_is_wider_than_the_big_class() -> None:
    """The reason intervals exist: a class with few examples is far less certain."""
    y_true, y_pred = noisy(3000, 0.75)
    ev = M.evaluate(y_true, y_pred, CLASSES, n_boot=400)
    width = lambda name: ev.ci[name].high - ev.ci[name].low  # noqa: E731
    assert width("f1_documentation") > 2 * width("f1_bug")


def test_grouped_bootstrap_is_wider_when_errors_cluster() -> None:
    """40 weeks of 25 issues; 8 weeks are entirely wrong. Issues in a week are not independent,
    so the honest interval is the wide one that resamples whole weeks."""
    groups = np.repeat(np.arange(40), 25)
    y_true = np.array(["bug"] * 1000)
    y_pred = np.where(groups < 8, "discussion", "bug")
    by_issue = M.evaluate(y_true, y_pred, CLASSES, n_boot=500, seed=0)
    by_week = M.evaluate(y_true, y_pred, CLASSES, groups=groups, n_boot=500, seed=0)
    w = lambda ev: ev.ci["accuracy"].high - ev.ci["accuracy"].low  # noqa: E731
    assert by_issue.accuracy == by_week.accuracy == pytest.approx(0.8)
    assert w(by_week) > 3 * w(by_issue)


def test_to_metrics_is_flat_and_carries_the_intervals() -> None:
    ev = M.evaluate(*noisy(300, 0.8), CLASSES, n_boot=200)
    flat = ev.to_metrics("val_")
    assert {
        "val_macro_f1",
        "val_accuracy",
        "val_n",
        "val_f1_documentation",
        "val_support_bug",
    } <= set(flat)
    assert flat["val_macro_f1_ci_low"] <= flat["val_macro_f1"] <= flat["val_macro_f1_ci_high"]
    assert all(isinstance(v, float) for v in flat.values())


def test_paired_difference_of_identical_models_is_exactly_zero() -> None:
    y_true, y_pred = noisy(400, 0.8)
    d = M.paired_difference(y_true, y_pred, y_pred, CLASSES, n_boot=200)
    assert d.macro_f1 == 0.0 and d.macro_f1_ci == M.Interval(0.0, 0.0)
    assert not d.a_beats_b  # a tie is not a win


def test_paired_difference_detects_a_clearly_better_model_and_is_antisymmetric() -> None:
    y_true, good = noisy(1500, 0.9, seed=3)
    _, poor = noisy(1500, 0.5, seed=4)
    ab = M.paired_difference(y_true, good, poor, CLASSES, n_boot=400, seed=7)
    ba = M.paired_difference(y_true, poor, good, CLASSES, n_boot=400, seed=7)
    assert ab.a_beats_b and not ba.a_beats_b
    assert ab.macro_f1 == pytest.approx(-ba.macro_f1)
    # same resamples, so the interval flips exactly
    assert ab.macro_f1_ci.low == pytest.approx(-ba.macro_f1_ci.high)
    assert ab.macro_f1_ci.high == pytest.approx(-ba.macro_f1_ci.low)


def test_paired_difference_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        M.paired_difference(["bug", "bug"], ["bug"], ["bug", "bug"], CLASSES)


def test_interval_level_is_the_central_share_of_the_resamples() -> None:
    """ci_level=0.95 must cut 2.5% off EACH end (a one-sided cut would silently give 90%)."""
    values = np.arange(1001, dtype=float)  # percentile p of 0..1000 is exactly 10 * p
    iv95, iv50 = M._interval(values, 0.95), M._interval(values, 0.50)
    assert (iv95.low, iv95.high) == pytest.approx((25.0, 975.0))
    assert (iv50.low, iv50.high) == pytest.approx((250.0, 750.0))
