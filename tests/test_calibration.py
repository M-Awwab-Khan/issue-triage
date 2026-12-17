import numpy as np
import pytest

from triage.eval.calibration import (
    bce_sigmoid,
    ece,
    fit_temperature,
    nll_softmax,
    reliability,
    sigmoid_probs,
    softmax_probs,
)


def test_ece_by_hand() -> None:
    # bin [0.8, 0.9): two cases at 0.85, one right -> accuracy 0.5, confidence 0.85, gap 0.35
    # bin [0.0, 0.1): two cases at 0.05, none right -> accuracy 0, confidence 0.05, gap 0.05
    prob = np.array([0.85, 0.85, 0.05, 0.05])
    correct = np.array([1, 0, 0, 0])
    assert ece(prob, correct) == pytest.approx((2 * 0.35 + 2 * 0.05) / 4)


def test_a_probability_of_exactly_one_lands_in_the_last_bin_and_empty_bins_do_not_count() -> None:
    r = reliability(np.array([1.0, 1.0]), np.array([1, 1]), n_bins=10)
    assert r.count[-1] == 2 and r.count[:-1].sum() == 0
    assert np.isnan(r.accuracy[0])
    assert ece(np.array([1.0, 1.0]), np.array([1, 1])) == 0.0


def test_a_calibrated_model_has_small_ece_and_an_overconfident_one_has_large_ece() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = rng.random(20000) < p  # outcomes drawn with exactly those probabilities
    assert ece(p, y) < 0.02
    assert ece(np.clip(p * 1.0 + (p - 0.5) * 0.6, 0.01, 0.99), y) > 0.08  # pushed to the extremes


def test_temperature_recovers_the_softening_that_was_applied_to_the_logits() -> None:
    rng = np.random.default_rng(1)
    z = rng.normal(size=(20000, 4)) * 2.0
    labels = np.array([rng.choice(4, p=p) for p in softmax_probs(z)])
    inflated = z * 2.5  # a model that is 2.5 times too sure
    assert fit_temperature(inflated, labels, "softmax") == pytest.approx(2.5, rel=0.1)
    t = fit_temperature(inflated, labels, "softmax")
    assert nll_softmax(inflated, labels, t) < nll_softmax(inflated, labels, 1.0)


def test_sigmoid_temperature_and_unknown_kind() -> None:
    rng = np.random.default_rng(2)
    z = rng.normal(size=(30000, 3)) * 1.5
    y = rng.random(z.shape) < sigmoid_probs(z)
    assert fit_temperature(z * 3.0, y, "sigmoid") == pytest.approx(3.0, rel=0.1)
    assert bce_sigmoid(z * 3.0, y, 3.0) < bce_sigmoid(z * 3.0, y, 1.0)
    with pytest.raises(ValueError, match="kind"):
        fit_temperature(z, y, "other")


def test_temperature_never_changes_which_class_is_on_top() -> None:
    z = np.random.default_rng(3).normal(size=(50, 5))
    assert (softmax_probs(z, 4.0).argmax(1) == z.argmax(1)).all()
    assert (softmax_probs(z, 0.3).argmax(1) == z.argmax(1)).all()
