import numpy as np

from triage.nn.decode import area_prediction, sigmoid
from triage.nn.thresholds import block_of, crossfit, decode, tune


def _prob_truth(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    truth = rng.random((n, 3)) < [0.5, 0.2, 0.01]
    # area 1's scores are shrunk: its positives sit around 0.3, negatives around 0.1
    prob = np.where(truth, [0.9, 0.3, 0.9], [0.1, 0.1, 0.1]) + rng.normal(0, 0.02, (n, 3))
    return np.clip(prob, 0.001, 0.999), truth


def test_decode_with_half_matches_the_shared_rule_and_keeps_the_top_area() -> None:
    logits = np.random.default_rng(1).normal(0, 2, (50, 4))
    pred, top = decode(sigmoid(logits), np.full(4, 0.5))
    ref_pred, ref_top = area_prediction(logits)
    assert (pred == ref_pred).all() and (top == ref_top).all()
    low = decode(np.full((2, 3), 0.01), np.array([0.5, 0.5, 0.5]))[0]
    assert low.sum(axis=1).tolist() == [1, 1]  # nothing passes, the top one is still included


def test_per_area_threshold_finds_the_right_value_and_small_areas_keep_the_default() -> None:
    prob, truth = _prob_truth()
    thr = tune(prob, truth, per_area=True, min_positives=10)
    assert thr[0] == 0.5 or 0.15 <= thr[0] <= 0.85  # separable: anything between the groups works
    assert 0.1 < thr[1] <= 0.3  # the shrunk area needs a lower threshold than 0.5
    assert truth[:, 2].sum() < 10 and thr[2] == 0.5  # too few positives: default


def test_global_threshold_is_one_value_for_all_areas() -> None:
    prob, truth = _prob_truth()
    thr = tune(prob, truth, per_area=False)
    assert len(set(thr.tolist())) == 1


def test_blocks_are_consecutive_weeks() -> None:
    weeks = np.array(["2024-W01", "2024-W02", "2024-W02", "2024-W03", "2024-W04", "2024-W01"])
    assert block_of(weeks, 2).tolist() == [0, 0, 0, 1, 1, 0]


def test_crossfit_never_uses_a_rows_own_block() -> None:
    # block 0: positives of area 0 only reach 0.3 (best threshold about 0.2); in block 1 the
    # negatives reach 0.7 (best about 0.8). Each block must get the other's value, not its own.
    # Area 1 is always present with the top score, so area 0 is never forced in as the top one.
    n = 200
    rng = np.random.default_rng(2)
    weeks = np.array(["w1"] * n + ["w2"] * n)
    truth = np.ones((2 * n, 2), dtype=bool)
    truth[:, 0] = rng.random(2 * n) < 0.5
    prob = np.full((2 * n, 2), 0.99)
    prob[:n, 0] = np.where(truth[:n, 0], 0.3, 0.1)
    prob[n:, 0] = np.where(truth[n:, 0], 0.95, 0.7)
    _, _, used = crossfit(prob, truth, weeks, per_area=True, n_blocks=2)
    own0 = tune(prob[:n], truth[:n], per_area=True)[0]
    own1 = tune(prob[n:], truth[n:], per_area=True)[0]
    assert own0 != own1
    assert used[0, 0] == own1 and used[n, 0] == own0


def test_an_area_with_too_few_positives_keeps_the_default_even_if_another_value_looks_better() -> (
    None
):
    n = 100
    truth = np.zeros((n, 2), dtype=bool)
    truth[:, 0] = True  # area 0 always present, top score
    truth[:3, 1] = True  # area 1: 3 positives, scored 0.3 (a threshold of 0.2 would find all 3)
    prob = np.full((n, 2), 0.99)
    prob[:, 1] = np.where(truth[:, 1], 0.3, 0.05)
    assert tune(prob, truth, per_area=True, min_positives=10)[1] == 0.5
    assert tune(prob, truth, per_area=True, min_positives=3)[1] < 0.31
