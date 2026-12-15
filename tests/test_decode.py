import numpy as np

from triage.nn.decode import area_prediction, flag_prediction, sigmoid


def test_sigmoid_is_a_probability_and_half_at_zero() -> None:
    x = np.array([-50.0, 0.0, 50.0])
    p = sigmoid(x)
    assert p[1] == 0.5 and 0.0 <= p[0] < 1e-6 and 1.0 - p[2] < 1e-6


def test_a_flag_is_predicted_at_probability_one_half_or_more() -> None:
    logits = np.array([[0.3, -0.3, 0.0, 2.0]])  # probabilities 0.57, 0.43, 0.50, 0.88
    pred, top = flag_prediction(logits)
    assert pred.tolist() == [[True, False, True, True]]
    assert top.tolist() == [3]


def test_areas_use_the_same_threshold_and_always_include_the_top_one() -> None:
    logits = np.array([[0.3, -0.3, -2.0], [-1.0, -3.0, -2.0]])
    pred, top = area_prediction(logits)
    assert pred.tolist() == [[True, False, False], [True, False, False]]  # row 2: forced top
    assert top.tolist() == [0, 0]
