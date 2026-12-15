"""Turn logits into predictions: the rules shared by training, the notebook and the local replay.

No torch here, so the replay script and the tests of the evaluation do not need it.
"""

from __future__ import annotations

import numpy as np

AREA_THRESHOLD = 0.5  # the same rule as the Phase 1 area baseline: score >= 0.5, top area always in
FLAG_THRESHOLD = 0.5


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def area_prediction(area_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(predicted areas as a boolean matrix, index of the top-scored area): the Phase 1 rule."""
    prob = sigmoid(area_logits)
    top = prob.argmax(axis=1)
    pred = prob >= AREA_THRESHOLD
    pred[np.arange(len(pred)), top] = True  # every issue gets at least one suggestion
    return pred, top


def flag_prediction(flag_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(predicted flags as a boolean matrix, index of the top-scored flag; metrics ignore it)."""
    return sigmoid(flag_logits) >= FLAG_THRESHOLD, flag_logits.argmax(axis=1)
