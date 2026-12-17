"""Calibration: do predicted probabilities mean what they say?

A model is calibrated when, among the cases it gives probability 0.8, about 80% are right. These
functions measure that (reliability bins, expected calibration error) and fix a simple, common
miscalibration with one number, the temperature `T`: probabilities are `softmax(z / T)` for a
single-label head and `sigmoid(z / T)` for a multi-label one. `T > 1` softens an overconfident
model. Temperature scaling cannot change which class is on top, so accuracy and precision@1 do
not move.

Everything is plain numpy/scipy, so it can be tested without a model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp

T_BOUNDS = (0.05, 20.0)  # temperature search range (log scale)


@dataclass(frozen=True)
class Reliability:
    """Per-bin view of confidence against outcome: `edges` has n_bins + 1 entries."""

    edges: np.ndarray
    count: np.ndarray  # cases per bin
    confidence: np.ndarray  # mean predicted probability per bin (nan for an empty bin)
    accuracy: np.ndarray  # fraction correct per bin (nan for an empty bin)


def reliability(prob: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> Reliability:
    """Group cases by predicted probability (equal-width bins on [0, 1]) and compare with outcomes.

    `prob` is the probability the model gave to what it predicted (or to "yes"); `correct` is 1
    where    that turned out right. A probability of exactly 1 falls in the last bin.
    """
    p = np.asarray(prob, dtype=np.float64)
    c = np.asarray(correct, dtype=np.float64)
    if p.shape != c.shape:
        raise ValueError("prob and correct must have the same shape")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.minimum(np.digitize(p, edges[1:-1]), n_bins - 1)
    count = np.bincount(which, minlength=n_bins).astype(np.float64)
    conf_sum = np.bincount(which, weights=p, minlength=n_bins)
    acc_sum = np.bincount(which, weights=c, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        conf = np.where(count > 0, conf_sum / count, np.nan)
        acc = np.where(count > 0, acc_sum / count, np.nan)
    return Reliability(edges, count, conf, acc)


def ece(prob: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error: the average gap |accuracy - confidence| over bins, weighted by
    how many cases each bin holds. 0 is perfect; 0.05 means off by 5 points on average."""
    r = reliability(prob, correct, n_bins)
    n = r.count.sum()
    if n == 0:
        return float("nan")
    gap = np.nan_to_num(np.abs(r.accuracy - r.confidence))
    return float((r.count / n * gap).sum())


def softmax_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    return np.asarray(np.exp(z - logsumexp(z, axis=-1, keepdims=True)))


def sigmoid_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return np.asarray(expit(np.asarray(logits, dtype=np.float64) / temperature))


def nll_softmax(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Mean negative log-likelihood of the true class (labels are class indices)."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    logp = z - logsumexp(z, axis=-1, keepdims=True)
    return float(-logp[np.arange(len(z)), labels].mean())


def bce_sigmoid(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    """Mean binary cross-entropy of independent yes/no outputs."""
    p = np.clip(sigmoid_probs(logits, temperature), 1e-12, 1 - 1e-12)
    t = np.asarray(y, dtype=np.float64)
    return float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean())


def fit_temperature(logits: np.ndarray, target: np.ndarray, kind: str) -> float:
    """The T that minimises log-loss on the given cases. kind: "softmax" (target = class indices)
    or "sigmoid" (target = 0/1 matrix like `logits`)."""
    if kind == "softmax":

        def loss(log_t: float) -> float:
            return nll_softmax(logits, target, float(np.exp(log_t)))

    elif kind == "sigmoid":

        def loss(log_t: float) -> float:
            return bce_sigmoid(logits, target, float(np.exp(log_t)))

    else:
        raise ValueError("kind must be 'softmax' or 'sigmoid'")
    res = minimize_scalar(loss, bounds=tuple(np.log(T_BOUNDS)), method="bounded")
    return float(np.exp(res.x))
