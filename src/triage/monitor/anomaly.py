"""Phase 8.4: burst detectors on a daily issue-count series. All are causal: day t uses the days
before it and day t itself, never later days, so offline numbers describe what a live job would do.

M0  rolling mean + k standard deviations of the previous 28 days (the baseline kept in every table).
M1  robust seasonal z: expected = median of the same weekday over the previous 8 weeks; scale =
    1.4826 x median absolute residual over the previous 56 days (floor 1); alert when
    (x - expected) / scale exceeds k. Rule A2 named STL; STL looks at both sides of a day, so this
    causal version replaces it.
M2  Isolation Forest on [count, count / mean28, mean7 / mean28, weekday], trained on the
    development period; alerts on the upper side only (count above its 28-day mean) with a score
    below a cut-off.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import IsolationForest

WARMUP = 56
Arr = npt.NDArray[np.float64]


def _mean_sd(x: Arr, window: int) -> tuple[Arr, Arr]:
    r = pd.Series(x).shift(1).rolling(window, min_periods=window)
    return r.mean().to_numpy(), r.std().to_numpy()


mean_sd = _mean_sd


def m0(x: Arr, k: float) -> npt.NDArray[np.bool_]:
    mu, sd = _mean_sd(x, 28)
    out = x > mu + k * np.maximum(sd, 1.0)
    out[:WARMUP] = False
    return np.asarray(out & ~np.isnan(mu))


def m1(x: Arr, k: float) -> npt.NDArray[np.bool_]:
    n = len(x)
    lags = np.full((8, n), np.nan)
    for i in range(1, 9):
        lags[i - 1, 7 * i :] = x[: n - 7 * i]
    exp = np.full(n, np.nan)
    ok = ~np.isnan(lags).any(axis=0)
    exp[ok] = np.median(lags[:, ok], axis=0)
    res = x - exp
    mad = pd.Series(np.abs(res)).shift(1).rolling(56, min_periods=56).median().to_numpy()
    z = res / np.maximum(1.4826 * mad, 1.0)
    out = np.nan_to_num(z, nan=-np.inf) > k
    out[:WARMUP] = False
    return np.asarray(out)


def m2_features(x: Arr, dow: npt.NDArray[np.int_]) -> Arr:
    m28 = np.maximum(_mean_sd(x, 28)[0], 1.0)
    m7 = _mean_sd(x, 7)[0]
    return np.column_stack([x, x / m28, m7 / m28, dow]).astype(np.float64)


def m2_fit(
    x: Arr, dow: npt.NDArray[np.int_], contamination: float
) -> tuple[IsolationForest, float]:
    f = m2_features(x, dow)[WARMUP:]
    forest = IsolationForest(n_estimators=200, random_state=42).fit(f)
    cut = float(np.quantile(forest.decision_function(f), contamination))
    return forest, cut


def m2(
    x: Arr, dow: npt.NDArray[np.int_], forest: IsolationForest, cut: float
) -> npt.NDArray[np.bool_]:
    f = m2_features(x, dow)
    ok = ~np.isnan(f).any(axis=1)
    out = np.zeros(len(x), dtype=bool)
    out[ok] = forest.decision_function(f[ok]) < cut
    m28 = _mean_sd(x, 28)[0]
    out &= np.nan_to_num(x > m28)
    out[:WARMUP] = False
    return out
