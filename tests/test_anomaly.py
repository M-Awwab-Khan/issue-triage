"""Phase 8.4: the burst detectors are causal and catch an obvious burst."""

import numpy as np

from triage.monitor import anomaly


def _series(n=300, seed=0):
    rng = np.random.default_rng(seed)
    dow = np.arange(n) % 7
    x = rng.poisson(12 + 4 * (dow < 5)).astype(float)
    return x, dow


def test_a_spike_is_caught_by_m0_and_m1_and_a_quiet_series_is_mostly_silent():
    x, _ = _series()
    y = x.copy()
    y[200:202] += 60
    for fn in (anomaly.m0, anomaly.m1):
        assert fn(y, 3.0)[200:202].any()
        assert fn(x, 3.0)[anomaly.WARMUP :].mean() < 0.05


def test_detectors_are_causal_changing_the_future_does_not_change_the_past():
    x, dow = _series()
    y = x.copy()
    y[250:] += 100
    forest, cut = anomaly.m2_fit(x[:200], dow[:200], 0.05)
    for a, b in (
        (anomaly.m0(x, 2.0), anomaly.m0(y, 2.0)),
        (anomaly.m1(x, 2.0), anomaly.m1(y, 2.0)),
        (anomaly.m2(x, dow, forest, cut), anomaly.m2(y, dow, forest, cut)),
    ):
        assert (a[:250] == b[:250]).all()


def test_no_alerts_during_warmup():
    x, dow = _series()
    x[:10] = 500
    assert not anomaly.m0(x, 1.0)[: anomaly.WARMUP].any()
    assert not anomaly.m1(x, 1.0)[: anomaly.WARMUP].any()
