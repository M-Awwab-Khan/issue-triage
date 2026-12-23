"""Phase 8.3: PSI, KS and the dataset-drift verdict."""

import numpy as np
import pandas as pd
from scipy import stats

from triage.monitor import drift


def test_features_are_counts_only():
    f = drift.features("Crash on start", "### Issue description\nsee https://a.b/c\n```\ncode\n```")
    assert f["title_chars"] == 14 and f["code_blocks"] == 1 and f["links"] == 1
    assert f["lines"] == 5 and f["template"] == 0.0
    assert drift.features("t", "")["lines"] == 0


def test_psi_is_zero_for_the_same_sample_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.lognormal(5, 1, 5000)
    assert drift.psi(ref, ref) < 1e-9
    assert drift.psi(ref, ref * 0.5) > 0.4
    assert drift.psi(ref, rng.lognormal(5, 1, 5000)) < 0.02


def test_psi_matches_a_direct_computation():
    rng = np.random.default_rng(1)
    ref, cur = rng.normal(0, 1, 2000), rng.normal(0.3, 1, 300)
    e = drift.bin_edges(ref)
    r = np.bincount(np.searchsorted(e, ref, side="right"), minlength=len(e) + 1) / len(ref)
    c = np.bincount(np.searchsorted(e, cur, side="right"), minlength=len(e) + 1) / len(cur)
    assert abs(drift.psi(ref, cur) - float(np.sum((c - r) * np.log(c / r)))) < 1e-9


def test_ks_agrees_with_scipy_and_mostly_constant_features_do_not_break_bins():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=500), rng.normal(0.5, 1, 400)
    assert abs(drift.ks(a, b) - stats.ks_2samp(a, b).statistic) < 1e-12
    mostly_zero = np.r_[np.zeros(900), np.ones(100)]
    assert len(drift.bin_edges(mostly_zero)) <= 2
    assert drift.psi(mostly_zero, mostly_zero) < 1e-9


def test_verdict_needs_enough_issues_and_enough_flagged_features():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({f: rng.lognormal(3, 1, 4000) for f in drift.FEATURES})
    same = ref.sample(150, random_state=0)
    assert not drift.compare(ref, same)["dataset_drift"]
    shifted = same.copy()
    shifted[["title_chars", "body_chars", "lines"]] *= 0.3
    assert drift.compare(ref, shifted)["dataset_drift"]
    assert not drift.compare(ref, shifted.head(50))["dataset_drift"]  # below 100 issues: no verdict
