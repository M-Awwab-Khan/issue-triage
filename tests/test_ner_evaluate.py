import numpy as np

from triage.ner import evaluate as ev


def test_exact_and_relaxed_counts():
    ref = [("OS", 0, 10), ("VERSION", 20, 25)]
    pred = [("OS", 0, 7), ("VERSION", 20, 25), ("GPU", 30, 35)]
    ex = ev.match_counts(ref, pred, "exact")
    assert ex["VERSION"] == (1, 0, 0) and ex["OS"] == (0, 1, 1) and ex["GPU"] == (0, 1, 0)
    rx = ev.match_counts(ref, pred, "relaxed")  # overlap 7 of longer 10: matches
    assert rx["OS"] == (1, 0, 0)
    short = ev.match_counts([("OS", 0, 10)], [("OS", 0, 4)], "relaxed")  # 4 < 5: no match
    assert short["OS"] == (0, 1, 1)


def test_label_must_match_and_one_to_one():
    assert ev.match_counts([("OS", 0, 5)], [("VERSION", 0, 5)], "exact")["OS"] == (0, 0, 1)
    c = ev.match_counts([("OS", 0, 5)], [("OS", 0, 5), ("OS", 0, 5)], "exact")["OS"]
    assert c == (1, 1, 0)  # a duplicated prediction is a false positive


def test_prf_and_micro():
    assert ev.prf(2, 1, 1) == (2 / 3, 2 / 3, 2 / 3)
    assert ev.prf(0, 0, 0) == (0.0, 0.0, 0.0)
    ref = {"1": [("OS", 0, 5)], "2": [("VERSION", 0, 3), ("GPU", 5, 9)]}
    pred = {"1": [("OS", 0, 5)], "2": [("VERSION", 0, 3)]}
    ids, arr = ev.counts_table(ref, pred, "exact")
    assert ids == ["1", "2"]
    assert abs(ev.micro_f1(arr) - 0.8) < 1e-9  # tp 2, fp 0, fn 1 -> p 1, r 2/3
    assert ev.label_f1(arr, "GPU") == 0.0


def test_bootstrap_interval_contains_point_estimate():
    arr = np.zeros((50, 6, 3), dtype=np.int64)
    arr[:, 0, 0] = 1
    arr[::5, 0, 2] = 1
    lo, hi = ev.bootstrap(lambda idx: ev.micro_f1(arr[idx]), 50, 200)
    assert lo <= ev.micro_f1(arr) <= hi
