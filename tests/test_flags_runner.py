from pathlib import Path

import numpy as np
import pandas as pd

from triage.train.config import load_flags_config
from triage.train.flags import FLAGS, KEYWORDS, fit_predict


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_train, n_val = 900, 150
    created = list(
        pd.to_datetime(rng.integers(1_480_000_000, 1_670_000_000, n_train), unit="s", utc=True)
    )
    created += list(
        pd.to_datetime(rng.integers(1_672_700_000, 1_687_000_000, n_val), unit="s", utc=True)
    )
    n = len(created)
    crash, slow = rng.random(n) < 0.15, rng.random(n) < 0.1
    df = pd.DataFrame(
        {
            "issue_number": np.arange(n),
            "created_at": created,
            "title": [
                "editor crash on open" if c else ("very slow import" if s else "button label")
                for c, s in zip(crash, slow, strict=True)
            ],
            "body": ["steps to reproduce the problem again" for _ in range(n)],
        }
    )
    df["cutoff_at"] = df["created_at"] + pd.Timedelta(days=3)
    df["flag_crash"], df["flag_performance"] = crash, slow
    df["flag_regression"] = False
    df["flag_usability"] = False
    return df.sort_values("created_at").reset_index(drop=True)


def test_keyword_patterns_do_not_match_inside_other_words() -> None:
    text = pd.Series(
        [
            "a change in the flag handling",
            "the editor is laggy",
            "it will hang forever",
            "this is slow",
        ]
    )
    hang = text.str.contains(KEYWORDS["flag_crash"]).tolist()
    perf = text.str.contains(KEYWORDS["flag_performance"]).tolist()
    assert hang == [False, False, True, False]  # "change" contains "hang" but is not a hang
    assert perf == [False, True, False, True]  # "flag" contains "lag" but is not lag


def test_flag_models_shapes_and_behaviour() -> None:
    cfg = load_flags_config(Path("configs/flags.yaml"))
    df = _frame()
    tr = df[df["created_at"] < pd.Timestamp("2023-01-01", tz="UTC")]
    va = df[df["created_at"] >= pd.Timestamp("2023-01-01", tz="UTC")]
    preds = {p.model: p for p in fit_predict(tr, va, cfg, "test-fold")}
    assert set(preds) == {"none", "keywords", "lr_balanced"}
    n = len(va)
    for p in preds.values():
        assert p.y_pred.shape == p.y_true.shape == (n, len(FLAGS))
    assert not preds["none"].y_pred.any()  # the floor predicts nothing
    j = FLAGS.index("flag_crash")
    kw, lr = preds["keywords"], preds["lr_balanced"]
    assert (kw.y_pred[:, j] == kw.y_true[:, j]).mean() > 0.95
    assert (lr.y_pred[:, j] == lr.y_true[:, j]).mean() > 0.9
    # a flag with no positive training example (regression here) is never predicted by the LR
    assert not lr.y_pred[:, FLAGS.index("flag_regression")].any()
