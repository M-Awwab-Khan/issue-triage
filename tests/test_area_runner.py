from pathlib import Path

import numpy as np
import pandas as pd

from triage.train.area import fit_fold
from triage.train.config import load_area_config

AREAS = ["topic:editor", "topic:physics", "topic:audio"]


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_train, n_val = 900, 120
    created = list(
        pd.to_datetime(rng.integers(1_480_000_000, 1_670_000_000, n_train), unit="s", utc=True)
    )
    created += list(
        pd.to_datetime(rng.integers(1_672_700_000, 1_687_000_000, n_val), unit="s", utc=True)
    )
    area = rng.choice(len(AREAS), size=len(created), p=[0.6, 0.25, 0.15])
    words = ["editor panel menu", "physics collision body", "audio sound stream"]
    df = pd.DataFrame(
        {
            "issue_number": np.arange(len(created)),
            "created_at": created,
            "title": [words[a].split()[0] + " problem" for a in area],
            "body": [words[a] + " crashes" for a in area],
            "areas": [[AREAS[a]] for a in area],
        }
    )
    df["cutoff_at"] = df["created_at"] + pd.Timedelta(days=3)
    return df.sort_values("created_at").reset_index(drop=True)


def test_fit_fold_shapes_and_baseline_behaviour() -> None:
    cfg = load_area_config(Path("configs/area.yaml"))
    preds = {p.model: p for p in fit_fold(_frame(), AREAS, cfg, 0)}
    assert set(preds) == {"majority", "keywords", "lr_balanced"}
    n = len(preds["majority"].y_true)
    assert 0 < n < 200
    for p in preds.values():
        assert p.y_pred.shape == p.y_true.shape == (n, len(AREAS))
        assert p.y_pred[np.arange(n), p.top].all()  # the top area is always in the predicted set
    # majority: always the most frequent training area (editor)
    assert (preds["majority"].top == 0).all()
    # keywords: a title that names physics suggests physics
    kw = preds["keywords"]
    assert (kw.top[kw.y_true[:, 1]] == 1).mean() > 0.9
    # the easy synthetic task is learned by the logistic regression
    lr = preds["lr_balanced"]
    assert lr.y_true[np.arange(n), lr.top].mean() > 0.9
