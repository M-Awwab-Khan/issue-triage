"""Phase 2 reference: the area logistic regression's scores on the last two validation folds.

Phase 2 searches on the last fold and checks the winner on the fold before it (decisions.md, 2026-12-15).
The area predictions of the Phase 1 run (MLflow run 063cedd20934411295d1ce32ec31e125, default C = 10,
threshold 0.5) were saved per fold, so this recomputes the per-fold scores with intervals from them; nothing
is retrained and the test period is not read.

Usage: python scripts/phase2/reference_area.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.multilabel import evaluate_multilabel
from triage.train.area import load_area_frame
from triage.train.config import load_area_config

FOLD_STARTS = ("2024-01-01", "2024-07-01")


def to_matrix(lists: pd.Series, areas: list[str]) -> np.ndarray:
    index = {a: i for i, a in enumerate(areas)}
    out = np.zeros((len(lists), len(areas)), dtype=bool)
    for r, xs in enumerate(lists):
        for a in xs:
            out[r, index[a]] = True
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    cfg = load_area_config(Path("configs/area.yaml"))
    _, areas = load_area_frame(cfg)
    root = Path("data/interim/predictions/area")
    for start in FOLD_STARTS:
        d = pd.read_parquet(root / f"lr_balanced__{cfg.train_start}__{start}.parquet")
        y, p = to_matrix(d["true"], areas), to_matrix(d["pred"], areas)
        top = np.array([areas.index(a) for a in d["top"]])
        ev = evaluate_multilabel(
            y,
            p,
            top,
            areas,
            groups=d["week"].to_numpy(),
            n_boot=cfg.evaluation.n_boot,
            seed=cfg.seed,
        )
        ci = ev.ci
        print(
            f"fold {start}: n={ev.n:,} macro-F1 {ev.macro_f1:.3f} "
            f"[{ci['macro_f1'].low:.3f}, {ci['macro_f1'].high:.3f}]  "
            f"micro-F1 {ev.micro_f1:.3f} [{ci['micro_f1'].low:.3f}, {ci['micro_f1'].high:.3f}]  "
            f"p@1 {ev.p_at_1:.3f} [{ci['p_at_1'].low:.3f}, {ci['p_at_1'].high:.3f}]"
        )


if __name__ == "__main__":
    main()
