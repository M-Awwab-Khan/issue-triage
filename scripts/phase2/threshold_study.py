"""E5b: do tuned decision thresholds help the area head? Validation only, no GPU.

Usage: python scripts/phase2/threshold_study.py <run folder> [<run folder> ...]

For each run record: the area predictions with the fixed 0.5 rule (the reference), with ONE tuned
threshold for all areas, and with one tuned threshold per area (areas with fewer than 10 positives in
the tuning rows keep 0.5). Thresholds are cross-fitted over time blocks of the validation weeks, so
no issue is predicted with a threshold that saw it (`triage.nn.thresholds`). Paired week-bootstrap
differences against the 0.5 rule, same issues. 2 blocks and 4 blocks are both shown.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.multilabel import evaluate_multilabel, paired_difference_multilabel
from triage.nn.decode import sigmoid
from triage.nn.thresholds import crossfit, decode

N_BOOT, SEED = 1000, 42


def study(folder: Path) -> None:
    p = pd.read_parquet(folder / "predictions.parquet")
    p = p[p["area_labeled"]].sort_values("issue_number").reset_index(drop=True)
    areas = [c.split("::", 1)[1] for c in p.columns if c.startswith("area_true::")]
    y = p[[f"area_true::{a}" for a in areas]].to_numpy(dtype=bool)
    prob = sigmoid(p[[f"logit_area::{a}" for a in areas]].to_numpy(dtype=np.float64))
    weeks = p["week"].to_numpy()
    base_pred, base_top = decode(prob, np.full(len(areas), 0.5))
    base = evaluate_multilabel(
        y, base_pred, base_top, areas, groups=weeks, n_boot=N_BOOT, seed=SEED
    )
    print(
        f"\n{folder.name}  n={len(p):,}\n  fixed 0.5      macro {base.macro_f1:.3f} micro {base.micro_f1:.3f} p@1 {base.p_at_1:.3f}"
    )
    for n_blocks in (2, 4):
        for per_area in (False, True):
            pred, top, used = crossfit(prob, y, weeks, per_area=per_area, n_blocks=n_blocks)
            ev = evaluate_multilabel(y, pred, top, areas, groups=weeks, n_boot=N_BOOT, seed=SEED)
            d = paired_difference_multilabel(
                y, pred, top, base_pred, base_top, groups=weeks, n_boot=N_BOOT, seed=SEED
            )
            ci = d.ci["macro_f1"]
            name = ("per-area" if per_area else "one global") + f", {n_blocks} blocks"
            print(
                f"  {name:22s} macro {ev.macro_f1:.3f} micro {ev.micro_f1:.3f} p@1 {ev.p_at_1:.3f}"
                f" | macro diff {d.macro_f1:+.3f} [{ci.low:+.3f}, {ci.high:+.3f}]"
                f" micro {d.micro_f1:+.3f} [{d.ci['micro_f1'].low:+.3f}, {d.ci['micro_f1'].high:+.3f}]"
            )
            if per_area and n_blocks == 2:
                moved = (used != 0.5).mean(axis=0)
                print(
                    f"    share of rows with a non-default threshold, per area (top 5): "
                    f"{', '.join(f'{areas[i]} {moved[i]:.2f}' for i in np.argsort(-moved)[:5])}"
                )


if __name__ == "__main__":
    for f in sys.argv[1:]:
        study(Path(f))
