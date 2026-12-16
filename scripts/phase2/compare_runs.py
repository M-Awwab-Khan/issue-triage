"""Paired comparison of the area head of two recorded runs on the same validation issues.

Usage: python scripts/phase2/compare_runs.py <run folder A> <run folder B>
Prints macro-F1, micro-F1 and precision@1 of A and B and the paired difference A - B with a
week-bootstrap interval, then the per-area F1 of both for the areas with the fewest positives.
Reads the predictions.parquet of each run record (truth and raw logits); validation only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.multilabel import evaluate_multilabel, paired_difference_multilabel
from triage.nn.decode import area_prediction

N_BOOT, SEED = 1000, 42


def load(folder: Path) -> pd.DataFrame:
    p = pd.read_parquet(folder / "predictions.parquet")
    return p[p["area_labeled"]].sort_values("issue_number").reset_index(drop=True)


def main(a_dir: Path, b_dir: Path) -> None:
    a, b = load(a_dir), load(b_dir)
    if not (a["issue_number"].to_numpy() == b["issue_number"].to_numpy()).all():
        raise SystemExit("the two runs do not cover the same issues")
    true_cols = [c for c in a.columns if c.startswith("area_true::")]
    areas = [c.split("::", 1)[1] for c in true_cols]
    y = a[true_cols].to_numpy(dtype=bool)
    logit_cols = [f"logit_area::{x}" for x in areas]
    pa, ta = area_prediction(a[logit_cols].to_numpy(dtype=np.float32))
    pb, tb = area_prediction(b[logit_cols].to_numpy(dtype=np.float32))
    g = a["week"].to_numpy()
    d = paired_difference_multilabel(y, pa, ta, pb, tb, groups=g, n_boot=N_BOOT, seed=SEED)
    ea = evaluate_multilabel(y, pa, ta, areas, groups=g, n_boot=N_BOOT, seed=SEED)
    eb = evaluate_multilabel(y, pb, tb, areas, groups=g, n_boot=N_BOOT, seed=SEED)
    print(f"A = {a_dir.name}\nB = {b_dir.name}\nn = {len(a):,}")
    for name in ("macro_f1", "micro_f1", "p_at_1"):
        ci = d.ci[name]
        print(
            f"  {name:9s} A {getattr(ea, name):.3f} [{ea.ci[name].low:.3f}, {ea.ci[name].high:.3f}]"
            f" | B {getattr(eb, name):.3f} [{eb.ci[name].low:.3f}, {eb.ci[name].high:.3f}]"
            f" | A-B {getattr(d, name):+.3f} [{ci.low:+.3f}, {ci.high:+.3f}]"
        )
    print("  A beats B on macro-F1 (whole interval above 0):", d.a_beats_b)

    def f1(pred: np.ndarray) -> np.ndarray:
        tp = (pred & y).sum(axis=0)
        return np.asarray(2 * tp / np.maximum(pred.sum(axis=0) + y.sum(axis=0), 1))

    fa, fb, npos = f1(pa), f1(pb), y.sum(axis=0)
    print("per area, fewest positives first (positives, F1 A, F1 B):")
    for i in np.argsort(npos)[:10]:
        print(f"  {areas[i]:28s} {npos[i]:4d}  {fa[i]:.3f}  {fb[i]:.3f}")
    rare = npos <= np.median(npos)
    print(f"mean F1 over the rarer half of areas: A {fa[rare].mean():.3f}, B {fb[rare].mean():.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
