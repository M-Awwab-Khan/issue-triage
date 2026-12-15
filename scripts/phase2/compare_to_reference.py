"""Compare a fine-tuned model's validation logits with the logistic regression references.

Reads the logits saved by the training notebook (issue numbers plus type, area and flags logits), lines
them up with the saved logistic regression predictions of the same fold by issue number, and prints the
scores with week-bootstrap intervals plus the paired difference (model minus logistic regression).
Validation folds only; the test period is never read. Nothing is logged: this is an analysis of
predictions that already exist, not a new run.

Usage: python scripts/phase2/compare_to_reference.py data/interim/smoke_val_logits.npz [fold_start]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.metrics import evaluate, paired_difference
from triage.eval.multilabel import evaluate_multilabel, paired_difference_multilabel
from triage.nn.config import load_nn_config
from triage.nn.encode import FLAGS, TYPES, area_names, load_multitask_frame
from triage.nn.loop import area_prediction

PRED = Path("data/interim/predictions")
N_BOOT, SEED = 1000, 42


def matrix(lists: pd.Series, areas: list[str]) -> np.ndarray:
    index = {a: i for i, a in enumerate(areas)}
    out = np.zeros((len(lists), len(areas)), dtype=bool)
    for r, xs in enumerate(lists):
        for a in xs:
            out[r, index[a]] = True
    return out


def fmt(x: float, lo: float, hi: float) -> str:
    return f"{x:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    path = Path(sys.argv[1])
    fold = sys.argv[2] if len(sys.argv) > 2 else "2024-07-01"
    z = np.load(path)
    row_of = {int(n): i for i, n in enumerate(z["issue_numbers"])}
    areas = area_names(load_multitask_frame(load_nn_config(Path("configs/nn_data.yaml"))))
    if z["area"].shape[1] != len(areas):
        raise SystemExit("the logits do not have one column per area")

    # --- type --------------------------------------------------------------------------------
    ref = pd.read_parquet(
        PRED / f"phase2_reference/tfidf_lr_balanced_c1__2016-01-01__{fold}.parquet"
    )
    rows = np.array([row_of[int(n)] for n in ref["issue_number"]])
    nn_type = [TYPES[i] for i in z["type"][rows].argmax(axis=1)]
    g = ref["week"].to_numpy()
    ev = evaluate(ref["y_true"], nn_type, TYPES, groups=g, n_boot=N_BOOT, seed=SEED)
    lr = evaluate(ref["y_true"], ref["y_pred"], TYPES, groups=g, n_boot=N_BOOT, seed=SEED)
    d = paired_difference(
        ref["y_true"], nn_type, ref["y_pred"], TYPES, groups=g, n_boot=N_BOOT, seed=SEED
    )
    print(f"TYPE  n={len(ref):,}")
    print(
        "  fine-tuned macro-F1",
        fmt(ev.macro_f1, *map(float, (ev.ci["macro_f1"].low, ev.ci["macro_f1"].high))),
    )
    print("  logistic regression", fmt(lr.macro_f1, lr.ci["macro_f1"].low, lr.ci["macro_f1"].high))
    print(
        "  difference         ",
        fmt(d.macro_f1, d.macro_f1_ci.low, d.macro_f1_ci.high),
        "| beats:",
        d.a_beats_b,
    )
    print(
        "  per-class F1 (fine-tuned / LR):",
        {
            c: (round(float(a), 3), round(float(b), 3))
            for c, a, b in zip(TYPES, ev.per_class["f1"], lr.per_class["f1"], strict=True)
        },
    )

    # --- area --------------------------------------------------------------------------------
    ra = pd.read_parquet(PRED / f"area/lr_balanced__2016-01-01__{fold}.parquet")
    rows = np.array([row_of[int(n)] for n in ra["issue_number"]])
    y = matrix(ra["true"], areas)
    pred_nn, top_nn = area_prediction(z["area"][rows])
    pred_lr, top_lr = matrix(ra["pred"], areas), np.array([areas.index(a) for a in ra["top"]])
    g = ra["week"].to_numpy()
    ev = evaluate_multilabel(y, pred_nn, top_nn, areas, groups=g, n_boot=N_BOOT, seed=SEED)
    lr = evaluate_multilabel(y, pred_lr, top_lr, areas, groups=g, n_boot=N_BOOT, seed=SEED)
    d = paired_difference_multilabel(
        y, pred_nn, top_nn, pred_lr, top_lr, groups=g, n_boot=N_BOOT, seed=SEED
    )
    print(f"AREA  n={len(ra):,}")
    for name in ("macro_f1", "micro_f1", "p_at_1"):
        e, b, dd = getattr(ev, name), getattr(lr, name), getattr(d, name)
        print(
            f"  {name:9s} fine-tuned {fmt(e, ev.ci[name].low, ev.ci[name].high)} | LR {fmt(b, lr.ci[name].low, lr.ci[name].high)} | diff {fmt(dd, d.ci[name].low, d.ci[name].high)}"
        )
    print("  beats the LR on macro-F1 (whole interval above 0):", d.a_beats_b)

    # --- flags (report only) -------------------------------------------------------------------
    rf = pd.read_parquet(PRED / f"flags/lr_balanced__2016-01-01__{fold}.parquet")
    rows = np.array([row_of[int(n)] for n in rf["issue_number"]])
    yf = np.stack([rf[f"true_{f}"].to_numpy(bool) for f in FLAGS], axis=1)
    pf_lr = np.stack([rf[f"pred_{f}"].to_numpy(bool) for f in FLAGS], axis=1)
    lf = z["flags"][rows]
    pf_nn = lf >= 0.0  # logit 0 is probability 0.5
    g = rf["week"].to_numpy()
    ev = evaluate_multilabel(
        yf, pf_nn, lf.argmax(axis=1), FLAGS, groups=g, n_boot=N_BOOT, seed=SEED
    )
    lr = evaluate_multilabel(
        yf, pf_lr, pf_lr.argmax(axis=1), FLAGS, groups=g, n_boot=N_BOOT, seed=SEED
    )
    d = paired_difference_multilabel(
        yf,
        pf_nn,
        lf.argmax(axis=1),
        pf_lr,
        pf_lr.argmax(axis=1),
        groups=g,
        n_boot=N_BOOT,
        seed=SEED,
    )
    print(f"FLAGS n={len(rf):,} (report only)")
    print(
        "  macro-F1 fine-tuned",
        fmt(ev.macro_f1, ev.ci["macro_f1"].low, ev.ci["macro_f1"].high),
        "| LR",
        fmt(lr.macro_f1, lr.ci["macro_f1"].low, lr.ci["macro_f1"].high),
        "| diff",
        fmt(d.macro_f1, d.ci["macro_f1"].low, d.ci["macro_f1"].high),
    )
    print(
        "  per-flag F1 (fine-tuned / LR):",
        {
            f: (round(float(a), 3), round(float(b), 3))
            for f, a, b in zip(FLAGS, ev.per_label["f1"], lr.per_label["f1"], strict=True)
        },
    )


if __name__ == "__main__":
    main()
