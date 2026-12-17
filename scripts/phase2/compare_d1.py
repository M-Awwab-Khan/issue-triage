"""System One (d1-omni-600M) against ModernBERT and the Phase 1 LR on the same test issues.

Usage: python scripts/phase2/compare_d1.py <d1 zeroshot folder> <d1 lora folder> <modernbert s42 folder>
Paired differences (A - B, week bootstrap, 1,000 resamples, seed 42) for the area task (macro-F1,
micro-F1, precision@1) and the type task (macro-F1, over issues with a type label). d1 predicts one
area per issue (top-1), so its "decision" is the top area only. Nothing here selects a model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_final import N_BOOT, SEED, lr_baseline  # noqa: E402

from triage.eval.metrics import paired_difference  # noqa: E402
from triage.eval.multilabel import evaluate_multilabel, paired_difference_multilabel  # noqa: E402
from triage.nn.decode import area_prediction  # noqa: E402


def top1(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    top = logits.argmax(1)
    pred = np.zeros(logits.shape, dtype=bool)
    pred[np.arange(len(top)), top] = True
    return pred, top


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("zeroshot", type=Path)
    ap.add_argument("lora", type=Path)
    ap.add_argument("modernbert", type=Path)
    a = ap.parse_args()
    runs = {
        k: pd.read_parquet(f / "predictions.parquet")
        for k, f in (
            ("d1 zero-shot", a.zeroshot),
            ("d1 LoRA", a.lora),
            ("ModernBERT s42", a.modernbert),
        )
    }
    base = next(iter(runs.values()))
    for r in runs.values():
        if not (r["issue_number"].to_numpy() == base["issue_number"].to_numpy()).all():
            raise SystemExit("the runs do not cover the same issues")
    ar = {k: r[r["area_labeled"]].reset_index(drop=True) for k, r in runs.items()}
    b = ar["ModernBERT s42"]
    true_cols = [c for c in b.columns if c.startswith("area_true::")]
    areas = [c.split("::", 1)[1] for c in true_cols]
    y = b[true_cols].to_numpy(dtype=bool)
    g = b["week"].to_numpy()
    cols = [f"logit_area::{x}" for x in areas]
    dec = {
        "d1 zero-shot": top1(ar["d1 zero-shot"][cols].to_numpy(np.float32)),
        "d1 LoRA": top1(ar["d1 LoRA"][cols].to_numpy(np.float32)),
        "ModernBERT s42": area_prediction(b[cols].to_numpy(np.float32)),
        "ModernBERT s42 (top-1 only)": top1(b[cols].to_numpy(np.float32)),
    }
    dec["LR baseline"] = lr_baseline(areas, b["issue_number"].to_numpy(), y)
    print(f"AREA, n = {len(y):,} labelled test issues, {len(areas)} areas")
    for k, (p, t) in dec.items():
        e = evaluate_multilabel(y, p, t, areas, groups=g, n_boot=N_BOOT, seed=SEED)
        c = e.ci["macro_f1"]
        print(
            f"  {k:28s} macro-F1 {e.macro_f1:.3f} [{c.low:.3f}, {c.high:.3f}] "
            f"micro {e.micro_f1:.3f} p@1 {e.p_at_1:.3f}"
        )
    for x, z in (
        ("d1 LoRA", "LR baseline"),
        ("d1 LoRA", "ModernBERT s42 (top-1 only)"),
        ("d1 LoRA", "ModernBERT s42"),
        ("d1 LoRA", "d1 zero-shot"),
        ("d1 zero-shot", "LR baseline"),
    ):
        d = paired_difference_multilabel(y, *dec[x], *dec[z], groups=g, n_boot=N_BOOT, seed=SEED)
        print(
            f"  {x} - {z}: "
            + ", ".join(
                f"{m} {getattr(d, m):+.3f} [{d.ci[m].low:+.3f}, {d.ci[m].high:+.3f}]"
                for m in ("macro_f1", "micro_f1", "p_at_1")
            )
        )
    types = ["bug", "discussion", "documentation", "enhancement"]
    has_type = base["type_true"].isin(types).to_numpy()
    t = base[has_type].reset_index(drop=True)
    pred = {
        k: np.array(types)[
            runs[k].loc[has_type, [f"logit_type::{x}" for x in types]].to_numpy().argmax(1)
        ]
        for k in ("d1 zero-shot", "d1 LoRA", "ModernBERT s42")
    }
    print(f"TYPE, n = {len(t):,} test issues with a type label")
    for x, z in (("d1 LoRA", "ModernBERT s42"), ("d1 LoRA", "d1 zero-shot")):
        d = paired_difference(
            t["type_true"].to_numpy(),
            pred[x],
            pred[z],
            types,
            groups=t["week"].to_numpy(),
            n_boot=N_BOOT,
            seed=SEED,
        )
        c, ca = d.macro_f1_ci, d.accuracy_ci
        print(
            f"  {x} - {z}: macro-F1 {d.macro_f1:+.3f} [{c.low:+.3f}, {c.high:+.3f}], "
            f"accuracy {d.accuracy:+.3f} [{ca.low:+.3f}, {ca.high:+.3f}]"
        )


if __name__ == "__main__":
    main()
