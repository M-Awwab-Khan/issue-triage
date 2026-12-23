"""Phase 8.6 (R1 step 3 and R2): champion against challenger on the cycle evaluation window.

Both folders hold `predictions.parquet` (truth and raw logits, no text) for the same issues. The
decision rule R2 is fixed in decisions.md before any number exists:

    promote to shadow  iff  area macro-F1 gain >= 0.01
                        and the paired 95% interval's lower bound > 0
                        and type macro-F1 gain >= -0.01          (not worse by more than 0.01)

Paired week bootstrap, 1,000 resamples, seed 42. Also reported (not part of the rule): area
precision@1 and micro-F1, and each model's own scores with intervals.

    python scripts/phase8/cycle_compare.py --champion data/interim/cycle1/champion \
        --challenger <run folder> --out eval/reports/cycle1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.metrics import evaluate, paired_difference
from triage.eval.multilabel import evaluate_multilabel, paired_difference_multilabel
from triage.nn.decode import area_prediction
from triage.nn.encode import TYPES

N_BOOT, SEED = 1000, 42
AREA_GAIN, TYPE_FLOOR = 0.01, -0.01


def load(folder: Path) -> pd.DataFrame:
    return (
        pd.read_parquet(folder / "predictions.parquet")
        .sort_values("issue_number")
        .reset_index(drop=True)
    )


def stack(p: pd.DataFrame, prefix: str, names: list[str]) -> np.ndarray:
    return p[[f"{prefix}::{n}" for n in names]].to_numpy(dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", type=Path, required=True)
    ap.add_argument("--challenger", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    champ, chall = load(a.champion), load(a.challenger)
    if not (champ["issue_number"].to_numpy() == chall["issue_number"].to_numpy()).all():
        raise SystemExit("the two runs do not cover the same issues")
    area_cols = [c for c in champ.columns if c.startswith("area_true::")]
    areas = [c.split("::", 1)[1] for c in area_cols]
    if [c.split("::", 1)[1] for c in chall.columns if c.startswith("area_true::")] != areas:
        raise SystemExit("the two runs use different area lists")
    for col in [*area_cols, "area_labeled", "type_true"]:  # same truth in both files
        if not champ[col].fillna("").equals(chall[col].fillna("")):
            raise SystemExit(f"the two runs disagree on {col}")

    ar = champ[champ["area_labeled"]].index.to_numpy()
    y = champ.loc[ar, area_cols].to_numpy(dtype=bool)
    g = champ.loc[ar, "week"].to_numpy()
    pc, tc = area_prediction(stack(champ.loc[ar], "logit_area", areas))
    pn, tn = area_prediction(stack(chall.loc[ar], "logit_area", areas))
    ty = champ[champ["type_true"].notna()].index.to_numpy()
    truth_t = champ.loc[ty, "type_true"].to_numpy()
    gt = champ.loc[ty, "week"].to_numpy()
    kc = np.asarray(TYPES)[stack(champ.loc[ty], "logit_type", TYPES).argmax(axis=1)]
    kn = np.asarray(TYPES)[stack(chall.loc[ty], "logit_type", TYPES).argmax(axis=1)]

    def own(p: np.ndarray, t: np.ndarray) -> dict[str, float]:
        e = evaluate_multilabel(y, p, t, areas, groups=g, n_boot=N_BOOT, seed=SEED)
        ci = e.ci["macro_f1"]
        return {"macro_f1": e.macro_f1, "low": ci.low, "high": ci.high, "p_at_1": e.p_at_1,
                "micro_f1": e.micro_f1}  # fmt: skip

    def own_t(k: np.ndarray) -> dict[str, float]:
        e = evaluate(truth_t, k, TYPES, groups=gt, n_boot=N_BOOT, seed=SEED)
        return {"macro_f1": e.macro_f1, "low": e.ci["macro_f1"].low, "high": e.ci["macro_f1"].high}

    da = paired_difference_multilabel(y, pn, tn, pc, tc, groups=g, n_boot=N_BOOT, seed=SEED)
    dt = paired_difference(truth_t, kn, kc, TYPES, groups=gt, n_boot=N_BOOT, seed=SEED)
    area_ok = da.macro_f1 >= AREA_GAIN and da.ci["macro_f1"].low > 0
    type_ok = dt.macro_f1 >= TYPE_FLOOR
    report = {
        "n_area": len(ar), "n_type": len(ty), "bootstrap": {"n": N_BOOT, "seed": SEED},
        "champion": {"area": own(pc, tc), "type": own_t(kc)},
        "challenger": {"area": own(pn, tn), "type": own_t(kn)},
        "difference_challenger_minus_champion": {
            "area_macro_f1": {"value": da.macro_f1, "low": da.ci["macro_f1"].low, "high": da.ci["macro_f1"].high},
            "area_p_at_1": {"value": da.p_at_1, "low": da.ci["p_at_1"].low, "high": da.ci["p_at_1"].high},
            "area_micro_f1": {"value": da.micro_f1, "low": da.ci["micro_f1"].low, "high": da.ci["micro_f1"].high},
            "type_macro_f1": {"value": dt.macro_f1, "low": dt.macro_f1_ci.low, "high": dt.macro_f1_ci.high},
        },
        "rule_R2": {"area_gain_at_least": AREA_GAIN, "area_met": bool(area_ok),
                    "type_floor": TYPE_FLOOR, "type_met": bool(type_ok),
                    "promote_to_shadow": bool(area_ok and type_ok)},
    }  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
