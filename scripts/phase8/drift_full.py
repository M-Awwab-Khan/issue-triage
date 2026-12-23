"""Phase 8.3b: the ten-feature drift profile (reference 2025-01 to 2025-06), V2 and V3.

    python scripts/phase8/drift_full.py --run data/interim/phase2_final_s42 \
        --profile configs/drift_reference.json --out eval/reports/drift_full.json

Rules and the choice of reference: docs/decisions.md, amendment 8.3b. Reads private data
(data/processed/issues.parquet, the final run's predictions); writes aggregates only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.monitor import drift
from triage.nn.encode import TYPES

N_REP, N_WIN, SEED = 200, 180, 42
REF_END = "2025-06-30"


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return np.asarray(e / e.sum(axis=1, keepdims=True))


def prediction_features(p: pd.DataFrame, areas: list[str]) -> pd.DataFrame:
    lt = p[[f"logit_type::{t}" for t in TYPES]].to_numpy(dtype=float)
    la = p[[f"logit_area::{a}" for a in areas]].to_numpy(dtype=float)
    pa = 1 / (1 + np.exp(-la))
    return pd.DataFrame({
        "issue_number": p["issue_number"].to_numpy(),
        "type_conf": softmax(lt).max(axis=1),
        "area_conf": pa.max(axis=1),
        "pred_type": np.asarray(TYPES)[lt.argmax(axis=1)],
        "top_area": np.asarray(areas)[pa.argmax(axis=1)],
    })  # fmt: skip


def rate(flags: list[bool]) -> float:
    return float(np.mean(flags))


def v2(ref: pd.DataFrame, old: pd.DataFrame, areas: list[str]) -> dict[str, object]:
    rng = np.random.default_rng(SEED)
    profile = drift.build_profile(ref)
    null, halved, mixed, area = [], [], [], []
    for _ in range(N_REP):
        idx = rng.permutation(len(ref))
        win, rest = ref.iloc[idx[:N_WIN]], ref.iloc[idx[N_WIN:]]
        null.append(bool(drift.compare(rest, win)["dataset_drift"]))
        w = ref.iloc[rng.choice(len(ref), N_WIN, replace=False)].reset_index(drop=True)
        h = w.copy()
        h["body_chars"] = h["body_chars"] / 2
        halved.append(bool(drift.compare_profile(profile, h)["dataset_drift"]))
        m = w.copy()
        k = int(0.4 * N_WIN)
        rows = rng.choice(N_WIN, k, replace=False)
        m.loc[rows, list(drift.STRUCTURAL)] = old.iloc[rng.choice(len(old), k, replace=False)][
            list(drift.STRUCTURAL)
        ].to_numpy()
        mixed.append(bool(drift.compare_profile(profile, m)["dataset_drift"]))
        a = w.copy()
        rows = rng.choice(N_WIN, int(0.2 * N_WIN), replace=False)
        a.loc[rows, "top_area"] = areas[int(rng.integers(len(areas)))]
        area.append(bool(drift.compare_profile(profile, a)["dataset_drift"]))
    out = {
        "null_false_alarm_rate": rate(null), "null_pass": rate(null) <= 0.05,
        "body_halved_detect_rate": rate(halved), "body_halved_pass": rate(halved) >= 0.9,
        "old_structure_40pct_detect_rate": rate(mixed), "old_structure_pass": rate(mixed) >= 0.9,
        "top_area_20pct_moved_detect_rate": rate(area), "top_area_pass": rate(area) >= 0.9,
        "repetitions": N_REP, "window": N_WIN, "share_flag": drift.SHARE_FLAG,
    }  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--profile", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    areas: list[str] = json.loads((a.run / "record.json").read_text(encoding="utf-8"))["areas"]
    d = pd.read_parquet("data/processed/issues.parquet")
    d = d.sort_values("created_at").reset_index(drop=True)
    st = drift.feature_table(d["title"].fillna(""), d["body"].fillna(""))
    st["issue_number"] = d["issue_number"].to_numpy()
    st["created_at"] = d["created_at"].to_numpy()
    year = d["created_at"].dt.year.to_numpy()
    old = st[(year >= 2016) & (year <= 2018)].reset_index(drop=True)
    p = pd.read_parquet(a.run / "predictions.parquet")
    t = st.merge(prediction_features(p, areas), on="issue_number")
    t["month"] = pd.to_datetime(t["created_at"], utc=True).dt.strftime("%Y-%m")
    ref = t[t["month"] <= REF_END[:7]].reset_index(drop=True)
    profile = drift.build_profile(ref)
    a.profile.write_text(json.dumps(profile, indent=1) + "\n", encoding="utf-8")
    monthly = []
    for m in sorted(x for x in t["month"].unique() if x > REF_END[:7]):
        cur = t[t["month"] == m]
        r = drift.compare_profile(profile, cur)
        monthly.append({
            "month": m, "n": r["n"], "dataset_drift": r["dataset_drift"], "flagged": r["flagged"],
            "psi": {f: round(v, 3) for f, v in r["psi"].items()},  # type: ignore[attr-defined]
        })  # fmt: skip
    res = {"n_reference": len(ref), "reference": ["2025-01", REF_END[:7]],
           "features": list(drift.FEATURES), "v2": v2(ref, old, areas),
           "v3_monthly": monthly}  # fmt: skip
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(len(ref), json.dumps(res["v2"], indent=1))
    for r in monthly:
        print(r["month"], r["n"], "DRIFT" if r["dataset_drift"] else "-", r["flagged"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
