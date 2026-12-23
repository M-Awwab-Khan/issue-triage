"""Phase 8.3a: rules V2 (no false alarms, with power) and V3 (real history) on the input features.

    python scripts/phase8/drift_offline.py --out eval/reports/drift_offline.json

Reads data/processed/issues.parquet (private, never committed); writes aggregates only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.monitor import drift

N_REP, N_WIN, SEED = 200, 180, 42


def table(d: pd.DataFrame) -> pd.DataFrame:
    return drift.feature_table(d["title"].fillna(""), d["body"].fillna(""))


def rate(flags: list[bool]) -> float:
    return float(np.mean(flags))


def v2(ref: pd.DataFrame, old: pd.DataFrame) -> dict[str, object]:
    rng = np.random.default_rng(SEED)
    null, halved, mixed = [], [], []
    for _ in range(N_REP):
        idx = rng.permutation(len(ref))
        win, rest = ref.iloc[idx[:N_WIN]], ref.iloc[idx[N_WIN:]]
        null.append(bool(drift.compare(rest, win, drift.STRUCTURAL)["dataset_drift"]))
        h = ref.iloc[rng.choice(len(ref), N_WIN, replace=False)].copy()
        h["body_chars"] = h["body_chars"] / 2
        halved.append(bool(drift.compare(ref, h, drift.STRUCTURAL)["dataset_drift"]))
        k = int(0.4 * N_WIN)
        m = pd.concat(
            [ref.iloc[rng.choice(len(ref), N_WIN - k, replace=False)],
             old.iloc[rng.choice(len(old), k, replace=False)]]
        )  # fmt: skip
        mixed.append(bool(drift.compare(ref, m, drift.STRUCTURAL)["dataset_drift"]))
    return {
        "null_false_alarm_rate": rate(null), "null_pass_le_0.05": rate(null) <= 0.05,
        "body_halved_detect_rate": rate(halved), "body_halved_pass_ge_0.90": rate(halved) >= 0.9,
        "old_issues_40pct_detect_rate": rate(mixed),
        "old_issues_40pct_pass_ge_0.90": rate(mixed) >= 0.9,
        "repetitions": N_REP, "window": N_WIN,
    }  # fmt: skip


def monthly(ref: pd.DataFrame, d: pd.DataFrame, feats: pd.DataFrame, months: list[str]) -> list:
    out = []
    ym = d["created_at"].dt.strftime("%Y-%m").to_numpy()
    for m in months:
        cur = feats[ym == m]
        if len(cur) == 0:
            continue
        r = drift.compare(ref, cur, drift.STRUCTURAL)
        out.append({
            "month": m, "n": r["n"], "dataset_drift": r["dataset_drift"],
            "flagged": r["flagged"], "share": r["share"],
            "psi": {f: round(v, 3) for f, v in r["psi"].items()},  # type: ignore[attr-defined]
        })  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed/issues.parquet"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = pd.read_parquet(a.data).sort_values("created_at").reset_index(drop=True)
    f = table(d)
    year = d["created_at"].dt.year.to_numpy()
    ref = f[year == 2024].reset_index(drop=True)
    old = f[(year >= 2016) & (year <= 2018)].reset_index(drop=True)
    train_all = f[(year >= 2016) & (year <= 2024)].reset_index(drop=True)
    months = [f"{y}-{m:02d}" for y in (2025, 2026) for m in range(1, 13)]
    months = [m for m in months if m <= "2026-11"]
    res = {
        "dataset_md5_of_file": hashlib.md5(a.data.read_bytes()).hexdigest(),  # noqa: S324
        "features": list(drift.STRUCTURAL), "n_reference_2024": len(ref),
        "psi_flag": drift.PSI_FLAG, "share_flag": drift.SHARE_FLAG,
        "v2": v2(ref, old),
        "v3_monthly_vs_2024": monthly(ref, d, f, months),
        "v3_monthly_vs_all_training_years": monthly(train_all, d, f, months),
        "godot_4_0_release_2023_03_vs_2022": monthly(
            f[year == 2022].reset_index(drop=True), d, f, ["2023-03"]
        ),
    }  # fmt: skip
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["v2"], indent=1))
    for key in ("v3_monthly_vs_2024", "v3_monthly_vs_all_training_years"):
        print(key)
        for r in res[key]:
            print(r["month"], r["n"], "DRIFT" if r["dataset_drift"] else "-", r["flagged"])
    print(json.dumps(res["godot_4_0_release_2023_03_vs_2022"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
