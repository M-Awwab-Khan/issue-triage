"""Phase 8.4 rules A2 and A3: tune on the development period, then score the held-out period once.

    python scripts/phase8/anomaly_eval.py --stage dev  --out eval/reports/anomaly_params.json
    python scripts/phase8/anomaly_eval.py --stage held --params eval/reports/anomaly_params.json \
        --out eval/reports/anomaly_held.json

Development 2014 to 2024: for each method the parameter is the one with the best recall on the
development events among those with at most 2 false alarms a month (an alert on a day outside every
event window). Held-out 2025-01-01 on: real events (eval/anomaly_events.yaml, written first) and 40
synthetic bursts (2x, 3x, 5x the trailing-28-day mean, 1 to 3 days, random dates, seed 42). The
held-out stage is run once. Aggregates and dates only.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from triage.monitor import anomaly

HELD = "2025-01-01"
K_GRID = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
C_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15]
FA_LIMIT, SEED = 2.0, 42


def series() -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    d = pd.read_parquet("data/processed/issues.parquet", columns=["created_at"])
    day = d["created_at"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    c = day.value_counts().sort_index()
    idx = pd.date_range(c.index.min(), c.index.max() - pd.Timedelta(days=1), freq="D")
    x = c.reindex(idx, fill_value=0).to_numpy(dtype=float)
    return idx, x, idx.day_of_week.to_numpy()


def events(idx: pd.DatetimeIndex) -> tuple[list[dict[str, object]], np.ndarray]:
    ev = yaml.safe_load(Path("eval/anomaly_events.yaml").read_text(encoding="utf-8"))["events"]
    in_ev = np.zeros(len(idx), dtype=bool)
    for e in ev:
        in_ev |= (idx >= pd.Timestamp(str(e["start"]))) & (idx <= pd.Timestamp(str(e["end"])))
    return ev, in_ev


def caught(alert: np.ndarray, idx: pd.DatetimeIndex, e: dict[str, object]) -> bool:
    m = (idx >= pd.Timestamp(str(e["start"]))) & (idx <= pd.Timestamp(str(e["end"])))
    return bool(alert[m].any())


def score(
    alert: np.ndarray, idx: pd.DatetimeIndex, in_ev: np.ndarray, ev: list[dict[str, object]],
    lo: pd.Timestamp, hi: pd.Timestamp, period: str,
) -> dict[str, object]:  # fmt: skip
    m = (idx >= lo) & (idx <= hi)
    months = ((hi - lo).days + 1) / 30.4375
    fa = alert & ~in_ev & m
    mine = [e for e in ev if e["period"] == period]
    hits = [caught(alert, idx, e) for e in mine]
    return {
        "n_events": len(mine), "caught": int(sum(hits)),
        "recall": float(np.mean(hits)) if hits else None,
        "false_alarms": int(fa.sum()), "false_alarms_per_month": float(fa.sum() / months),
        "false_alarm_dates": [str(t.date()) for t in idx[fa]][:60],
    }  # fmt: skip


def detectors(x: np.ndarray, dow: np.ndarray, p: dict[str, object], forest: dict[float, tuple]):
    c = float(p["m2_contamination"])  # type: ignore[arg-type]
    f, cut = forest[c]
    return {
        "M0": anomaly.m0(x, float(p["m0_k"])),  # type: ignore[arg-type]
        "M1": anomaly.m1(x, float(p["m1_k"])),  # type: ignore[arg-type]
        "M2": anomaly.m2(x, dow, f, cut),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "held"], required=True)
    ap.add_argument("--params", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    idx, x, dow = series()
    ev, in_ev = events(idx)
    held_at = pd.Timestamp(HELD)
    dev = idx < held_at
    lo = idx[anomaly.WARMUP]
    dev_hi = held_at - pd.Timedelta(days=1)
    forests = {c: anomaly.m2_fit(x[dev], dow[dev], c) for c in C_GRID}

    if a.stage == "dev":
        best: dict[str, object] = {}
        table = []
        for name, grid, fn in (
            ("M0", K_GRID, lambda v: anomaly.m0(x, v)),
            ("M1", K_GRID, lambda v: anomaly.m1(x, v)),
            ("M2", C_GRID, lambda v: anomaly.m2(x, dow, *forests[v])),
        ):
            cands = []
            for v in grid:
                s = score(fn(v), idx, in_ev, ev, lo, dev_hi, "development")
                table.append({"method": name, "param": v, **{k: s[k] for k in (
                    "recall", "caught", "false_alarms_per_month")}})  # fmt: skip
                if s["false_alarms_per_month"] <= FA_LIMIT:  # type: ignore[operator]
                    cands.append((s["recall"], -s["false_alarms_per_month"], v))  # type: ignore[operator]
            key = {"M0": "m0_k", "M1": "m1_k", "M2": "m2_contamination"}[name]
            best[key] = max(cands)[2] if cands else None
        out = {"dev_table": table, **best, "dev_months": float(((dev_hi - lo).days + 1) / 30.4375)}
        a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        for r in table:
            print(r)
        print({k: v for k, v in best.items()})
        return 0

    p = json.loads(a.params.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    base = detectors(x, dow, p, forests)
    hi = idx[-1]
    real = {m: score(al, idx, in_ev, ev, held_at, hi, "held_out") for m, al in base.items()}
    rng = np.random.default_rng(SEED)
    held_pos = np.where(idx >= held_at)[0]
    factors = [2] * 14 + [3] * 13 + [5] * 13
    rng.shuffle(factors)
    hits: dict[str, dict[int, list[bool]]] = {m: {2: [], 3: [], 5: []} for m in base}
    for fct in factors:
        n_days = int(rng.integers(1, 4))
        s = int(rng.choice(held_pos[:-3]))
        y = x.copy()
        m28 = pd.Series(x).shift(1).rolling(28).mean().to_numpy()
        for t in range(s, s + n_days):
            y[t] += rng.poisson(max(m28[t], 1.0) * (fct - 1))
        for m, al in detectors(y, dow, p, forests).items():
            new = al & ~base[m]
            hits[m][fct].append(bool(new[s : s + n_days].any()))
    syn = {m: {f"{f}x": {"n": len(h), "recall": float(np.mean(h))} for f, h in d.items()}
           for m, d in hits.items()}  # fmt: skip
    out = {"params": p, "held_out_from": HELD, "held_out_to": str(hi.date()),
           "real_events": real, "synthetic_bursts": syn}  # fmt: skip
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for m in base:
        r = real[m]
        print(m, "real", r["caught"], "/", r["n_events"], "FA/month", round(r["false_alarms_per_month"], 2),  # type: ignore[arg-type]
              "synthetic", {k: round(v["recall"], 2) for k, v in syn[m].items()})  # fmt: skip
    _ = (date, timedelta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
