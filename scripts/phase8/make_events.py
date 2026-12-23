"""Phase 8.4 rule A1: write the list of real events BEFORE any detector exists.

    python scripts/phase8/make_events.py --out eval/anomaly_events.yaml

Events: (1) stable releases from data/interim/releases.parquet, each covering the release day and the
next 2 days (UTC); (2) duplicate bursts: groups of at least 8 issues, each linked to another in the
group by cosine similarity >= 0.85 (bge-base vectors from Phase 3) with both created within 48 h; a
group covers the days of its first to last issue. Development period 2014-2024, held out 2025-01-01
onward. Output holds dates, tags and issue numbers only (no text).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SIM, HOURS, MIN_SIZE = 0.85, 48, 8


def bursts(created: np.ndarray, vec: np.ndarray, numbers: np.ndarray) -> list[list[int]]:
    n = len(created)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hi = np.searchsorted(created, created + np.timedelta64(HOURS, "h"), side="right")
    for i in range(n):
        j = np.arange(i + 1, hi[i])
        if len(j) == 0:
            continue
        for k in j[(vec[j] @ vec[i]) >= SIM]:
            parent[find(int(k))] = find(i)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [g for g in groups.values() if len(g) >= MIN_SIZE]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = pd.read_parquet("data/processed/issues.parquet", columns=["issue_number", "created_at"])
    d = d.sort_values(["created_at", "issue_number"], ignore_index=True)
    vec = np.load("data/interim/dedup/emb_bge-base.npz")["vectors"].astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    created = d["created_at"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
    nums = d["issue_number"].to_numpy()
    ev: list[dict[str, object]] = []
    rel = pd.read_parquet("data/interim/releases.parquet").sort_values("published_at")
    for _, r in rel.iterrows():
        day = r["published_at"].tz_convert("UTC").date()
        ev.append({"kind": "release", "tag": r["tag"], "start": str(day),
                   "end": str(day + pd.Timedelta(days=2))})  # fmt: skip
    for g in bursts(created, vec, nums):
        s, e = pd.Timestamp(created[g[0]]).date(), pd.Timestamp(created[g[-1]]).date()
        ev.append({"kind": "duplicate_burst", "start": str(s), "end": str(e), "size": len(g),
                   "issues": [int(nums[i]) for i in g][:12]})  # fmt: skip
    ev.sort(key=lambda x: str(x["start"]))
    for e in ev:
        e["period"] = "held_out" if str(e["start"]) >= "2025-01-01" else "development"
    doc = {
        "rules": "docs/decisions.md Phase 8 design A1, written before any detector",
        "sim_threshold": SIM,
        "window_hours": HOURS,
        "min_size": MIN_SIZE,
        "events": ev,
    }
    a.out.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    kinds = pd.DataFrame(ev).groupby(["kind", "period"]).size()
    print(kinds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
