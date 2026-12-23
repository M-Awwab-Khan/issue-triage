"""Phase 8.4b, rule A4: replay historical days through the live burst watcher and check the message.

    python scripts/phase8/burst_replay.py --out eval/reports/burst_replay.json

A fake GitHub reader serves the real issues of data/processed/issues.parquet (titles and bodies in
memory only) to `watch.BurstWatcher`, the same class the monitor runs. For each listed day the
watcher is asked at 23:00 UTC; the message is then checked for any title or body text.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from triage.monitor import watch
from triage.service.github_read import Issue

DAYS = [
    "2026-01-27",
    "2026-01-28",
    "2026-07-12",
    "2026-07-13",
    "2026-03-09",
]  # 2 bursts + a calm day


class DataReader:
    def __init__(self, d: pd.DataFrame) -> None:
        self.d = d

    def issues_created_between(self, repo: str, start: str, end: str) -> list[Issue]:
        m = (self.d["stamp"] >= start) & (self.d["stamp"] < end)
        rows = self.d[m].sort_values("stamp", ascending=False)
        return [
            Issue(repo, int(r.issue_number), str(r.title), str(r.body), r.stamp, r.stamp, "open")
            for r in rows.itertuples()
        ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = pd.read_parquet("data/processed/issues.parquet")
    d["stamp"] = d["created_at"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    reader = DataReader(d)
    out = []
    for day in DAYS:
        w = watch.BurstWatcher(reader)  # type: ignore[arg-type]
        now = datetime.fromisoformat(day + "T23:00:00+00:00").astimezone(UTC)
        burst, today, thr = w.check("godotengine/godot", now)
        row: dict[str, object] = {"day": day, "count": int(today), "threshold": round(thr, 1),
                                  "fired": burst is not None}  # fmt: skip
        if burst:
            msg = burst.message()
            titles = d[d["stamp"].str.startswith(day)]["title"].astype(str)
            leaked = [t for t in titles if len(t) > 8 and t in msg]
            row |= {
                "message": msg,
                "links": len(burst.links),
                "title_text_in_message": bool(leaked),
            }
        out.append(row)
        print(row)
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
