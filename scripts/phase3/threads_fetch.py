"""Phase 3.9: fetch the comment threads of issues with 10 or more comments (read-only, resumable).

Usage: python scripts/phase3/threads_fetch.py [--limit N] [--out PATH]

Reads data/raw/issues.parquet for each issue's reported comment count, fetches the threads of the
godotengine/godot issues with at least 10 comments through authenticated GraphQL (queries only),
and appends them to data/raw/comments.jsonl (private raw layer, gitignored). Rerunning continues
where it stopped. At the end it checks every stored thread against GitHub's reported total and
writes data/raw/comments.parquet. `--limit N` fetches only the first N threads, to a separate
probe file. Prints counts and timings only, never comment text or logins.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from triage.ingest.github import GitHubClient
from triage.threads import fetch

RAW = Path("data/raw")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or (RAW / ("comments_probe.jsonl" if a.limit else "comments.jsonl"))
    raw = pd.read_parquet(RAW / "issues.parquet", columns=["number", "payload"])
    numbers = fetch.threads_to_fetch(zip(raw["number"].astype(int), raw["payload"], strict=True))
    if a.limit:
        numbers = numbers[-a.limit :]  # the most recent threads: the same rows each probe
    client = GitHubClient()
    t0 = time.time()
    try:
        totals = fetch.fetch_all(client, "godotengine/godot", numbers, out)
    finally:
        client.close()
    print(f"fetched in {time.time() - t0:.0f}s")
    totals_all = {
        int(n): json.loads(p)["comments"]["totalCount"]
        for n, p in zip(raw["number"], raw["payload"], strict=True)
    }
    problems = fetch.validate(out, totals)
    drift = sum(1 for n, t in totals.items() if totals_all.get(n) != t)
    print(f"{len(problems)} problems" + ("" if not problems else ": " + "; ".join(problems[:5])))
    print(f"{drift} of {len(totals)} threads have a different comment count than at the raw sync")
    rows = [json.loads(x) for x in open(out, encoding="utf-8")]
    df = pd.DataFrame(rows)
    print(
        f"{df.issue_number.nunique()} threads, {len(df)} comments, bodies empty: {(df.body == '').sum()}, minimised: {int(df.is_minimized.sum())}"
    )
    if not a.limit:
        df.to_parquet(RAW / "comments.parquet")
        print("wrote data/raw/comments.parquet")


if __name__ == "__main__":
    main()
