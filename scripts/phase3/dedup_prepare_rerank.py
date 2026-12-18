"""Phase 3.3 step 1: the candidate lists to rerank, and the inputs for the Kaggle notebook.

Usage: python scripts/phase3/dedup_prepare_rerank.py [--first-stage minilm]

Writes (private data, never committed; data/ is gitignored):
- data/interim/dedup/candidates_<model>.npz: for every validation and test query, the row of the
  query and its top-50 earlier issues from exact search with the first-stage model.
- data/interim/dedup/kaggle/dedup_inputs.parquet: the cleaned text of every issue in creation order
  (column `text`), the only data the Kaggle notebook needs. It contains issue text, so it must be
  uploaded as a PRIVATE Kaggle dataset only.
- data/interim/dedup/kaggle/candidates.npz: the same candidate lists for the notebook.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from triage.dedup.candidates import exact_top
from triage.dedup.pairs import build_queries, split_queries
from triage.dedup.text import retrieval_text

OUT = Path("data/interim/dedup")
K = 50


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-stage", default="minilm")
    a = ap.parse_args()
    issues = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    issues["created_at"] = pd.to_datetime(issues["created_at"], utc=True)
    issues = issues.sort_values(["created_at", "issue_number"], ignore_index=True)
    row_of = {int(n): i for i, n in enumerate(issues["issue_number"])}
    created = dict(zip(issues["issue_number"], issues["created_at"], strict=True))
    queries = build_queries(pd.read_parquet(OUT / "pairs.parquet"), created)
    split = split_queries(
        queries, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")
    )
    idx = np.concatenate([split["validation"], split["test"]])
    is_test = np.concatenate([np.zeros(len(split["validation"])), np.ones(len(split["test"]))])
    q_rows = np.array([row_of[int(n)] for n in queries.number[idx]])
    vec = np.load(OUT / f"emb_{a.first_stage}.npz")["vectors"].astype(np.float32)
    cand = exact_top(vec, q_rows, K)
    if not ((cand >= 0).all() and (cand < q_rows[:, None]).all()):
        raise SystemExit("a candidate is not earlier than its query")
    np.savez(OUT / f"candidates_{a.first_stage}.npz", q_rows=q_rows, is_test=is_test, cand=cand)

    (OUT / "kaggle").mkdir(exist_ok=True)
    texts = [
        retrieval_text(t, b, "clean") for t, b in zip(issues["title"], issues["body"], strict=True)
    ]
    pd.DataFrame({"text": texts}).to_parquet(OUT / "kaggle" / "dedup_inputs.parquet")
    np.savez(OUT / "kaggle" / "candidates.npz", q_rows=q_rows, cand=cand)
    print(f"{len(q_rows)} queries ({int(is_test.sum())} test) x {K} candidates; {len(texts)} texts")
    size = (OUT / "kaggle" / "dedup_inputs.parquet").stat().st_size / 1e6
    print(f"kaggle/dedup_inputs.parquet {size:.0f} MB")


if __name__ == "__main__":
    main()
