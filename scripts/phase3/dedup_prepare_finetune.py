"""Phase 3.4 step 1: training pairs, hard negatives and inputs for the Kaggle notebook.

Usage: python scripts/phase3/dedup_prepare_finetune.py

Leakage rules (everything here uses only data from before 2024-01-01, the start of validation):
- training queries are those created before 2024-01-01; their positives are all EARLIER members of
  the duplicate group built from TRAINING pairs only (a validation or test pair never decides which
  issue is masked or which is a positive);
- hard negatives for a query are drawn from the zero-shot MiniLM top-50 among issues earlier than
  the query, excluding the query's own group and the 3 best-ranked of the rest (they are the most
  likely to be unmarked duplicates), preferring issues that share an area with the query;
- the notebook re-checks that no row it touches is at or after `train_end_row`.

Writes data/interim/dedup/kaggle34/ (private, gitignored): dedup_inputs.parquet (cleaned text of
every issue, creation order; issue text, so upload as a PRIVATE Kaggle dataset only) and
train_pairs.npz.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from triage.dedup.candidates import exact_top
from triage.dedup.pairs import build_queries, components

OUT = Path("data/interim/dedup")
TRAIN_END = pd.Timestamp("2024-01-01", tz="UTC")
SKIP, POOL_MAX, SAME_AREA_MIN = 3, 20, 5


def main() -> None:
    issues = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "areas"]
    )
    issues["created_at"] = pd.to_datetime(issues["created_at"], utc=True)
    issues = issues.sort_values(["created_at", "issue_number"], ignore_index=True)
    row_of = {int(n): i for i, n in enumerate(issues["issue_number"])}
    created = dict(zip(issues["issue_number"], issues["created_at"], strict=True))
    train_end_row = int((issues["created_at"] < TRAIN_END).sum())
    areas = [set(a) for a in issues["areas"]]

    pairs = pd.read_parquet(OUT / "pairs.parquet")
    pairs = pairs[pairs["query_created"] < TRAIN_END].reset_index(drop=True)  # training pairs only
    comp_of = components(pairs)
    queries = build_queries(pairs, created)
    comp = np.full(len(issues), -1, dtype=np.int64)
    for number, c in comp_of.items():
        comp[row_of[number]] = c
    members = {int(c): [] for c in set(comp_of.values())}
    for number, c in comp_of.items():
        members[int(c)].append(row_of[number])

    vec = np.load(OUT / "emb_minilm.npz")["vectors"].astype(np.float32)
    q_rows = np.array([row_of[int(n)] for n in queries.number])
    top = exact_top(vec, q_rows, 50)

    q_list, pos_list, pool_list, n_same = [], [], [], []
    for qi, (p, rel) in enumerate(zip(q_rows, queries.relevant, strict=True)):
        group = set(members[int(comp[p])])
        rest = [int(r) for r in top[qi] if int(r) not in group][SKIP:]
        same = [r for r in rest if areas[r] & areas[p]]
        other = [r for r in rest if r not in set(same)]
        pool = same if len(same) >= SAME_AREA_MIN else same + other
        pool = pool[:POOL_MAX]
        n_same.append(len(same))
        for r in rel:
            q_list.append(p)
            pos_list.append(row_of[int(r)])
            pool_list.append(pool + [-1] * (POOL_MAX - len(pool)))
    q_arr, pos_arr = np.array(q_list), np.array(pos_list)
    pool_arr = np.array(pool_list, dtype=np.int64)
    if max(q_arr.max(), pos_arr.max(), pool_arr.max()) >= train_end_row:
        raise SystemExit("a training row is not before 2024-01-01")
    if (pool_arr >= 0).sum(axis=1).min() < 1:
        raise SystemExit("a pair has no hard negative")
    if (pool_arr >= q_arr[:, None]).any():
        raise SystemExit("a hard negative is not earlier than its query")

    folder = OUT / "kaggle34"
    folder.mkdir(exist_ok=True)
    shutil.copyfile(OUT / "kaggle" / "dedup_inputs.parquet", folder / "dedup_inputs.parquet")
    np.savez(
        folder / "train_pairs.npz",
        q=q_arr,
        pos=pos_arr,
        pool=pool_arr,
        comp=comp,
        train_end_row=train_end_row,
    )
    print(f"training queries {len(q_rows)}, pairs {len(q_arr)}, train_end_row {train_end_row}")
    print(f"groups {len(members)}; pool size median {int(np.median((pool_arr >= 0).sum(axis=1)))}")
    print(
        f"queries with >= {SAME_AREA_MIN} same-area negatives: {np.mean(np.array(n_same) >= SAME_AREA_MIN):.2f}"
    )


if __name__ == "__main__":
    main()
