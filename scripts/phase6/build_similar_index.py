"""Build the similar-issue index the service searches (decisions.md, 2026-12-24, rule S4).

Input: the vectors the Kaggle run embedded for every issue with the seed-42 fine-tuned MiniLM
(`data/interim/dedup/emb_minilm-ft-s42.npz`, rows in the dataset's creation order) and the cleaned
dataset (`data/processed/issues.parquet`, used for the issue numbers and creation times only).
Output: `data/interim/dedup/similar_index.npz` with vectors, issue numbers, creation times and a
small meta record. No title, no body and no author is read into the output.

Before writing, the row alignment is checked on a seeded sample: the CPU serving embedder is run on
200 issues and its vectors must match the saved ones (cosine at least 0.999, rule S1a). A wrong row
order would otherwise pass silently and point suggestions at the wrong issues.

    python scripts/phase6/build_similar_index.py
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from triage.dedup.serve import (
    MODEL_NAME,
    WEIGHTS_FILE,
    FineTunedEmbedder,
    IndexInfo,
    SimilarIndex,
)

DEDUP = Path("data/interim/dedup")
SAMPLE, SEED, MIN_COSINE = 200, 42, 0.999


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 (a file fingerprint)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=Path, default=DEDUP / "emb_minilm-ft-s42.npz")
    ap.add_argument("--dataset", type=Path, default=Path("data/processed/issues.parquet"))
    ap.add_argument("--out", type=Path, default=DEDUP / "similar_index.npz")
    a = ap.parse_args()

    df = pd.read_parquet(a.dataset, columns=["issue_number", "created_at", "title", "body"])
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df = df.sort_values(["created_at", "issue_number"], ignore_index=True)  # the order of 3.1
    z = np.load(a.vectors)
    if not z["done"].all():
        raise SystemExit("the saved vectors are incomplete")
    vectors = z["vectors"].astype(np.float32)
    if len(vectors) != len(df):
        raise SystemExit(f"{len(vectors)} vectors for {len(df)} issues")

    embedder = FineTunedEmbedder(DEDUP / WEIGHTS_FILE)
    rows = np.random.default_rng(SEED).choice(len(df), SAMPLE, replace=False)
    cos = []
    for i in rows:
        r = df.iloc[int(i)]
        cos.append(float(embedder.embed_issue(r["title"], r["body"]) @ vectors[int(i)]))
    worst = min(cos)
    print(f"alignment check on {SAMPLE} issues: min cosine {worst:.5f}, mean {np.mean(cos):.5f}")
    if worst < MIN_COSINE:
        raise SystemExit(f"S1a not met: min cosine {worst:.5f} < {MIN_COSINE}")

    created = (df["created_at"].astype("int64") // 10**9).to_numpy()
    built_from = str(df["created_at"].max().date())
    info = IndexInfo(MODEL_NAME, built_from, len(df))
    SimilarIndex(vectors, df["issue_number"].to_numpy(), created, info).save(a.out)
    print(f"wrote {a.out}: {len(df):,} issues up to {built_from}; md5 {md5(a.out)}")
    print(f"weights md5 {md5(DEDUP / WEIGHTS_FILE)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
