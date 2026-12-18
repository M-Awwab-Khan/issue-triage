"""Phase 3.2 step 1: embed every issue with a zero-shot bi-encoder and cache the vectors.

Usage: python scripts/phase3/dedup_embed.py minilm [--limit N] [--max-len 256]

Text is the "clean" mode (title + body without template boilerplate), fixed in advance because it
was the best mode for both sparse baselines on validation. Vectors go to
data/interim/dedup/emb_<model>.npz (private data, never committed). Resumable.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from triage.dedup.embed import MODELS, embed
from triage.dedup.text import retrieval_text

OUT = Path("data/interim/dedup")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="only the first N issues (speed check)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    df = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df = df.sort_values(["created_at", "issue_number"], ignore_index=True)  # same order as 3.1
    texts = [retrieval_text(t, b, "clean") for t, b in zip(df["title"], df["body"], strict=True)]
    if a.limit:
        texts = texts[: a.limit]
    cache = OUT / f"emb_{a.model}{'_lim' if a.limit else ''}.npz"
    t0 = time.time()
    vec = embed(texts, MODELS[a.model], max_len=a.max_len, cache=cache)
    dt = time.time() - t0
    print(
        f"{a.model}: {vec.shape} in {dt / 60:.1f} min ({len(texts) / dt:.0f} issues/s) -> {cache}"
    )


if __name__ == "__main__":
    main()
