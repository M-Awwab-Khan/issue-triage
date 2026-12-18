"""Phase 3.2 step 4: CPU time to embed ONE new issue (tokenise + forward pass), per model.

Usage: python scripts/phase3/dedup_encode_latency.py minilm bge-small bge-base [--threads 4]

Same conditions as the Phase 2 latency budget: batch 1, fp32 PyTorch, 4 threads, max 256 tokens,
200 real test-period issues (clean text), 10 warm-up calls not counted. This is the cost of
embedding the query at serving time; the stored issue vectors are computed once.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from triage.dedup.embed import MODELS, pool
from triage.dedup.text import retrieval_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    df = pd.read_parquet("data/processed/issues.parquet", columns=["created_at", "title", "body"])
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df = df[df["created_at"] >= pd.Timestamp("2025-01-01", tz="UTC")]
    sample = df.sample(a.n, random_state=42)
    texts = [
        retrieval_text(t, b, "clean") for t, b in zip(sample["title"], sample["body"], strict=True)
    ]
    result = {}
    for name in a.models:
        m = MODELS[name]
        tok = AutoTokenizer.from_pretrained(m.hf_id)
        net = AutoModel.from_pretrained(m.hf_id).eval()
        times = []
        with torch.no_grad():
            for i, t in enumerate(texts[:10] + texts):
                t0 = time.perf_counter()
                enc = tok(t, truncation=True, max_length=256, return_tensors="pt")
                v = pool(net(**enc).last_hidden_state, enc["attention_mask"], m.pooling)
                torch.nn.functional.normalize(v, dim=1)
                if i >= 10:
                    times.append((time.perf_counter() - t0) * 1000)
        result[name] = {
            "threads": a.threads,
            "p50_ms": float(np.percentile(times, 50)),
            "p95_ms": float(np.percentile(times, 95)),
        }
        print(
            f"{name:10s} {a.threads} threads: p50 {result[name]['p50_ms']:.0f} ms, "
            f"p95 {result[name]['p95_ms']:.0f} ms",
            flush=True,
        )
    Path("data/interim/dedup/encode_latency.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
