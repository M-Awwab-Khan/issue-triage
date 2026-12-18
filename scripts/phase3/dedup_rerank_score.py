"""Phase 3.3 step 2: score (query, candidate) pairs with a cross-encoder, on this CPU.

Usage:
  python scripts/phase3/dedup_rerank_score.py ms-marco-minilm            # score all pairs, save
  python scripts/phase3/dedup_rerank_score.py ms-marco-minilm --latency  # time one query's 50 pairs
  python scripts/phase3/dedup_rerank_score.py bge-reranker-base --verify ce_bge-reranker-base.npz

A cross-encoder reads the query and ONE candidate together in a single pass and outputs one score,
so it can compare them word by word (a bi-encoder embeds each issue alone). That is more accurate
but costs one forward pass per candidate: 50 candidates = 50 passes per query.

The tokeniser call (pair, longest-first truncation, 384 tokens in total) is identical to the Kaggle
notebook, so scores from either place are interchangeable. `--verify` rescoring a few queries here
and comparing with the Kaggle file checks that.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from triage.dedup.text import retrieval_text

OUT = Path("data/interim/dedup")
MODELS = {
    "ms-marco-minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge-reranker-base": "BAAI/bge-reranker-base",
}
MAX_LEN = 384


def load_texts() -> list[str]:
    df = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df = df.sort_values(["created_at", "issue_number"], ignore_index=True)
    return [retrieval_text(t, b, "clean") for t, b in zip(df["title"], df["body"], strict=True)]


def score_query(tok, net, texts: list[str], p: int, row: np.ndarray) -> np.ndarray:
    enc = tok(
        [texts[p]] * len(row),
        [texts[c] for c in row],
        truncation="longest_first",
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    return net(**enc).logits.view(-1).float().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--k", type=int, default=50, help="candidates per query for --latency")
    ap.add_argument("--verify", default="", help="file of scores to compare on a few queries")
    a = ap.parse_args()
    torch.set_num_threads(4 if a.latency else a.threads)
    c = np.load(OUT / "candidates_minilm.npz")
    q_rows, cand, is_test = c["q_rows"], c["cand"], c["is_test"]
    texts = load_texts()
    hf_id = MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(hf_id)
    net = AutoModelForSequenceClassification.from_pretrained(hf_id).eval()
    print("model revision:", getattr(net.config, "_commit_hash", None), flush=True)

    with torch.no_grad():
        if a.latency:
            rng = np.random.default_rng(42)
            pick = rng.choice(np.flatnonzero(is_test == 1), 30, replace=False)
            times = []
            for n, i in enumerate(pick):
                t0 = time.perf_counter()
                score_query(tok, net, texts, int(q_rows[i]), cand[i][: a.k])
                if n >= 3:  # three warm-up queries are not counted
                    times.append((time.perf_counter() - t0) * 1000)
            print(
                f"{a.model}: {a.k} pairs per query, 4 threads: "
                f"p50 {np.percentile(times, 50):.0f} ms, p95 {np.percentile(times, 95):.0f} ms "
                f"({len(times)} queries)"
            )
            return
        if a.verify:
            other = np.load(OUT / a.verify)["scores"]
            diffs, same_order = [], 0
            for i in range(3):
                mine = score_query(tok, net, texts, int(q_rows[i]), cand[i])
                diffs.append(float(np.abs(mine - other[i]).max()))
                same_order += int((np.argsort(-mine) == np.argsort(-other[i])).all())
            print(f"verify on 3 queries: max abs diff {max(diffs):.4f}, same order {same_order}/3")
            return
        scores = np.zeros(cand.shape, dtype=np.float32)
        t0 = time.time()
        for i, (p, row) in enumerate(zip(q_rows, cand, strict=True)):
            scores[i] = score_query(tok, net, texts, int(p), row)
            if i % 50 == 0:
                rate = (i + 1) / (time.time() - t0)
                print(f"  {i}/{len(q_rows)} ({rate:.2f} queries/s)", flush=True)
    np.savez(OUT / f"ce_{a.model}.npz", scores=scores, q_rows=q_rows, cand=cand)
    print(f"saved {scores.shape} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
