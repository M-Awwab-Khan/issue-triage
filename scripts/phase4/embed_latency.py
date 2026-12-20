"""Phase 4.3c: time embedding ONE question at a time (what a live query costs), per candidate.

Usage: python scripts/phase4/embed_latency.py

Uses 30 v2 development questions. Azure: one HTTP request per question (network + service time,
from this laptop). Local models: tokenizer + forward pass on CPU with the model already loaded
(model loading time is not included). One warm-up call each. Prints median and 95th percentile in
milliseconds. A single machine and network, not a benchmark.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from transformers import AutoModel, AutoTokenizer

from triage.dedup.embed import MODELS, pool
from triage.rag import azure_embed as az

RAG = Path("data/interim/rag")
PREFIX = "Represent this sentence for searching relevant passages: "


def summary(name: str, ms: list[float]) -> None:
    p95 = float(np.percentile(ms, 95))
    print(f"{name:28s} median {statistics.median(ms):7.1f} ms   p95 {p95:7.1f} ms   n={len(ms)}")


def main() -> None:
    load_dotenv()
    qs = [json.loads(x) for x in (RAG / "questions_v2.jsonl").read_text("utf-8").splitlines()]
    texts = [q["question"] for q in qs if q["split"] == "dev"][:30]
    az.embed([texts[0]])  # warm-up
    ms = []
    for t in texts:
        t0 = time.perf_counter()
        az.embed([t])
        ms.append((time.perf_counter() - t0) * 1000)
    summary("azure text-embedding-3-small", ms)
    for name in ("minilm", "bge-small", "bge-base"):
        m = MODELS[name]
        tok = AutoTokenizer.from_pretrained(m.hf_id)
        net = AutoModel.from_pretrained(m.hf_id).eval()
        pre = PREFIX if name != "minilm" else ""

        def one(
            t: str, tok: AutoTokenizer = tok, net: AutoModel = net, m=m, pre: str = pre
        ) -> None:
            with torch.no_grad():
                enc = tok([pre + t], truncation=True, max_length=512, return_tensors="pt")
                pool(net(**enc).last_hidden_state, enc["attention_mask"], m.pooling)

        one(texts[0])
        ms = []
        for t in texts:
            t0 = time.perf_counter()
            one(t)
            ms.append((time.perf_counter() - t0) * 1000)
        summary(f"{name} (CPU)", ms)


if __name__ == "__main__":
    main()
