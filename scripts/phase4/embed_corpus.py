"""Phase 4.3: embed the docs chunks and the questions (zero-shot bi-encoders, CPU).

Usage: python scripts/phase4/embed_corpus.py minilm bge-small bge-base

Writes data/interim/rag/emb_<model>.npz (chunks, resumable) and q_<model>.npz (questions, with and
without BGE's query instruction). Chunk text includes its heading path. No scores are computed here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from triage.dedup.embed import MODELS, embed

RAG = Path("data/interim/rag")
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_LEN = {"minilm": 256, "bge-small": 512, "bge-base": 512}


def main() -> None:
    chunks = [json.loads(x) for x in (RAG / "corpus.jsonl").read_text("utf-8").splitlines()]
    qs = [json.loads(x) for x in (RAG / "questions.jsonl").read_text("utf-8").splitlines()]
    for name in sys.argv[1:]:
        m = MODELS[name]
        ml = MAX_LEN[name]
        print(f"{name}: queries", flush=True)
        plain = embed([q["question"] for q in qs], m, max_len=ml)
        pref = embed([BGE_PREFIX + q["question"] for q in qs], m, max_len=ml)
        np.savez(RAG / f"q_{name}.npz", plain=plain, prefixed=pref)
        print(f"{name}: {len(chunks)} chunks", flush=True)
        vec = embed([c["text"] for c in chunks], m, max_len=ml, cache=RAG / f"emb_{name}.npz")
        np.savez(RAG / f"emb_{name}.npz", vectors=vec, done=np.ones(len(chunks), dtype=bool))
        print(f"{name}: done", flush=True)


if __name__ == "__main__":
    main()
