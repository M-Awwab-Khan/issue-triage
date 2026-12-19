"""Phase 4.3c: query vectors for question set v2, and Azure text-embedding-3-small vectors.

Usage: python scripts/phase4/embed_v2.py [--azure]

Local models: embeds the v2 questions only (chunk vectors from embed_corpus.py are reused) into
q2_<model>.npz. With --azure: embeds all chunks (emb_azure.npz) and the v2 questions
(q2_azure.npz) with the Azure deployment, and prints the tokens billed and the time. Credentials
come from the environment and are never printed. No scores are computed here.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from triage.dedup.embed import MODELS, embed
from triage.rag import azure_embed as az

RAG = Path("data/interim/rag")
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_LEN = {"minilm": 256, "bge-small": 512, "bge-base": 512}


def main() -> None:
    load_dotenv()
    qs = [json.loads(x) for x in (RAG / "questions_v2.jsonl").read_text("utf-8").splitlines()]
    texts = [q["question"] for q in qs]
    for name, ml in MAX_LEN.items():
        m = MODELS[name]
        plain = embed(texts, m, max_len=ml)
        pref = embed([BGE_PREFIX + t for t in texts], m, max_len=ml)
        np.savez(RAG / f"q2_{name}.npz", plain=plain, prefixed=pref)
        print(f"{name}: {len(texts)} v2 questions embedded", flush=True)
    if "--azure" in sys.argv:
        chunks = [json.loads(x) for x in (RAG / "corpus.jsonl").read_text("utf-8").splitlines()]
        t0 = time.time()
        qv, q_tok = az.embed(texts)
        np.savez(RAG / "q2_azure.npz", plain=qv)
        cv, c_tok = az.embed([c["text"] for c in chunks])
        np.savez(RAG / "emb_azure.npz", vectors=cv, done=np.ones(len(chunks), dtype=bool))
        secs = time.time() - t0
        print(
            f"azure: {len(chunks)} chunks, {c_tok} + {q_tok} tokens, {secs:.0f}s, dim {cv.shape[1]}"
        )
        print(f"azure cost at $0.02 per million tokens: ${(c_tok + q_tok) / 1e6 * 0.02:.3f}")


if __name__ == "__main__":
    main()
