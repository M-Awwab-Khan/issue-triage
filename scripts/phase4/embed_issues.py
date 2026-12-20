"""Phase 4.4a: query vectors for the real-issue questions (local models and Azure).

Usage: python scripts/phase4/embed_issues.py [--azure]

Writes data/interim/rag/qi_<model>.npz (plain, and prefixed for the BGE models). With --azure the
scrubbed question text is sent to the Azure deployment (owner approved, decisions.md "Phase 4.4a");
credentials come from the environment and are never printed. No scores are computed here.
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
MAX_LEN = {"bge-small": 512, "bge-base": 512}


def main() -> None:
    load_dotenv(".env")
    qs = [json.loads(x) for x in (RAG / "questions_issues.jsonl").read_text("utf-8").splitlines()]
    texts = [q["question"] for q in qs]
    for name, ml in MAX_LEN.items():
        m = MODELS[name]
        plain = embed(texts, m, max_len=ml)
        pref = embed([BGE_PREFIX + t for t in texts], m, max_len=ml)
        np.savez(RAG / f"qi_{name}.npz", plain=plain, prefixed=pref)
        print(f"{name}: {len(texts)} questions embedded", flush=True)
    if "--azure" in sys.argv:
        t0 = time.time()
        vecs, tokens = az.embed(texts)
        np.savez(RAG / "qi_azure.npz", plain=vecs)
        print(f"azure: {len(texts)} questions, {tokens} tokens, {time.time() - t0:.0f} s")
        print(f"cost at $0.02 per million tokens: ${tokens * 0.02 / 1e6:.5f} (computed)")


if __name__ == "__main__":
    main()
