"""Phase 5.3: the BM25 retrieval golden set (decisions.md, "Phase 5 design").

Usage: python scripts/phase5/make_golden_rag.py

Takes a fixed stratified sample (seed 42) of 100 of the 269 v2 questions (manual and class
reference in proportion), keeping only the question text and the expected chunk id. The questions
were written by a model from public `godot-docs` passages and contain no issue text or names. The
chunk text is NOT stored: CI rebuilds the corpus from the pinned docs commit and checks its md5.

These questions are REGRESSION data, not held-out: they were used for choices in Phase 4, so any
new model choice needs a new held-out set.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

RAG = Path("data/interim/rag")
OUT = Path("eval/golden")
N = 100
DOCS_COMMIT = "a272665d44635ec24da0d73835198b3273c58053"


def main() -> None:
    qs = [json.loads(x) for x in (RAG / "questions_v2.jsonl").read_text("utf-8").splitlines() if x]
    rng = random.Random(42)  # noqa: S311
    by_kind = {k: [q for q in qs if q["kind"] == k] for k in ("manual", "class")}
    n_manual = round(N * len(by_kind["manual"]) / len(qs))
    picked = rng.sample(by_kind["manual"], n_manual) + rng.sample(by_kind["class"], N - n_manual)
    picked.sort(key=lambda q: q["qid"])
    rows = [
        {"qid": q["qid"], "kind": q["kind"], "question": q["question"], "chunk_id": q["chunk_id"]}
        for q in picked
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rag_questions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    corpus = (RAG / "corpus.jsonl").read_bytes().replace(b"\r\n", b"\n")  # same on every OS
    meta = {
        "n": len(rows),
        "kinds": {k: sum(r["kind"] == k for r in rows) for k in by_kind},
        "docs_commit": DOCS_COMMIT,
        "corpus_md5_lf": hashlib.md5(corpus).hexdigest(),  # noqa: S324 - an identifier, not security
        "note": "regression set, not held-out; questions model-written from public docs passages",
    }
    (OUT / "rag_questions.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
