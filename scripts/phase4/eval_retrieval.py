"""Phase 4.3: score retrieval methods on the RAG question set.

Usage:
  python scripts/phase4/eval_retrieval.py --split dev
  python scripts/phase4/eval_retrieval.py --split heldout --dense bge-small [--prefix]

`dev` scores every method on the 38 development questions (this is where choices are made).
`heldout` scores only BM25, the chosen dense method and their fusion on the 55 held-out questions,
ONCE: it refuses to run again once data/interim/rag/heldout_scored.json exists (see decisions.md,
"Phase 4.3"). Needs data/interim/rag/{corpus,questions}.jsonl and the embeddings from
embed_corpus.py. Results are written to data/interim/rag/results_<split>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from triage.rag import retrieve as rt

RAG = Path("data/interim/rag")
MODELS = ("minilm", "bge-small", "bge-base", "azure")  # azure: text-embedding-3-small


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "heldout"), required=True)
    ap.add_argument("--dense", choices=MODELS)
    ap.add_argument("--prefix", action="store_true", help="BGE query instruction")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", choices=("v1", "v2"), default="v1", help="question set")
    a = ap.parse_args()
    v2 = a.set == "v2"
    tag = "_v2" if v2 else ""
    lock = RAG / f"heldout_scored{tag}.json"
    if a.split == "heldout":
        if not a.dense:
            raise SystemExit("--dense is required for the held-out split")
        if lock.exists() and not a.force:
            raise SystemExit(f"held-out set was already scored; see {lock.name}")

    chunks = [json.loads(x) for x in (RAG / "corpus.jsonl").read_text("utf-8").splitlines()]
    qs = [json.loads(x) for x in (RAG / f"questions{tag}.jsonl").read_text("utf-8").splitlines()]
    keep = [i for i, q in enumerate(qs) if q["split"] == a.split]
    sel = [qs[i] for i in keep]
    print(f"{a.split}: {len(sel)} questions, {len(chunks)} chunks")
    ids = [c["chunk_id"] for c in chunks]
    paths = [c["path"] for c in chunks]
    src = [q["chunk_id"] for q in sel]
    rel = {
        "chunk": rt.relevance(ids, paths, src, page=False),
        "page": rt.relevance(ids, paths, src, page=True),
    }

    scores: dict[str, np.ndarray] = {
        "bm25": rt.bm25_scores([c["text"] for c in chunks], [q["question"] for q in sel])
    }
    dense: dict[str, np.ndarray] = {}
    models = MODELS if a.split == "dev" else (a.dense,)
    for m in models:
        if not (RAG / f"emb_{m}.npz").exists() or not np.load(RAG / f"emb_{m}.npz")["done"].all():
            print(f"skipping {m}: embeddings not finished")
            continue
        d = np.load(RAG / f"emb_{m}.npz")["vectors"]
        qv = np.load(RAG / f"q{'2' if v2 else ''}_{m}.npz")
        variants = (
            ("plain", "prefixed") if m in ("bge-small", "bge-base") and a.split == "dev" else None
        )
        if a.split == "heldout":
            variants = ("prefixed" if a.prefix and m != "azure" else "plain",)
        for v in variants or ("plain",):
            dense[f"{m}/{v}"] = rt.dense_scores(qv[v][keep], d)
    scores.update(dense)
    fuse_with = list(dense) if a.split == "dev" else list(dense)
    for name in fuse_with:
        scores[f"rrf(bm25,{name})"] = rt.rrf([scores["bm25"], scores[name]])

    out: dict[str, Any] = {"set": a.set, "split": a.split, "n": len(sel), "methods": {}}
    for level in ("chunk", "page"):
        print(f"\n{level}-level (source {'chunk' if level == 'chunk' else 'page'}):")
        print(f"{'method':32s} recall@1  @5  @10  @20   MRR [95% over questions]")
        for name, s in scores.items():
            r = rt.best_rank(s, rel[level])
            m = rt.summarise(r)
            lo, hi = rt.bootstrap(r, "mrr")
            out["methods"].setdefault(name, {})[level] = {**m, "mrr_low": lo, "mrr_high": hi}
            print(
                f"{name:32s} {m['recall@1']:.2f} {m['recall@5']:.2f} {m['recall@10']:.2f} "
                f"{m['recall@20']:.2f}  {m['mrr']:.3f} [{lo:.3f}, {hi:.3f}]"
            )
    if a.split == "heldout":  # the H1 comparison, hybrid minus each part, chunk level
        hyb = f"rrf(bm25,{next(iter(dense))})"
        rh = rt.best_rank(scores[hyb], rel["chunk"])
        for part in ("bm25", next(iter(dense))):
            d, lo, hi = rt.paired_bootstrap(rh, rt.best_rank(scores[part], rel["chunk"]), "mrr")
            out.setdefault("paired_mrr_hybrid_minus", {})[part] = [d, lo, hi]
            print(f"\nhybrid minus {part}, MRR: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        h = hashlib.md5((RAG / f"questions{tag}.jsonl").read_bytes()).hexdigest()  # noqa: S324
        lock.write_text(json.dumps({"questions_md5": h, "dense": a.dense, "prefix": a.prefix}))
    (RAG / f"results{tag}_{a.split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
