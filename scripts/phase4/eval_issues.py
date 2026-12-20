"""Phase 4.4a: score retrieval on the real-issue questions (page level; rules in decisions.md).

Usage:
  python scripts/phase4/eval_issues.py --split dev
  python scripts/phase4/eval_issues.py --split heldout [--prefix] --fuse azure|bge-base

dev: every candidate. heldout: BM25, Azure, bge-base (plain, or with the query instruction if
--prefix) and the fusion of BM25 with the dense model named by --fuse; refuses a second run once
data/interim/rag/heldout_scored_issues.json exists. Writes results_issues_<split>.json.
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
LOCK = RAG / "heldout_scored_issues.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "heldout"), required=True)
    ap.add_argument("--prefix", action="store_true")
    ap.add_argument("--fuse", choices=("azure", "bge-base"))
    a = ap.parse_args()
    if a.split == "heldout":
        if not a.fuse:
            raise SystemExit("--fuse is required for the held-out split")
        if LOCK.exists():
            raise SystemExit(f"held-out set was already scored; see {LOCK.name}")

    chunks = [json.loads(x) for x in (RAG / "corpus.jsonl").read_text("utf-8").splitlines()]
    qs = [json.loads(x) for x in (RAG / "questions_issues.jsonl").read_text("utf-8").splitlines()]
    keep = [i for i, q in enumerate(qs) if q["split"] == a.split]
    sel = [qs[i] for i in keep]
    print(f"{a.split}: {len(sel)} questions, {len(chunks)} chunks")
    cpaths = np.array([c["path"] for c in chunks])
    rel = np.stack([np.isin(cpaths, q["pages"]) for q in sel])
    if not rel.any(axis=1).all():
        raise SystemExit("a question has no relevant chunk")

    scores: dict[str, np.ndarray] = {
        "bm25": rt.bm25_scores([c["text"] for c in chunks], [q["question"] for q in sel])
    }

    def dense(model: str, variant: str) -> np.ndarray:
        d = np.load(RAG / f"emb_{model}.npz")["vectors"]
        return rt.dense_scores(np.load(RAG / f"qi_{model}.npz")[variant][keep], d)

    if a.split == "dev":
        for m in ("bge-small", "bge-base"):
            for v in ("plain", "prefixed"):
                scores[f"{m}/{v}"] = dense(m, v)
        scores["azure/plain"] = dense("azure", "plain")
    else:
        scores["azure/plain"] = dense("azure", "plain")
        v = "prefixed" if a.prefix else "plain"
        scores[f"bge-base/{v}"] = dense("bge-base", v)
    for name in [k for k in scores if k != "bm25"]:
        if a.split == "dev" or name == (
            "azure/plain"
            if a.fuse == "azure"
            else f"bge-base/{'prefixed' if a.prefix else 'plain'}"
        ):
            scores[f"rrf(bm25,{name})"] = rt.rrf([scores["bm25"], scores[name]])

    out: dict[str, Any] = {"split": a.split, "n": len(sel), "methods": {}}
    print("page-level: method, recall@1 @5 @10 @20, MRR [95% over questions]")
    ranks = {}
    for name, s in scores.items():
        r = rt.best_rank(s, rel)
        ranks[name] = r
        m = rt.summarise(r)
        lo, hi = rt.bootstrap(r, "mrr")
        out["methods"][name] = {**m, "mrr_low": lo, "mrr_high": hi}
        print(
            f"{name:32s} {m['recall@1']:.2f} {m['recall@5']:.2f} {m['recall@10']:.2f} "
            f"{m['recall@20']:.2f}  {m['mrr']:.3f} [{lo:.3f}, {hi:.3f}]"
        )

    def paired(x: str, y: str) -> list[float]:
        d, lo, hi = rt.paired_bootstrap(ranks[x], ranks[y], "mrr")
        print(f"{x} minus {y}, MRR: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        return [d, lo, hi]

    print()
    p = out.setdefault("paired_mrr", {})
    if a.split == "dev":
        for b in ("bge-base/plain", "bge-base/prefixed"):
            p[f"azure-{b}"] = paired("azure/plain", b)
        p["azure-bm25"] = paired("azure/plain", "bm25")
    else:
        bb = f"bge-base/{'prefixed' if a.prefix else 'plain'}"
        p["azure-bge"] = paired("azure/plain", bb)
        p["azure-bm25"] = paired("azure/plain", "bm25")
        dn = "azure/plain" if a.fuse == "azure" else bb
        hyb = f"rrf(bm25,{dn})"
        p["hybrid-dense"] = paired(hyb, dn)
        p["hybrid-bm25"] = paired(hyb, "bm25")
        h = hashlib.md5((RAG / "questions_issues.jsonl").read_bytes()).hexdigest()  # noqa: S324
        LOCK.write_text(json.dumps({"questions_md5": h, "prefix": a.prefix, "fuse": a.fuse}))
    (RAG / f"results_issues_{a.split}.json").write_text(json.dumps(out, indent=1), "utf-8")


if __name__ == "__main__":
    main()
