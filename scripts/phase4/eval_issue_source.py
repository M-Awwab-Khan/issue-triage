"""Phase 4.4b: score the closed-issue source (rules: decisions.md, "Phase 4.4b").

Usage:
  python scripts/phase4/eval_issue_source.py --split dev
  python scripts/phase4/eval_issue_source.py --split heldout --variant bm25|plain|prefixed

dev: issue retrieval variants (BM25, bge-base plain, bge-base with instruction), docs-only and
combined page rankings. heldout: the variant given by --variant, scored ONCE (lock file).
(A) issue source alone on questions with a relevant eligible issue; (B) docs only (page ranking,
bge-base + instruction); (C) combined (top 10 issues vote for linked pages, RRF k = 60).
Writes results_issue_source_<split>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from triage.rag import issue_source as src
from triage.rag import retrieve as rt

RAG = Path("data/interim/rag")
LOCK = RAG / "heldout_scored_issue_source.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "heldout"), required=True)
    ap.add_argument("--variant", choices=("bm25", "plain", "prefixed"))
    a = ap.parse_args()
    if a.split == "heldout":
        if not a.variant:
            raise SystemExit("--variant is required for the held-out split")
        if LOCK.exists():
            raise SystemExit(f"held-out set was already scored; see {LOCK.name}")

    chunks = [json.loads(x) for x in (RAG / "corpus.jsonl").read_text("utf-8").splitlines()]
    qs = [json.loads(x) for x in (RAG / "questions_issues.jsonl").read_text("utf-8").splitlines()]
    docs = [json.loads(x) for x in (RAG / "issue_docs.jsonl").read_text("utf-8").splitlines()]
    keep = [i for i, q in enumerate(qs) if q["split"] == a.split]
    sel = [qs[i] for i in keep]
    print(f"{a.split}: {len(sel)} questions, {len(chunks)} chunks, {len(docs)} issue documents")

    pages = sorted({c["path"] for c in chunks})
    pidx = {p: i for i, p in enumerate(pages)}
    chunk_page = np.array([pidx[c["path"]] for c in chunks])
    rel_page = np.zeros((len(sel), len(pages)), dtype=bool)
    for r, q in enumerate(sel):
        for p in q["pages"]:
            rel_page[r, pidx[p]] = True

    def ts(x: str) -> np.datetime64:
        return np.datetime64(pd.Timestamp(x).tz_convert("UTC").tz_localize(None))

    q_time = np.array([ts(q["created_at"]) for q in sel])
    elig = src.eligible(
        q_time,
        np.array([q["issue_number"] for q in sel]),
        np.array([ts(d["created_at"]) for d in docs]),
        np.array([ts(d["last_reply_at"]) for d in docs]),
        np.array([d["issue_number"] for d in docs]),
    )
    doc_pages = [[pidx[p] for p in d["pages"]] for d in docs]
    rel_issue = np.stack(
        [
            elig[r]
            & np.array([bool(set(dp) & set(np.flatnonzero(rel_page[r]))) for dp in doc_pages])
            for r in range(len(sel))
        ]
    )
    has = rel_issue.any(axis=1)
    print(f"questions with a relevant eligible issue: {int(has.sum())} of {len(sel)}")

    # docs only (page ranking), bge-base with the query instruction
    chunk_vec = np.load(RAG / "emb_bge-base.npz")["vectors"]
    qv = np.load(RAG / "qi_bge-base.npz")
    docs_chunk = rt.dense_scores(qv["prefixed"][keep], chunk_vec)
    docs_pg = src.page_scores(docs_chunk, chunk_page, len(pages))

    issue_vec = np.load(RAG / "issue_emb_bge-base.npz")["vectors"]
    issue_scores = {
        "bm25": rt.bm25_scores([d["text"] for d in docs], [q["question"] for q in sel]),
        "plain": rt.dense_scores(qv["plain"][keep], issue_vec),
        "prefixed": rt.dense_scores(qv["prefixed"][keep], issue_vec),
    }
    variants = ("bm25", "plain", "prefixed") if a.split == "dev" else (a.variant,)

    out: dict[str, Any] = {"split": a.split, "n": len(sel), "n_with_relevant_issue": int(has.sum())}
    ranks: dict[str, np.ndarray] = {"docs": rt.best_rank(docs_pg, rel_page)}
    print("\n(A) issue source alone, on questions with a relevant earlier issue; MRR [95%]")
    for v in variants:
        sc = np.where(elig, issue_scores[v], -np.inf)
        r = rt.best_rank(sc[has], rel_issue[has])
        m = rt.summarise(r)
        lo, hi = rt.bootstrap(r, "mrr")
        out[f"A_{v}"] = {**m, "mrr_low": lo, "mrr_high": hi}
        print(
            f"  {v:9s} {m['recall@1']:.2f} {m['recall@5']:.2f} {m['recall@10']:.2f} "
            f"{m['recall@20']:.2f}  {m['mrr']:.3f} [{lo:.3f}, {hi:.3f}]"
        )
        votes = src.issue_votes(
            sc, doc_pages, len(pages), min_score=0.0 if v == "bm25" else -np.inf
        )
        ranks[f"combined/{v}"] = rt.best_rank(src.fuse_pages(docs_pg, votes), rel_page)

    print("\n(B, C) page ranking, all questions; recall@1 @5 @10 @20, MRR [95%]")
    for name, r in ranks.items():
        for tag, mask in (("all", np.ones(len(sel), dtype=bool)), ("with-issue", has)):
            m = rt.summarise(r[mask])
            lo, hi = rt.bootstrap(r[mask], "mrr")
            out[f"{name}|{tag}"] = {**m, "mrr_low": lo, "mrr_high": hi}
            print(
                f"  {name:18s} {tag:10s} {m['recall@1']:.2f} {m['recall@5']:.2f} "
                f"{m['recall@10']:.2f} {m['recall@20']:.2f}  {m['mrr']:.3f} [{lo:.3f}, {hi:.3f}]"
            )
    print("\npaired MRR, combined minus docs only [95%]")
    for v in variants:
        for tag, mask in (("all", np.ones(len(sel), dtype=bool)), ("with-issue", has)):
            d, lo, hi = rt.paired_bootstrap(
                ranks[f"combined/{v}"][mask], ranks["docs"][mask], "mrr"
            )
            out[f"paired_{v}|{tag}"] = [d, lo, hi]
            print(f"  {v:9s} {tag:10s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if a.split == "heldout":
        h = hashlib.md5((RAG / "issue_docs.jsonl").read_bytes()).hexdigest()  # noqa: S324
        LOCK.write_text(json.dumps({"issue_docs_md5": h, "variant": a.variant}))
    (RAG / f"results_issue_source_{a.split}.json").write_text(json.dumps(out, indent=1), "utf-8")


if __name__ == "__main__":
    main()
