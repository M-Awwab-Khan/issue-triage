"""Phase 4.3b: Postgres full-text search + pgvector, loaded and scored on the RAG question set.

Usage:
  python scripts/phase4/pg_retrieval.py --load                 (create rag.chunks with the --dense vectors)
  python scripts/phase4/pg_retrieval.py --split dev
  python scripts/phase4/pg_retrieval.py --split heldout --rank ts_rank_cd   (ONCE, see decisions.md)

DATABASE_URL is read from the environment / .env and never printed. Each question is searched with
its top 100 results; chunk ids are compared with the expected source (chunk and page level). Ranks
beyond 100 count as misses (MRR contribution about 0), so MRR here is a slight underestimate of an
unlimited ranking; recall@k for k <= 20 is exact. Vectors: --dense (default bge-base) with the query instruction.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from dotenv import load_dotenv

from triage.rag import pgstore as pg
from triage.rag import retrieve as rt

RAG = Path("data/interim/rag")
N = 100


def timed(fn: Any, items: list[Any]) -> tuple[list[list[str]], float]:
    t0 = time.perf_counter()
    out = [fn(x) for x in items]
    return out, (time.perf_counter() - t0) / len(items) * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--split", choices=("dev", "heldout"))
    ap.add_argument("--dense", choices=("bge-small", "bge-base", "azure"), default="bge-base")
    ap.add_argument("--set", choices=("v1", "v2"), default="v1", help="question set")
    ap.add_argument("--rank", choices=("ts_rank", "ts_rank_cd"), default="ts_rank_cd")
    a = ap.parse_args()
    load_dotenv()
    tag = "_v2" if a.set == "v2" else ""
    lock = RAG / f"heldout_scored_pg{tag}.json"
    chunks = [json.loads(x) for x in (RAG / "corpus.jsonl").read_text("utf-8").splitlines()]
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        if a.load:
            vecs = np.load(RAG / f"emb_{a.dense}.npz")["vectors"]
            t0 = time.time()
            pg.load(conn, chunks, vecs)
            n = conn.execute("SELECT count(*) FROM rag.chunks").fetchone()
            print(f"loaded {n[0] if n else '?'} chunks in {time.time() - t0:.0f}s")
        if not a.split:
            return
        if a.split == "heldout" and lock.exists():
            raise SystemExit(
                "held-out set was already scored on Postgres; see heldout_scored_pg.json"
            )
        qs = [
            json.loads(x) for x in (RAG / f"questions{tag}.jsonl").read_text("utf-8").splitlines()
        ]
        keep = [i for i, q in enumerate(qs) if q["split"] == a.split]
        sel = [qs[i] for i in keep]
        qfile = RAG / f"q{'2' if a.set == 'v2' else ''}_{a.dense}.npz"
        qv = np.load(qfile)["plain" if a.dense == "azure" else "prefixed"][keep]
        src = [q["chunk_id"] for q in sel]
        questions = [q["question"] for q in sel]
        print(f"{a.split}: {len(sel)} questions")

        methods: dict[str, list[list[str]]] = {}
        ms: dict[str, float] = {}
        ranks_to_try = ("ts_rank", "ts_rank_cd") if a.split == "dev" else (a.rank,)
        for rk in ranks_to_try:
            methods[f"pg_fts/{rk}"], ms[f"pg_fts/{rk}"] = timed(
                lambda q, rk=rk: pg.fts_search(conn, q, N, rk), questions
            )
        idx = list(range(len(sel)))
        methods["pgvector exact"], ms["pgvector exact"] = timed(
            lambda i: pg.vec_search(conn, qv[i], N, exact=True), idx
        )
        methods["pgvector hnsw"], ms["pgvector hnsw"] = timed(
            lambda i: pg.vec_search(conn, qv[i], N, exact=False), idx
        )
        for rk in ranks_to_try:
            name = f"pg rrf(fts/{rk}, hnsw)"
            methods[name] = [
                pg.rrf_lists([f, v])[:N]
                for f, v in zip(methods[f"pg_fts/{rk}"], methods["pgvector hnsw"], strict=True)
            ]

        out: dict[str, Any] = {"split": a.split, "n": len(sel), "methods": {}}
        for level, fn in (("chunk", pg.ranks_from_lists), ("page", pg.page_ranks_from_lists)):
            print(f"\n{level}-level:")
            print(f"{'method':32s} recall@1  @5  @10  @20   MRR [95%]   ms/query")
            for name, lists in methods.items():
                r = fn(lists, src)
                m = rt.summarise(r)
                lo, hi = rt.bootstrap(r, "mrr")
                out["methods"].setdefault(name, {})[level] = {**m, "mrr_low": lo, "mrr_high": hi}
                t = f"{ms[name]:.1f}" if name in ms else "-"
                print(
                    f"{name:32s} {m['recall@1']:.2f} {m['recall@5']:.2f} {m['recall@10']:.2f} "
                    f"{m['recall@20']:.2f}  {m['mrr']:.3f} [{lo:.3f}, {hi:.3f}]  {t}"
                )
        # approximate vs exact vector search: does HNSW return what a full scan returns?
        ex, ap_ = methods["pgvector exact"], methods["pgvector hnsw"]
        top1 = float(np.mean([e[0] == h[0] for e, h in zip(ex, ap_, strict=True)]))
        ov20 = float(
            np.mean([len(set(e[:20]) & set(h[:20])) / 20 for e, h in zip(ex, ap_, strict=True)])
        )
        out["hnsw_vs_exact"] = {"top1_same": top1, "top20_overlap": ov20}
        print(f"\nHNSW vs exact: same top-1 {top1:.2f}, mean top-20 overlap {ov20:.2f}")
        (RAG / f"results_pg{tag}_{a.split}.json").write_text(
            json.dumps(out, indent=1), encoding="utf-8"
        )
        if a.split == "heldout":
            lock.write_text(json.dumps({"rank": a.rank}))


if __name__ == "__main__":
    main()
