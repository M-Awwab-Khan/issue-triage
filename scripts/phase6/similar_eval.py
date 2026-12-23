"""Rules S1b and S2 (decisions.md, 2026-12-24): the serving path against Phase 3 and against today's.

The 700 held-out duplicate queries of Phase 3 (queries created from 2025-01-01, relevant = issues
maintainers marked as duplicates of one another). For every query, what the service would have said
when it was opened: only issues created strictly before it are candidates.

  C  new     fine-tuned MiniLM, `SimilarIssues` code path, index of every issue (the thing shipped)
  A  current bge-base, no instruction, query = title + newline + body cut to 2,000 characters, over
             the 4.4b index (closed-as-completed issues with a long maintainer reply); a query whose
             known duplicates are not in that index scores 0 (the feature cannot suggest them)
  B  bge-base zero-shot over the full index (Phase 3's saved vectors); reported only

S1b: C reproduces Phase 3's fine-tuned seed-42 test MRR within 0.005 and recall@5 within 0.01.
S2:  C minus A, paired week bootstrap on MRR entirely above 0, and recall@5 not lower.
Writes aggregates only (no text, no issue numbers of queries) to the --out JSON.

    python scripts/phase6/similar_eval.py --out eval/reports/similar_eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.dedup import evaluate as ev
from triage.dedup import retrieval as rt
from triage.dedup.pairs import build_queries, split_queries
from triage.dedup.serve import (
    INDEX_FILE,
    WEIGHTS_FILE,
    FineTunedEmbedder,
    SimilarIndex,
)

DEDUP = Path("data/interim/dedup")
RAG = Path("data/interim/rag")
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
VALIDATION_START = pd.Timestamp("2024-01-01", tz="UTC")
N_BOOT, SEED = 1000, 42
QUERY_CHARS = 2000  # what the service passed to the old search: f"{title}\n{body}"[:2000]


def summary(ranks: np.ndarray, weeks: np.ndarray) -> dict[str, dict[str, float]]:
    r = ev.evaluate(ranks, weeks, N_BOOT, SEED)
    return {m: {"value": v, "low": lo, "high": hi} for m, (v, lo, hi) in r.items()}


def diff(a: np.ndarray, b: np.ndarray, weeks: np.ndarray) -> dict[str, dict[str, float]]:
    r = ev.paired_difference(a, b, weeks, N_BOOT, SEED)
    return {m: {"value": v, "low": lo, "high": hi} for m, (v, lo, hi) in r.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    df = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df = df.sort_values(["created_at", "issue_number"], ignore_index=True)
    row_of = {int(n): i for i, n in enumerate(df["issue_number"])}
    created = dict(zip(df["issue_number"], df["created_at"], strict=True))
    queries = build_queries(pd.read_parquet(DEDUP / "pairs.parquet"), created)
    test = split_queries(queries, VALIDATION_START, TEST_START)["test"]
    q_rows = np.array([row_of[int(queries.number[i])] for i in test])
    rel_rows = [np.array([row_of[int(x)] for x in queries.relevant[i]]) for i in test]
    weeks = pd.to_datetime(pd.Series(queries.created[test])).dt.strftime("%G-W%V").to_numpy()
    print(f"{len(q_rows)} test queries", flush=True)

    # C: the shipped path
    index = SimilarIndex.load(DEDUP / INDEX_FILE)
    emb = FineTunedEmbedder(DEDUP / WEIGHTS_FILE)
    if not (index.issue_numbers == df["issue_number"].to_numpy()).all():
        raise SystemExit("the index rows are not in the dataset's order")
    c_ranks = np.zeros(len(q_rows))
    for j, (p, rel) in enumerate(zip(q_rows, rel_rows, strict=True)):
        r = df.iloc[int(p)]
        sc = index.scores(emb.embed_issue(r["title"], r["body"]), before=int(index.created[p]))
        best = sc[rel].max()
        c_ranks[j] = float((sc >= best).sum())  # ties count against the method, as in Phase 3
        if (j + 1) % 100 == 0:
            print("C", j + 1, flush=True)

    # B: bge-base over the full index, Phase 3's vectors and ranking code
    vec = np.load(DEDUP / "emb_bge-base.npz")["vectors"].astype(np.float32)
    b_ranks = rt.rank_of_best_relevant(rt.Representation(vec, vec), q_rows, rel_rows).astype(float)

    # A: what serves today
    from triage.agent.tools import Embedder

    docs = [json.loads(x) for x in (RAG / "issue_docs.jsonl").read_text("utf-8").splitlines() if x]
    dvec = np.load(RAG / "issue_emb_bge-base.npz")["vectors"].astype(np.float32)
    d_num = np.array([int(d["issue_number"]) for d in docs])
    d_created = np.array([created[int(n)].value // 10**9 for n in d_num])
    in_index = set(d_num.tolist())
    bge = Embedder()
    a_ranks = np.full(len(q_rows), np.inf)
    n_reachable = 0
    for j, (p, rel) in enumerate(zip(q_rows, rel_rows, strict=True)):
        r = df.iloc[int(p)]
        rel_nums = {int(df.iloc[int(x)]["issue_number"]) for x in rel}
        reachable = rel_nums & in_index
        q = bge(f"{r['title']}\n{r['body']}"[:QUERY_CHARS], False)
        sc = dvec @ q
        sc[d_created >= int(index.created[p])] = -np.inf
        rel_pos = [i for i, n in enumerate(d_num) if int(n) in reachable]
        if rel_pos and np.isfinite(sc[rel_pos]).any():
            n_reachable += 1
            best = sc[rel_pos][np.isfinite(sc[rel_pos])].max()
            a_ranks[j] = float((sc >= best).sum())
        if (j + 1) % 100 == 0:
            print("A", j + 1, flush=True)

    phase3 = json.loads(
        (DEDUP / "dense_minilm-ft-s42_minilm-ft-s43_minilm-ft-s44.json").read_text()
    )
    p3 = phase3["minilm-ft-s42"]["test"]
    c = summary(c_ranks, weeks)
    s1b_mrr = abs(c["mrr"]["value"] - p3["mrr"][0])
    s1b_r5 = abs(c["recall@5"]["value"] - p3["recall@5"][0])
    d_ca = diff(c_ranks, a_ranks, weeks)
    d_cb = diff(c_ranks, b_ranks, weeks)
    report = {
        "n_queries": int(len(q_rows)),
        "queries_with_a_known_duplicate_in_the_current_index": n_reachable,
        "C_new": c,
        "A_current": summary(a_ranks, weeks),
        "B_bge_base_full_index": summary(b_ranks, weeks),
        "phase3_finetuned_seed42_test": {"mrr": p3["mrr"][0], "recall@5": p3["recall@5"][0]},
        "C_minus_A": d_ca,
        "C_minus_B": d_cb,
        "S1b": {
            "mrr_abs_diff": s1b_mrr,
            "recall5_abs_diff": s1b_r5,
            "met": bool(s1b_mrr <= 0.005 and s1b_r5 <= 0.01),
        },
        "S2": {
            "mrr_diff_low_above_0": bool(d_ca["mrr"]["low"] > 0),
            "recall5_not_lower": bool(d_ca["recall@5"]["value"] >= 0),
            "met": bool(d_ca["mrr"]["low"] > 0 and d_ca["recall@5"]["value"] >= 0),
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
