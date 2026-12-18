"""Phase 3.1: duplicate-pair statistics and the sparse retrieval baselines (TF-IDF, BM25, recency).

Usage: python scripts/phase3/dedup_baselines.py [--no-mlflow]

1. Builds the duplicate pairs from the raw timelines (both sides), the queries (one per issue that is
   the later member of a pair) and the time split: train before 2024-01-01, validation in 2024, test
   from 2025-01-01 (the Phase 2 test period).
2. For each method and text mode, ranks the best relevant earlier issue for every validation query.
   The text mode is chosen per method on validation MRR only.
3. Scores the chosen configuration on the test queries, once per method, and reports recall@1/5/10/50
   and MRR with week-bootstrap intervals, plus the paired TF-IDF - BM25 difference.
Retrieval is over ALL issues created before the query (not only the same split). Vocabulary and IDF
are fitted on issues created before 2024-01-01. Logged to MLflow unless --no-mlflow is given.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from triage.dedup import evaluate as ev
from triage.dedup import retrieval as rt
from triage.dedup.pairs import Queries, build_pairs, build_queries, components, split_queries
from triage.dedup.text import MODES, retrieval_text
from triage.train.tracking import DEFAULT_URI, dvc_hashes, git_info

VALIDATION_START = pd.Timestamp("2024-01-01", tz="UTC")
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
N_BOOT, SEED = 1000, 42
OUT = Path("data/interim/dedup")
EXPERIMENT = "issue-triage/phase3-dedup"


def load_issues() -> pd.DataFrame:
    df = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df.sort_values(["created_at", "issue_number"], ignore_index=True)


def load_pairs(issues: pd.DataFrame) -> pd.DataFrame:
    cache = OUT / "pairs.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    raw = pd.read_parquet("data/raw/issues.parquet", columns=["number", "payload"])
    created = dict(zip(issues["issue_number"], issues["created_at"], strict=True))
    pairs = build_pairs(zip(raw["number"], raw["payload"], strict=True), created)
    OUT.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(cache)
    return pairs


def describe(pairs: pd.DataFrame, queries: Queries, split: dict[str, np.ndarray]) -> dict:
    comp = components(pairs)
    sizes = pd.Series(comp).value_counts()
    rel = np.array([len(r) for r in queries.relevant])
    return {
        "pairs": len(pairs),
        "pairs_by_source": pairs["source"].value_counts().to_dict(),
        "queries": len(queries),
        "queries_by_period": {k: int(len(v)) for k, v in split.items()},
        "components": int(len(sizes)),
        "component_size_max": int(sizes.max()),
        "components_larger_than_2": int((sizes > 2).sum()),
        "relevant_per_query_mean": float(rel.mean()),
        "relevant_per_query_max": int(rel.max()),
        "queries_with_more_than_one_relevant": int((rel > 1).sum()),
    }


def show(name: str, m: dict[str, tuple[float, float, float]]) -> None:
    cells = " | ".join(f"{k} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for k, v in m.items())
    print(f"  {name:28s} {cells}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    issues = load_issues()
    row_of = {int(n): i for i, n in enumerate(issues["issue_number"])}
    created = dict(zip(issues["issue_number"], issues["created_at"], strict=True))
    pairs = load_pairs(issues)
    queries = build_queries(pairs, created)
    direct = build_queries(pairs, created, relevance="direct")
    split = split_queries(queries, VALIDATION_START, TEST_START)
    stats = describe(pairs, queries, split)
    print(json.dumps(stats, indent=1), flush=True)

    def rows(q: Queries, idx: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        return (
            np.array([row_of[int(n)] for n in q.number[idx]]),
            [np.array([row_of[int(x)] for x in q.relevant[i]]) for i in idx],
        )

    def weeks(q: Queries, idx: np.ndarray) -> np.ndarray:
        return pd.to_datetime(pd.Series(q.created[idx])).dt.strftime("%G-W%V").to_numpy()

    fit_mask = (issues["created_at"] < VALIDATION_START).to_numpy()
    reps: dict[tuple[str, str], rt.Representation] = {}
    for mode in MODES:
        texts = [
            retrieval_text(t, b, mode) for t, b in zip(issues["title"], issues["body"], strict=True)
        ]
        t0 = time.time()
        reps[("tfidf", mode)] = rt.tfidf(texts, fit_mask)
        reps[("bm25", mode)] = rt.bm25(texts, fit_mask)
        print(f"representations for text mode {mode} built in {time.time() - t0:.0f}s", flush=True)
    n = len(issues)
    reps[("recency", "-")] = rt.Representation(
        np.ones((n, 1)), np.arange(n, dtype=np.float64)[:, None]
    )

    v_rows, v_rel = rows(queries, split["validation"])
    v_groups = weeks(queries, split["validation"])
    print(
        f"\nVALIDATION (2024, {len(v_rows)} queries): text mode chosen per method by MRR",
        flush=True,
    )
    chosen: dict[str, tuple[str, str]] = {"recency": ("recency", "-")}
    val_metrics: dict[str, dict] = {}
    for method in ("tfidf", "bm25"):
        best, best_mrr = None, -1.0
        for mode in MODES:
            ranks = rt.rank_of_best_relevant(reps[(method, mode)], v_rows, v_rel)
            m = ev.evaluate(ranks, v_groups, N_BOOT, SEED)
            val_metrics[f"{method}/{mode}"] = m
            show(f"{method} / {mode}", m)
            if m["mrr"][0] > best_mrr:
                best, best_mrr = mode, m["mrr"][0]
        chosen[method] = (method, str(best))
    ranks = rt.rank_of_best_relevant(reps[("recency", "-")], v_rows, v_rel)
    val_metrics["recency"] = ev.evaluate(ranks, v_groups, N_BOOT, SEED)
    show("recency (newest first)", val_metrics["recency"])
    print("chosen on validation:", {k: v[1] for k, v in chosen.items()}, flush=True)

    t_rows, t_rel = rows(queries, split["test"])
    t_groups = weeks(queries, split["test"])
    td_rows, td_rel = rows(direct, split_queries(direct, VALIDATION_START, TEST_START)["test"])
    print(f"\nTEST (from 2025-01-01, {len(t_rows)} queries; scored once per method)", flush=True)
    test_ranks: dict[str, np.ndarray] = {}
    test_metrics: dict[str, dict] = {}
    for method, key in chosen.items():
        test_ranks[method] = rt.rank_of_best_relevant(reps[key], t_rows, t_rel)
        test_metrics[method] = ev.evaluate(test_ranks[method], t_groups, N_BOOT, SEED)
        show(f"{method} / {key[1]}", test_metrics[method])
    sens = {}
    for method in ("tfidf", "bm25"):
        r = rt.rank_of_best_relevant(reps[chosen[method]], td_rows, td_rel)
        sens[method] = ev.evaluate(
            r,
            weeks(direct, split_queries(direct, VALIDATION_START, TEST_START)["test"]),
            N_BOOT,
            SEED,
        )
        show(f"{method} direct pairs only", sens[method])
    diff = ev.paired_difference(test_ranks["tfidf"], test_ranks["bm25"], t_groups, N_BOOT, SEED)
    print("\npaired TF-IDF - BM25 (test):", flush=True)
    show("difference", diff)
    for k in (10, 50):
        m = test_metrics["bm25"][f"recall@{k}"][0]
        print(f"  BM25 candidate recall@{k} = {m:.3f}: the ceiling for a reranker over the top {k}")

    report = {
        "stats": stats,
        "chosen": {k: v[1] for k, v in chosen.items()},
        "validation": val_metrics,
        "test": test_metrics,
        "test_direct": sens,
        "paired_tfidf_minus_bm25": diff,
        "n_queries": {"validation": len(v_rows), "test": len(t_rows)},
    }
    (OUT / "baselines.json").write_text(json.dumps(report, indent=1))

    if not a.no_mlflow:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
        mlflow.set_experiment(EXPERIMENT)
        tags = {**git_info(), **dvc_hashes(Path("dvc.lock"))}
        for method, key in chosen.items():
            with mlflow.start_run(run_name=f"dedup-{method}"):
                mlflow.set_tags({**tags, "split": "validation+test", "task": "duplicate retrieval"})
                mlflow.log_params(
                    {
                        "method": method,
                        "text_mode": key[1],
                        "fit_before": "2024-01-01",
                        "relevance": "component",
                        "n_validation": len(v_rows),
                        "n_test": len(t_rows),
                    }
                )
                for split_name, table in (
                    ("val", val_metrics.get(f"{key[0]}/{key[1]}", val_metrics.get(method))),
                    ("test", test_metrics[method]),
                ):
                    for metric_name, (v, lo, hi) in table.items():
                        metric = metric_name.replace("@", "_at_")  # MLflow names cannot contain @
                        mlflow.log_metrics(
                            {
                                f"{split_name}_{metric}": v,
                                f"{split_name}_{metric}_ci_low": lo,
                                f"{split_name}_{metric}_ci_high": hi,
                            }
                        )
                print(f"logged {method}: run {mlflow.active_run().info.run_id}", flush=True)


if __name__ == "__main__":
    main()
