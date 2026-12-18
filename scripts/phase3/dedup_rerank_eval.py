"""Phase 3.3 step 3: does reranking the first-stage top 50 help? Metrics with and without it.

Usage: python scripts/phase3/dedup_rerank_eval.py ms-marco-minilm [bge-reranker-base] [--no-mlflow]

First stage: MiniLM exact search (the model carried over from 3.2). Second stage: a zero-shot
cross-encoder scoring (query, candidate) pairs. Variants, each on the same queries:
  first stage            the list as it comes (the baseline; must reproduce the 3.2 numbers)
  rerank top K           reorder the first K candidates by the cross-encoder score (K = 10, 20, 50)
  fusion top 50          reciprocal rank fusion of the first-stage and cross-encoder orders
Queries whose duplicate is not in the top 50 keep their first-stage rank, so recall@50 cannot change.
Test is scored once per variant, no choice is made on it; the paired difference to the first stage
(week bootstrap) says whether a variant helps. Validation is shown for reference.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from triage.dedup import evaluate as ev
from triage.dedup import retrieval as rt
from triage.dedup.candidates import rank_in_lists
from triage.dedup.pairs import build_queries, split_queries
from triage.dedup.rerank import reorder, rrf
from triage.train.tracking import DEFAULT_URI, dvc_hashes, git_info

OUT = Path("data/interim/dedup")
N_BOOT, SEED = 1000, 42
EXPERIMENT = "issue-triage/phase3-dedup"
KS_RERANK = (10, 20, 50)


def show(name: str, m: dict[str, tuple[float, float, float]]) -> None:
    cells = " | ".join(f"{k} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for k, v in m.items())
    print(f"  {name:26s} {cells}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()

    issues = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at"]
    )
    issues["created_at"] = pd.to_datetime(issues["created_at"], utc=True)
    issues = issues.sort_values(["created_at", "issue_number"], ignore_index=True)
    row_of = {int(n): i for i, n in enumerate(issues["issue_number"])}
    created = dict(zip(issues["issue_number"], issues["created_at"], strict=True))
    queries = build_queries(pd.read_parquet(OUT / "pairs.parquet"), created)
    split = split_queries(
        queries, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")
    )
    idx = np.concatenate([split["validation"], split["test"]])
    c = np.load(OUT / "candidates_minilm.npz")
    q_rows, cand, is_test = c["q_rows"], c["cand"], c["is_test"].astype(bool)
    rel = [np.array([row_of[int(x)] for x in queries.relevant[i]]) for i in idx]
    weeks = pd.to_datetime(pd.Series(queries.created[idx])).dt.strftime("%G-W%V").to_numpy()
    if not (q_rows == np.array([row_of[int(n)] for n in queries.number[idx]])).all():
        raise SystemExit("candidate file queries do not match the current pairs")

    vec = np.load(OUT / "emb_minilm.npz")["vectors"].astype(np.float32)
    full = rt.rank_of_best_relevant(rt.Representation(vec, vec), q_rows, rel)  # ranks, whole corpus

    def metrics(order: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
        ranks = rank_in_lists(order, rel, full)
        return ranks, ev.evaluate(ranks[mask], weeks[mask], N_BOOT, SEED)

    val = ~is_test
    base_ranks, base_val = metrics(cand, val)
    _, base_test = metrics(cand, is_test)
    print(f"first stage (MiniLM exact): validation {val.sum()} / test {is_test.sum()} queries")
    show("validation", base_val)
    show("test (3.2: MRR 0.416)", base_test)

    report: dict[str, dict] = {"first_stage": {"validation": base_val, "test": base_test}}
    for model in a.models:
        z = np.load(OUT / f"ce_{model}.npz")
        if not (z["q_rows"] == q_rows).all() or not (z["cand"] == cand).all():
            raise SystemExit(f"{model}: scores do not match the candidate file")
        scores = z["scores"]
        variants = {f"rerank top {k}": reorder(cand, scores, k) for k in KS_RERANK}
        variants["fusion top 50"] = rrf(cand, scores, 50)
        print(f"\n{model}")
        for name, order in variants.items():
            r, mv = metrics(order, val)
            rt_, mt = metrics(order, is_test)
            diff = ev.paired_difference(
                rt_[is_test], base_ranks[is_test], weeks[is_test], N_BOOT, SEED
            )
            report[f"{model} / {name}"] = {"validation": mv, "test": mt, "test_minus_first": diff}
            show(f"{name} (val)", mv)
            show(f"{name} (test)", mt)
            show(f"{name} - first (test)", diff)

    (OUT / "rerank.json").write_text(json.dumps(report, indent=1))

    if not a.no_mlflow:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
        mlflow.set_experiment(EXPERIMENT)
        tags = {**git_info(), **dvc_hashes(Path("dvc.lock"))}
        for key, res in report.items():
            with mlflow.start_run(
                run_name=f"dedup-rerank-{key.replace(' / ', '-').replace(' ', '_')}"
            ):
                mlflow.set_tags({**tags, "split": "validation+test", "task": "duplicate rerank"})
                mlflow.log_params(
                    {"first_stage": "minilm exact", "variant": key, "n_test": int(is_test.sum())}
                )
                for split_name, table in (("val", res["validation"]), ("test", res["test"])):
                    for metric_name, (v, lo, hi) in table.items():
                        metric = metric_name.replace("@", "_at_")
                        mlflow.log_metrics(
                            {
                                f"{split_name}_{metric}": v,
                                f"{split_name}_{metric}_ci_low": lo,
                                f"{split_name}_{metric}_ci_high": hi,
                            }
                        )
                print(f"logged {key}: run {mlflow.active_run().info.run_id}", flush=True)


if __name__ == "__main__":
    main()
