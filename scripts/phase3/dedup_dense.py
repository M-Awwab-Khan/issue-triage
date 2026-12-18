"""Phase 3.2 step 2: evaluate the zero-shot bi-encoders with exact search, against BM25.

Usage: python scripts/phase3/dedup_dense.py minilm bge-small [--no-mlflow]

Uses the same pairs, queries, split and ranking function as 3.1, so numbers are comparable.
Nothing is trained or tuned: the embedding model is used as published. The only choice made on
validation is which model goes forward to 3.3 (highest validation MRR). Test is scored once per
model. BM25 (clean text, vocabulary fitted before 2024) is rebuilt as the baseline and compared
with a paired bootstrap on the same test queries.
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
from triage.dedup.pairs import build_queries, split_queries
from triage.dedup.text import retrieval_text
from triage.train.tracking import DEFAULT_URI, dvc_hashes, git_info

VALIDATION_START = pd.Timestamp("2024-01-01", tz="UTC")
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
N_BOOT, SEED = 1000, 42
OUT = Path("data/interim/dedup")
EXPERIMENT = "issue-triage/phase3-dedup"


def show(name: str, m: dict[str, tuple[float, float, float]]) -> None:
    cells = " | ".join(f"{k} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for k, v in m.items())
    print(f"  {name:22s} {cells}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument(
        "--vs",
        default="",
        help="also report the paired difference to this dense model (e.g. minilm)",
    )
    a = ap.parse_args()

    issues = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    issues["created_at"] = pd.to_datetime(issues["created_at"], utc=True)
    issues = issues.sort_values(["created_at", "issue_number"], ignore_index=True)
    row_of = {int(n): i for i, n in enumerate(issues["issue_number"])}
    created = dict(zip(issues["issue_number"], issues["created_at"], strict=True))
    queries = build_queries(pd.read_parquet(OUT / "pairs.parquet"), created)
    split = split_queries(queries, VALIDATION_START, TEST_START)

    def rows(idx: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        return (
            np.array([row_of[int(n)] for n in queries.number[idx]]),
            [np.array([row_of[int(x)] for x in queries.relevant[i]]) for i in idx],
        )

    def weeks(idx: np.ndarray) -> np.ndarray:
        return pd.to_datetime(pd.Series(queries.created[idx])).dt.strftime("%G-W%V").to_numpy()

    v_rows, v_rel = rows(split["validation"])
    t_rows, t_rel = rows(split["test"])
    v_weeks, t_weeks = weeks(split["validation"]), weeks(split["test"])

    texts = [
        retrieval_text(t, b, "clean") for t, b in zip(issues["title"], issues["body"], strict=True)
    ]
    bm = rt.bm25(texts, (issues["created_at"] < VALIDATION_START).to_numpy())
    bm_test = rt.rank_of_best_relevant(bm, t_rows, t_rel)
    bm_val = rt.rank_of_best_relevant(bm, v_rows, v_rel)
    print(f"BM25 (3.1 baseline) validation {len(v_rows)} / test {len(t_rows)} queries")
    show("bm25 validation", ev.evaluate(bm_val, v_weeks, N_BOOT, SEED))
    show("bm25 test", ev.evaluate(bm_test, t_weeks, N_BOOT, SEED))

    report: dict[str, dict] = {}
    test_ranks: dict[str, np.ndarray] = {}
    for name in a.models:
        z = np.load(OUT / f"emb_{name}.npz")
        if not z["done"].all():
            raise SystemExit(f"{name}: embeddings incomplete")
        vec = z["vectors"].astype(np.float32)
        if vec.shape[0] != len(issues):
            raise SystemExit(f"{name}: {vec.shape[0]} vectors for {len(issues)} issues")
        rep = rt.Representation(vec, vec)
        rv = rt.rank_of_best_relevant(rep, v_rows, v_rel)
        rtst = rt.rank_of_best_relevant(rep, t_rows, t_rel)
        test_ranks[name] = rtst
        report[name] = {
            "validation": ev.evaluate(rv, v_weeks, N_BOOT, SEED),
            "test": ev.evaluate(rtst, t_weeks, N_BOOT, SEED),
            "test_minus_bm25": ev.paired_difference(rtst, bm_test, t_weeks, N_BOOT, SEED),
        }
        print(f"\n{name}")
        show("validation", report[name]["validation"])
        show("test", report[name]["test"])
        show("dense - bm25 (paired)", report[name]["test_minus_bm25"])

    if a.vs:
        base_vec = np.load(OUT / f"emb_{a.vs}.npz")["vectors"].astype(np.float32)
        base_rep = rt.Representation(base_vec, base_vec)
        base_ranks = rt.rank_of_best_relevant(base_rep, t_rows, t_rel)
        for name in a.models:
            report[name][f"test_minus_{a.vs}"] = ev.paired_difference(
                test_ranks[name], base_ranks, t_weeks, N_BOOT, SEED
            )
            print(f"\n{name} - {a.vs} (paired, test)")
            show("difference", report[name][f"test_minus_{a.vs}"])

    best = max(report, key=lambda n: report[n]["validation"]["mrr"][0])
    print(f"\nmodel carried to 3.3 (best validation MRR): {best}")
    (OUT / f"dense_{'_'.join(a.models)}.json").write_text(
        json.dumps({"best_on_validation": best, **report}, indent=1)
    )

    if not a.no_mlflow:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
        mlflow.set_experiment(EXPERIMENT)
        tags = {**git_info(), **dvc_hashes(Path("dvc.lock"))}
        for name, res in report.items():
            with mlflow.start_run(run_name=f"dedup-dense-{name}"):
                mlflow.set_tags({**tags, "split": "validation+test", "task": "duplicate retrieval"})
                mlflow.log_params(
                    {
                        "method": "dense-zero-shot",
                        "model": name,
                        "text_mode": "clean",
                        "max_len": 256,
                        "search": "exact",
                        "n_validation": len(v_rows),
                        "n_test": len(t_rows),
                    }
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
                print(f"logged {name}: run {mlflow.active_run().info.run_id}", flush=True)


if __name__ == "__main__":
    main()
