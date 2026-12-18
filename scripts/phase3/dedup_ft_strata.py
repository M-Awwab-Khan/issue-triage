"""Phase 3.4 step 3: is the fine-tuning gain a general skill or memorised issues?

Usage: python scripts/phase3/dedup_ft_strata.py minilm-ft-s42 [minilm-ft-s43 ...]

Fine-tuning used duplicate pairs from before 2024. A test query (2025 on) can still have its true
duplicate among issues the model saw in training: as a query, a positive or a hard negative. The
model may then have learned those particular issues. This script splits the test queries into

  exposed    at least one relevant issue appeared in training (as query, positive or negative)
  unexposed  none did: the model never saw any of its relevant issues

and reports MRR and recall for zero-shot MiniLM and the fine-tuned model in each stratum, with the
paired difference (week bootstrap). The unexposed stratum is the clean test of generalisation.
This is an analysis added AFTER the pass rule was met; the pass rule itself is unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from triage.dedup import evaluate as ev
from triage.dedup import retrieval as rt
from triage.dedup.pairs import build_queries, split_queries

OUT = Path("data/interim/dedup")
N_BOOT, SEED = 1000, 42


def show(name: str, m: dict[str, tuple[float, float, float]]) -> None:
    keys = ("recall@1", "recall@10", "recall@50", "mrr")
    cells = " | ".join(f"{k} {m[k][0]:.3f} [{m[k][1]:.3f}, {m[k][2]:.3f}]" for k in keys)
    print(f"  {name:22s} {cells}", flush=True)


def main() -> None:
    models = sys.argv[1:] or ["minilm-ft-s42"]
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
    )["test"]
    q_rows = np.array([row_of[int(n)] for n in queries.number[split]])
    rel = [np.array([row_of[int(x)] for x in queries.relevant[i]]) for i in split]
    weeks = pd.to_datetime(pd.Series(queries.created[split])).dt.strftime("%G-W%V").to_numpy()

    z = np.load(OUT / "kaggle34" / "train_pairs.npz")
    seen = set(z["q"].tolist()) | set(z["pos"].tolist()) | set(z["pool"][z["pool"] >= 0].tolist())
    exposed = np.array([any(int(r) in seen for r in rr) for rr in rel])
    print(
        f"test queries {len(q_rows)}: exposed {int(exposed.sum())}, unexposed {int((~exposed).sum())}"
    )

    def ranks(name: str) -> np.ndarray:
        v = np.load(OUT / f"emb_{name}.npz")["vectors"].astype(np.float32)
        return rt.rank_of_best_relevant(rt.Representation(v, v), q_rows, rel)

    base = ranks("minilm")
    for name in models:
        ft = ranks(name)
        print(f"\n{name}")
        for label, mask in (
            ("all", np.ones(len(q_rows), bool)),
            ("exposed", exposed),
            ("unexposed", ~exposed),
        ):
            print(f" [{label}: {int(mask.sum())} queries]")
            show("zero-shot MiniLM", ev.evaluate(base[mask], weeks[mask], N_BOOT, SEED))
            show("fine-tuned", ev.evaluate(ft[mask], weeks[mask], N_BOOT, SEED))
            d = ev.paired_difference(ft[mask], base[mask], weeks[mask], N_BOOT, SEED)
            show("difference", d)


if __name__ == "__main__":
    main()
