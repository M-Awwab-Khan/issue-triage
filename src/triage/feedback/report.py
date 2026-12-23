"""Phase 8.5 rule F3: the blind rating, reported.

    python -m triage.feedback.report            (needs DATABASE_URL)

Three comparisons on the same rated issues (skipped ones left out): owner against the maintainers'
labels at the 3-day cutoff, owner against the model, model against the maintainers (a check that
this sample behaves like the replay). For each: type accuracy (issues where both sides have a
type), and for areas the exact-set match rate, the mean Jaccard overlap and the micro-F1 over
(issue, area) pairs; 95% bootstrap intervals over issues (1,000 resamples, seed 42).
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import psycopg
from dotenv import load_dotenv

N_BOOT, SEED = 1000, 42


def _metrics(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    typed = [r for r in rows if r["a_type"] and r["b_type"]]
    out: dict[str, float] = {}
    if typed:
        out["type_accuracy"] = float(np.mean([r["a_type"] == r["b_type"] for r in typed]))
    a = [set(r["a_areas"]) for r in rows]
    b = [set(r["b_areas"]) for r in rows]
    out["area_exact_set"] = float(np.mean([x == y for x, y in zip(a, b, strict=True)]))
    out["area_jaccard"] = float(
        np.mean([len(x & y) / len(x | y) if x | y else 1.0 for x, y in zip(a, b, strict=True)])
    )
    tp = sum(len(x & y) for x, y in zip(a, b, strict=True))
    fp = sum(len(y - x) for x, y in zip(a, b, strict=True))
    fn = sum(len(x - y) for x, y in zip(a, b, strict=True))
    out["area_micro_f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    return out


def compare(
    rows: Sequence[dict[str, Any]], n_boot: int = N_BOOT, seed: int = SEED
) -> dict[str, Any]:
    """Point values and bootstrap 95% intervals (over issues) for one pair of labellers."""
    point = _metrics(rows)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, len(rows), len(rows))
        for k, v in _metrics([rows[i] for i in idx]).items():
            if k in draws:
                draws[k].append(v)
    return {
        "n": len(rows),
        **{
            k: {"value": point[k], "low": float(np.quantile(d, 0.025)),
                "high": float(np.quantile(d, 0.975))}
            for k, d in draws.items() if d
        },
    }  # fmt: skip


def pairs(conn: psycopg.Connection[Any], repo: str) -> dict[str, list[dict[str, Any]]]:
    rows = conn.execute(
        "SELECT b.rated_type, b.rated_areas, s.pred_type, s.pred_areas, s.true_type, s.true_areas "
        "FROM blind_rating b JOIN live_scores s ON s.repo = b.repo AND s.issue_number = "
        "b.issue_number AND s.source = 'replay' WHERE b.repo = %s AND NOT b.skipped",
        (repo,),
    ).fetchall()
    own = [(r[0], list(r[1])) for r in rows]
    model = [(r[2], list(r[3])) for r in rows]
    maint = [(r[4], list(r[5])) for r in rows]

    def mk(a: list[Any], b: list[Any]) -> list[dict[str, Any]]:
        return [{"a_type": x[0], "a_areas": x[1], "b_type": y[0], "b_areas": y[1]}
                for x, y in zip(a, b, strict=True)]  # fmt: skip

    return {"owner_vs_maintainers": mk(own, maint), "owner_vs_model": mk(own, model),
            "model_vs_maintainers": mk(model, maint)}  # fmt: skip


def main() -> int:
    load_dotenv()
    repo = os.environ.get("REPORT_REPO", "godotengine/godot")
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        data = pairs(conn, repo)
    out = {k: compare(v) for k, v in data.items() if v}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
