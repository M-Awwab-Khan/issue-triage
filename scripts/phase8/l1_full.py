"""Phase 8.2 / rule L1 on the full test period, and the same-size offline reference (amendment 8.2).

Input: the final seed-42 run's `predictions.parquet` and `record.json` (truth and raw logits of the
10,727 test-period issues, no text; copied out of the MLflow artifact store of run 7be9145a).

1. L1: the live scoring code (`monitor.scoring`, rows built the way the service stores them: the
   suggested areas, the top area, the predicted type) against the offline recomputation
   (`nn.record.evaluate_predictions`, the function that produced the numbers in results.md).
2. Reference band: the same macro-F1 on every 1-week and every 4-week run of consecutive ISO weeks
   of the test period (about 7 and 28 days), scored with the same offline function. A live window
   of that size is compared with this range, not with the full-period value, because macro-F1 on a
   small window is biased low and spread out.

    python scripts/phase8/l1_full.py --run data/interim/phase2_final_s42 --out eval/reports/l1_full.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.metrics import evaluate
from triage.eval.multilabel import evaluate_multilabel
from triage.monitor.scoring import ScoredIssue, score_area, score_type
from triage.nn.decode import area_prediction
from triage.nn.encode import TYPES
from triage.nn.record import evaluate_predictions

MIN_LABELLED = 30
EPOCH = datetime(2025, 1, 1, tzinfo=UTC)


def stack(p: pd.DataFrame, prefix: str, names: list[str]) -> np.ndarray:
    return p[[f"{prefix}::{n}" for n in names]].to_numpy(dtype=np.float64)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_like_the_service(p: pd.DataFrame, areas: list[str]) -> list[ScoredIssue]:
    pred_area, top = area_prediction(stack(p, "logit_area", areas))
    pred_type = np.asarray(TYPES)[stack(p, "logit_type", TYPES).argmax(axis=1)]
    truth_area = p[[f"area_true::{a}" for a in areas]].to_numpy(dtype=bool)
    rows = []
    for i, (_, r) in enumerate(p.iterrows()):
        has_area = bool(r["area_labeled"])
        rows.append(
            ScoredIssue(
                "godotengine/godot", int(r["issue_number"]), "replay", "seed42", EPOCH,
                str(pred_type[i]), tuple(a for a, on in zip(areas, pred_area[i], strict=True) if on),
                areas[int(top[i])],
                None if pd.isna(r["type_true"]) else str(r["type_true"]),
                tuple(a for a, on in zip(areas, truth_area[i], strict=True) if on) if has_area else (),
            )
        )  # fmt: skip
    return rows


def window_macro(p: pd.DataFrame, areas: list[str]) -> tuple[float | None, float | None, int, int]:
    """Offline macro-F1 (area, type) of one window and the number of labelled issues of each kind."""
    a = p[p["area_labeled"]]
    t = p[p["type_true"].notna()]
    fa = ft = None
    if len(a) >= MIN_LABELLED:
        pred, top = area_prediction(stack(a, "logit_area", areas))
        y = a[[f"area_true::{x}" for x in areas]].to_numpy(dtype=bool)
        fa = evaluate_multilabel(y, pred, top, areas, n_boot=100, seed=0).macro_f1
    if len(t) >= MIN_LABELLED:
        pt = np.asarray(TYPES)[stack(t, "logit_type", TYPES).argmax(axis=1)]
        ft = evaluate(t["type_true"].to_numpy(), pt, TYPES, n_boot=100, seed=0).macro_f1
    return fa, ft, len(a), len(t)


def band(values: list[float]) -> dict[str, float]:
    v = np.asarray(values)
    return {
        "n_windows": int(len(v)), "mean": float(v.mean()), "min": float(v.min()),
        "p2_5": float(np.percentile(v, 2.5)), "median": float(np.median(v)),
        "p97_5": float(np.percentile(v, 97.5)), "max": float(v.max()),
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    record = json.loads((a.run / "record.json").read_text(encoding="utf-8"))
    areas: list[str] = record["areas"]
    p = pd.read_parquet(a.run / "predictions.parquet").sort_values("issue_number")
    p = p.reset_index(drop=True)

    type_ev, area_ev, _ = evaluate_predictions(p, areas, n_boot=100, heads=("type", "area"))
    rows = rows_like_the_service(p, areas)
    live_a, live_t = score_area(rows, areas, n_boot=100), score_type(rows, n_boot=100)
    if live_a is None or live_t is None:
        raise SystemExit("no labelled issues")
    off = {"area_macro_f1": area_ev.macro_f1, "area_micro_f1": area_ev.micro_f1,
           "area_p_at_1": area_ev.p_at_1, "type_macro_f1": type_ev.macro_f1}  # fmt: skip
    live = {"area_macro_f1": live_a.macro_f1, "area_micro_f1": live_a.micro_f1,
            "area_p_at_1": live_a.p_at_1, "type_macro_f1": live_t.macro_f1}  # fmt: skip
    diffs = {k: abs(off[k] - live[k]) for k in off}

    weeks = sorted(p["week"].unique())
    bands: dict[str, dict[str, object]] = {}
    for name, span in (("7d_1week", 1), ("30d_4weeks", 4)):
        fa, ft, na, nt = [], [], [], []
        for i in range(len(weeks) - span + 1):
            w = p[p["week"].isin(weeks[i : i + span])]
            x, y, n1, n2 = window_macro(w, areas)
            if x is not None:
                fa.append(x)
                na.append(n1)
            if y is not None:
                ft.append(y)
                nt.append(n2)
        bands[name] = {
            "area_macro_f1": band(fa), "type_macro_f1": band(ft),
            "median_area_labelled_per_window": float(np.median(na)),
            "median_type_labelled_per_window": float(np.median(nt)),
        }  # fmt: skip
    out = {
        "run": record["run_name"], "git_commit": record["git_commit"], "seed": record["seed"],
        "test_start": record["split"]["test_start"], "n_issues": len(p),
        "area_labelled": live_a.n, "type_labelled": live_t.n,
        "offline_recomputed": off, "live_path": live, "abs_difference": diffs,
        "max_abs_difference": max(diffs.values()), "rule_L1_tolerance": 1e-9,
        "rule_L1_met": max(diffs.values()) <= 1e-9,
        "reference_band_by_window": bands,
        "predictions_sha256": sha(a.run / "predictions.parquet"),
        "record_sha256": sha(a.run / "record.json"),
        "dataset_md5": record["dvc_processed_md5"],
    }  # fmt: skip
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    keys = ("offline_recomputed", "live_path", "max_abs_difference", "rule_L1_met")
    print(json.dumps({k: out[k] for k in keys}, indent=1))
    print(json.dumps(bands, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
