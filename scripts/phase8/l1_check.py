"""Phase 8.2 / rule L1: the live scoring path reproduces the offline scores.

The offline number is the tier-2 `classification` suite: the fp32 ONNX model on 500 seeded
test-period issues, logits decoded with `nn.decode`, scored by `evaluate_multilabel` / `evaluate`.
The live path is what the service does: `LabelModel.predict` (one issue at a time, the serving
function), the stored-result format (`areas_suggested`, top area, type label), then
`monitor.scoring`. Truth in both is the dataset's own targets, so this isolates the scoring and
the serving path; it does not test the GitHub label reconstruction (tests/test_monitor.py does).

    python scripts/phase8/l1_check.py --out eval/reports/l1_check.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from triage.evalsys.suites_tier2 import SEED, classification
from triage.mcp_server.labels import LabelModel
from triage.monitor.scoring import ScoredIssue, pred_from_result, score_area, score_type
from triage.nn.config import load_nn_config
from triage.nn.encode import area_names, final_frames, load_multitask_frame


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 (a file fingerprint)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    offline = classification()
    cfg = load_nn_config(Path("configs/nn_data.yaml"))
    df = load_multitask_frame(cfg)
    areas = area_names(df)
    _, test = final_frames(df, cfg)
    sample = test.sample(n=500, random_state=SEED).reset_index(drop=True)
    model = LabelModel()
    rows = []
    for i, r in sample.iterrows():
        res = model.predict(str(r["title"]), str(r["body"] if r["body"] == r["body"] else ""))
        ptype, pareas, top = pred_from_result(res)
        true_areas = tuple(a_ for a_ in r["areas"]) if r["areas"] is not None else ()
        ttype = r["type"] if isinstance(r["type"], str) else None
        rows.append(
            ScoredIssue(
                "godotengine/godot",
                int(r["issue_number"]),
                "replay",
                "fp32",
                r["created_at"].to_pydatetime(),
                ptype,
                pareas,
                top,
                ttype,
                true_areas,
            )  # fmt: skip
        )
        if (i + 1) % 100 == 0:
            print("served path:", i + 1, flush=True)
    ar = score_area(rows, areas, n_boot=100, seed=SEED)
    ty = score_type(rows, n_boot=100, seed=SEED)
    if ar is None or ty is None:
        raise SystemExit("no labelled issues in the sample")
    live = {
        "area_precision_at_1": ar.p_at_1,
        "area_micro_f1": ar.micro_f1,
        "area_macro_f1": ar.macro_f1,
        "type_macro_f1": ty.macro_f1,
    }
    diffs = {k: abs(live[k] - offline.metrics[k]) for k in live}
    out = {
        "n_issues": len(rows),
        "area_labelled": ar.n,
        "type_labelled": ty.n,
        "offline_suite": offline.metrics,
        "live_path": live,
        "abs_difference": diffs,
        "max_abs_difference": max(diffs.values()),
        "rule_L1_tolerance": 1e-9,
        "rule_L1_met": max(diffs.values()) <= 1e-9,
        "model_file": str(model.path.name),
        "model_md5": md5(model.path),
        "dataset_md5": md5(Path("data/processed/issues.parquet")),
    }
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: out[k]
                for k in ("offline_suite", "live_path", "max_abs_difference", "rule_L1_met")
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
