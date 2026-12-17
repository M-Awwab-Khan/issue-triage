"""Register the final ModernBERT (seed 42) in the MLflow model registry as `issue-triage-modernbert`.

Usage: python scripts/phase2/register_model.py <seed-42 run folder>

Logs one run in experiment issue-triage/phase2-final with the serving artifacts (int8 ONNX, a metadata
file with labels, decision rules and the reference temperatures, and the model card), tagged with the
training run it came from, then registers it and sets the alias `candidate`. It never sets a `production`
or `champion` alias: the temperatures in the metadata were fitted on the test period (a measurement, not a
deployable choice), and the latency budget decision is recorded in docs/decisions.md.
Needs the MLflow server at MLFLOW_TRACKING_URI (default http://127.0.0.1:5000).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

NAME = "issue-triage-modernbert"
EXPERIMENT = "issue-triage/phase2-final"
TRAINING_RUN = "7be9145a5f974aa0a0d8ad7ba915fe39"  # f-modernbert-s42, replayed from the run record
INT8 = Path("data/interim/onnx/model_int8.onnx")
CARD = Path("docs/model-cards/issue-triage-modernbert.md")


def main() -> None:
    sys.stdout.reconfigure(
        encoding="utf-8"
    )  # mlflow prints an emoji; the Windows console is cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    a = ap.parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    record = json.loads((a.run / "record.json").read_text())
    cal = next(
        r
        for r in json.loads(Path("data/interim/calibration/report.json").read_text())
        if r["run"] == record["run_name"]
    )
    onnx_report = json.loads(Path("data/interim/onnx/report.json").read_text())
    p = record["params"]
    meta = {
        "base_model": record["model_name"],
        "areas": record["areas"],
        "types": ["bug", "discussion", "documentation", "enhancement"],
        "flags": ["flag_regression", "flag_crash", "flag_usability", "flag_performance"],
        "onnx_inputs": ["input_ids", "attention_mask"],
        "onnx_outputs": ["type", "area", "flags"],
        "encoding": {
            "layout": "[CLS] title [SEP] body [SEP]",
            "max_len": p["max_len"],
            "title_max_tokens": p["title_max_tokens"],
            "body_char_limit": p["body_char_limit"],
            "head_fraction": p["head_fraction"],
            "pooling": p["pooling"],
        },
        "decision": {
            "type": "argmax",
            "area": "probability >= 0.5, plus the top-scored area always",
            "flags": "probability >= 0.5",
        },
        "calibration_reference": {
            "note": "fitted on test-period weeks (a measurement); fit your own on validation "
            "or shadow data before use. Decisions are unchanged by temperature.",
            "type_T": [cal["type"]["T_block0"], cal["type"]["T_block1"]],
            "area_T": [cal["area_pairs"]["T_block0"], cal["area_pairs"]["T_block1"]],
            "flags_T": [cal["flags_pairs"]["T_block0"], cal["flags_pairs"]["T_block1"]],
        },
        "quantization": "onnxruntime dynamic int8, per_channel, reduce_range",
        "training_run_commit": record["git_commit"],
        "dataset_md5": {"raw": record["dvc_raw_md5"], "processed": record["dvc_processed_md5"]},
        "cpu_latency_ms": {k: v for k, v in onnx_report.items() if k.startswith(("int8", "fp32"))},
    }
    client = MlflowClient()
    exp = mlflow.set_experiment(EXPERIMENT)
    with (
        tempfile.TemporaryDirectory() as tmp,
        mlflow.start_run(
            experiment_id=exp.experiment_id, run_name="register-modernbert-s42"
        ) as run,
    ):
        mp = Path(tmp) / "model_meta.json"
        mp.write_text(json.dumps(meta, indent=1))
        mlflow.set_tags(
            {
                "training_run_id": TRAINING_RUN,
                "git_commit": record["git_commit"],
                "kind": "registered-artifact",
            }
        )
        mlflow.log_params(
            {
                "base_model": record["model_name"],
                "seed": record["seed"],
                "total_params": p["total_params"],
                "epochs": p["epochs"],
            }
        )
        mlflow.log_artifact(str(INT8), "model")
        mlflow.log_artifact(str(mp), "model")
        mlflow.log_artifact(str(CARD), "model")
        try:
            client.get_registered_model(NAME)
        except mlflow.exceptions.MlflowException:
            client.create_registered_model(NAME)
        mv = client.create_model_version(NAME, f"runs:/{run.info.run_id}/model", run.info.run_id)
    client.update_model_version(
        NAME,
        mv.version,
        description="ModernBERT-base multi-head (type, 28 areas, 4 flags), int8 ONNX. Test-period area "
        "macro-F1 0.670; CPU p95 868 ms at 4 threads (budget in docs/decisions.md). See the model card.",
    )
    client.set_registered_model_alias(NAME, "candidate", mv.version)
    print(f"registered {NAME} version {mv.version} (alias candidate), run {run.info.run_id}")


if __name__ == "__main__":
    main()
