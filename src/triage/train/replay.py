"""Replay a notebook's run record into the local MLflow server.

The notebook wrote `record.json` and `predictions.parquet` (see `triage.nn.record`). Here every
metric is recomputed from the predictions with `triage.eval`; the notebook's own numbers are logged
only under an `nb_` prefix and are cross-checked against the recomputation, never used for
results.md.

A record is refused when:
- its tree was dirty when the notebook ran (the commit would not reproduce the code), unless the
  caller states a reason with `accept_dirty`; the run is then tagged `dirty_override` and keeps
  `git_dirty=true`;
- its dataset md5 is not the one in this checkout's `dvc.lock` (numbers about other data);
- the notebook's best-epoch score and the local recomputation disagree (something is off);
- the same record (same sha256) was already replayed.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import mlflow
from dotenv import load_dotenv

from triage.nn.record import (
    ALL_HEADS,
    RecordError,
    dvc_hashes,
    evaluate_predictions,
    read_run_record,
)
from triage.train.tracking import DEFAULT_URI, flatten

TOLERANCE = 1e-4  # the notebook scores with the same rules; point metrics must agree this closely


def _already_replayed(experiment: str, sha: str) -> str | None:
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        return None
    found = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"tags.record_sha256 = '{sha}'",
        max_results=1,
        output_format="list",
    )
    return str(found[0].info.run_id) if found else None


def replay(
    folder: Path,
    *,
    root: Path = Path("."),
    tracking_uri: str | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    accept_dirty: str | None = None,
) -> dict[str, Any]:
    """Log one MLflow run for the record in `folder`; returns run id, tags, recomputed metrics."""
    record, preds, sha = read_run_record(folder)
    if record["kind"] == "smoke":
        raise RecordError(
            "a smoke run is a check of the pipeline, not a result; it is not replayed"
        )
    # a final run is scored on the test period, a search or check run on a validation fold
    prefix = "test_" if record["kind"] == "final" else "val_"

    dirty = record["git_dirty"] != "false"
    if accept_dirty is not None and not accept_dirty.strip():
        raise RecordError("accept_dirty needs a reason")
    if dirty and accept_dirty is None:
        raise RecordError(
            f"the notebook ran on a dirty tree (git_dirty={record['git_dirty']}); "
            "to record it anyway, state the reason with --accept-dirty"
        )
    local = dvc_hashes(root / "dvc.lock")
    for key in ("dvc_raw_md5", "dvc_processed_md5"):
        if record[key] != local[key]:
            raise RecordError(
                f"{key} differs from this checkout's dvc.lock; pull the matching data"
            )

    heads = record.get("heads", list(ALL_HEADS))  # records from before `heads` had all three
    type_ev, area_ev, flag_ev = evaluate_predictions(
        preds, record["areas"], n_boot=n_boot, seed=seed, heads=heads
    )
    best = record["history"][record["best_epoch"] - 1]
    checks = [("area_macro_f1", area_ev.macro_f1), ("type_macro_f1", type_ev.macro_f1)]
    if flag_ev is not None:
        checks.append(("flags_macro_f1", flag_ev.macro_f1))
    for name, local_value in checks:
        if abs(best[name] - local_value) > TOLERANCE:
            raise RecordError(
                f"{name}: notebook {best[name]:.6f} vs local {local_value:.6f}; "
                "the saved predictions are not those of the best epoch"
            )

    load_dotenv()
    mlflow.set_tracking_uri(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(record["experiment"])
    existing = _already_replayed(record["experiment"], sha)
    if existing:
        raise RecordError(f"this record was already replayed as run {existing}")

    tags = {
        "git_commit": record["git_commit"],
        "git_dirty": record["git_dirty"],
        "dvc_raw_md5": record["dvc_raw_md5"],
        "dvc_processed_md5": record["dvc_processed_md5"],
        "label_mapping_version": str(record["label_mapping_version"]),
        "source": "run_record",
        "record_sha256": sha,
        "kind": record["kind"],
        "model_name": record.get("model_name", ""),
        "gpu": ", ".join(record.get("hardware", {}).get("cuda_devices", [])),
    }
    if dirty and accept_dirty is not None:
        tags["dirty_override"] = accept_dirty.strip()
    metrics = type_ev.to_metrics(f"{prefix}type_") | area_ev.to_metrics(f"{prefix}area_")
    if flag_ev is not None:
        metrics |= flag_ev.to_metrics(f"{prefix}flags_")
    with mlflow.start_run(run_name=record["run_name"]) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(
            flatten(record["params"])
            | {"seed": record["seed"], "best_epoch": record["best_epoch"], "n_val": record["n_val"]}
        )
        mlflow.log_metrics(metrics)
        if record.get("total_seconds") is not None:
            mlflow.log_metric("total_seconds", float(record["total_seconds"]))
        for row in record["history"]:  # the notebook's own per-epoch numbers, kept apart (nb_)
            step = int(row["epoch"])
            mlflow.log_metrics(
                {f"nb_{k}": float(v) for k, v in row.items() if k != "epoch"}, step=step
            )
        mlflow.log_artifact(str(folder / "record.json"))
        mlflow.log_artifact(str(folder / "predictions.parquet"))
        with tempfile.TemporaryDirectory() as tmp:
            for name, ev in (("type", type_ev), ("area", area_ev), ("flags", flag_ev)):
                if ev is None:
                    continue
                path = Path(tmp) / f"per_class_{name}.csv"
                (ev.per_class if name == "type" else ev.per_label).to_csv(path)  # type: ignore[union-attr]
                mlflow.log_artifact(str(path))
        run_id = run.info.run_id
    return {"run_id": run_id, "tags": tags, "metrics": metrics}
