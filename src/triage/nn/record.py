"""Run records: what a notebook on Kaggle or Colab hands back, and how it is read and checked.

A notebook never talks to MLflow (docs/decisions.md, "Phase 2 tracking"). At the end of a run it
writes two files into one folder:

- `record.json`: run name, experiment, params, per-epoch history, the git commit the notebook ran
  at, the dataset md5 from `dvc.lock`, the seed, timings and the GPU.
- `predictions.parquet`: one row per validation issue: issue number, week, the labels (truth) and
  the raw logits of the three heads. No issue text, no usernames.

`triage.train.replay` reads such a folder on the laptop, recomputes every metric from the
predictions and logs one MLflow run. This module has no MLflow, so a notebook can import it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from triage.eval.metrics import Evaluation, evaluate
from triage.eval.multilabel import MultiLabelEvaluation, evaluate_multilabel
from triage.nn.decode import area_prediction, flag_prediction
from triage.nn.encode import FLAGS, TYPES, EncodedSet

SCHEMA_VERSION = 1
ALL_HEADS = ("type", "area", "flags")
RECORD_FILE = "record.json"
PREDICTIONS_FILE = "predictions.parquet"
SECRET_NAMES = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ACCOUNT_ID", "GITHUB_TOKEN")
REQUIRED_KEYS = (
    "schema_version",
    "run_name",
    "experiment",
    "kind",
    "params",
    "history",
    "best_epoch",
    "git_commit",
    "git_dirty",
    "dvc_raw_md5",
    "dvc_processed_md5",
    "label_mapping_version",
    "seed",
    "areas",
    "n_val",
)


class RecordError(ValueError):
    """The record is missing something, is inconsistent, or must not be written."""


# --- versions of code and data ------------------------------------------------------------------


def _git(root: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603  (fixed git arguments, no user input)
        ["git", *args],  # noqa: S607
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def git_info(root: Path = Path(".")) -> dict[str, str]:
    """Commit and whether the tree has uncommitted changes (same meaning as the Phase 1 tags)."""
    try:
        return {
            "git_commit": _git(root, "rev-parse", "HEAD"),
            "git_dirty": str(bool(_git(root, "status", "--porcelain"))).lower(),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}


def git_changes(root: Path = Path("."), limit: int = 50) -> list[str]:
    """Status lines (`?? path`, ` M path`) behind a dirty flag, so a dirty run can be explained."""
    try:
        lines = _git(root, "status", "--porcelain").splitlines()
    except (OSError, subprocess.CalledProcessError):
        return []
    return lines[:limit]


def dvc_hashes(lock_path: Path) -> dict[str, str]:
    """md5 of the raw export and of the cleaned Parquet, from dvc.lock."""
    stages = yaml.safe_load(lock_path.read_text(encoding="utf-8"))["stages"]
    raw = next(
        o["md5"] for o in stages["export_raw"]["outs"] if o["path"] == "data/raw/issues.parquet"
    )
    proc = next(
        o["md5"] for o in stages["clean"]["outs"] if o["path"] == "data/processed/issues.parquet"
    )
    return {"dvc_raw_md5": raw, "dvc_processed_md5": proc}


def label_mapping_version(path: Path) -> int:
    return int(yaml.safe_load(path.read_text(encoding="utf-8"))["version"])


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        import transformers

        info["torch"] = torch.__version__
        info["transformers"] = transformers.__version__
        info["cuda_devices"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
        info["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    except ImportError:
        pass
    return info


# --- writing ------------------------------------------------------------------------------------


def build_record(
    *,
    run_name: str,
    experiment: str,
    kind: str,
    model_name: str,
    params: dict[str, Any],
    history: list[dict[str, float]],
    best_epoch: int,
    stopped_early: bool,
    seed: int,
    areas: list[str],
    n_train: dict[str, int],
    n_val: int,
    split: dict[str, str],
    heads: Sequence[str] = ALL_HEADS,
    root: Path = Path("."),
    lock_path: Path = Path("dvc.lock"),
    mapping_path: Path = Path("configs/label_mapping.yaml"),
    started_at: float | None = None,
) -> dict[str, Any]:
    """The JSON-serialisable record. `kind` says what the run is for: search, check or final."""
    return {
        "schema_version": SCHEMA_VERSION,
        "run_name": run_name,
        "experiment": experiment,
        "kind": kind,
        "model_name": model_name,
        "params": params,
        "history": history,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "seed": seed,
        "areas": areas,
        "n_train": n_train,
        "n_val": n_val,
        "split": split,
        "heads": list(heads),
        "total_seconds": None if started_at is None else round(time.time() - started_at, 1),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hardware_info(),
        **git_info(root),
        "git_changes": git_changes(root),
        **dvc_hashes(root / lock_path),
        "label_mapping_version": label_mapping_version(root / mapping_path),
    }


def predictions_frame(data: EncodedSet, logits: dict[str, np.ndarray]) -> pd.DataFrame:
    """Truth and raw logits for every row of `data`. Row order = the order of `data`."""
    n = len(data)
    for key, width in (("type", len(TYPES)), ("area", len(data.areas)), ("flags", len(FLAGS))):
        if logits[key].shape != (n, width):
            raise RecordError(f"{key} logits have shape {logits[key].shape}, expected {(n, width)}")
    cols: dict[str, Any] = {
        "issue_number": data.issue_numbers.astype(np.int64),
        "week": data.groups,
        "type_true": [
            TYPES[i] if m else None for i, m in zip(data.type_label, data.type_mask, strict=True)
        ],
        "area_labeled": data.area_mask,
    }
    for j, a in enumerate(data.areas):
        cols[f"area_true::{a}"] = data.area_labels[:, j] > 0.5
    for j, f in enumerate(FLAGS):
        cols[f"flag_true::{f}"] = data.flag_labels[:, j] > 0.5
    for j, t in enumerate(TYPES):
        cols[f"logit_type::{t}"] = logits["type"][:, j]
    for j, a in enumerate(data.areas):
        cols[f"logit_area::{a}"] = logits["area"][:, j]
    for j, f in enumerate(FLAGS):
        cols[f"logit_flag::{f}"] = logits["flags"][:, j]
    return pd.DataFrame(cols)


def ensure_no_secrets(text: str, environ: dict[str, str] | None = None) -> None:
    """Refuse to write a record that contains the value of a known secret."""
    env = os.environ if environ is None else environ
    for name in SECRET_NAMES:
        value = env.get(name)
        if value and len(value) >= 6 and value in text:
            raise RecordError(f"the record contains the value of {name}; not written")


def write_run_record(
    out_dir: Path, record: dict[str, Any], data: EncodedSet, logits: dict[str, np.ndarray]
) -> Path:
    """Write record.json and predictions.parquet into `out_dir` (created). Returns the folder."""
    if record["n_val"] != len(data):
        raise RecordError(f"n_val is {record['n_val']} but the data has {len(data)} rows")
    if record["areas"] != list(data.areas):
        raise RecordError("the record's area list differs from the data's")
    missing = [k for k in REQUIRED_KEYS if k not in record]
    if missing:
        raise RecordError(f"record is missing {missing}")
    text = json.dumps(record, indent=2, sort_keys=True)
    ensure_no_secrets(text)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / RECORD_FILE).write_text(text + "\n", encoding="utf-8")
    predictions_frame(data, logits).to_parquet(out_dir / PREDICTIONS_FILE, index=False)
    return out_dir


# --- reading and evaluating ---------------------------------------------------------------------


def read_run_record(folder: Path) -> tuple[dict[str, Any], pd.DataFrame, str]:
    """(record, predictions, sha256 of record.json), checked for completeness and consistency."""
    raw = (folder / RECORD_FILE).read_bytes()
    record = json.loads(raw)
    if record.get("schema_version") != SCHEMA_VERSION:
        raise RecordError(f"unsupported schema_version {record.get('schema_version')!r}")
    missing = [k for k in REQUIRED_KEYS if k not in record]
    if missing:
        raise RecordError(f"record is missing {missing}")
    preds = pd.read_parquet(folder / PREDICTIONS_FILE)
    if len(preds) != record["n_val"]:
        raise RecordError(f"{len(preds)} prediction rows but n_val is {record['n_val']}")
    if preds["issue_number"].duplicated().any():
        raise RecordError("duplicate issue numbers in the predictions")
    return record, preds, hashlib.sha256(raw).hexdigest()


def _stack(preds: pd.DataFrame, prefix: str, names: list[str] | tuple[str, ...]) -> np.ndarray:
    return preds[[f"{prefix}::{n}" for n in names]].to_numpy(dtype=np.float64)


def evaluate_predictions(
    preds: pd.DataFrame,
    areas: list[str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    heads: Sequence[str] = ALL_HEADS,
) -> tuple[Evaluation, MultiLabelEvaluation, MultiLabelEvaluation | None]:
    """Recompute the type, area and flag evaluations from saved logits (week bootstrap).

    type: rows with a type label; area: rows with an area label; flags: all rows. The decision rules
    are the ones used during training (`triage.nn.decode`). A model that has no flags head (`heads`
    without "flags", its flag logits are NaN) gets None in place of the flag evaluation.
    """
    t = preds[preds["type_true"].notna()]
    pred_type = [TYPES[i] for i in _stack(t, "logit_type", TYPES).argmax(axis=1)]
    type_ev = evaluate(
        t["type_true"].to_numpy(), pred_type, TYPES, groups=t["week"].to_numpy(),
        n_boot=n_boot, seed=seed,
    )  # fmt: skip

    a = preds[preds["area_labeled"]]
    pred_area, top = area_prediction(_stack(a, "logit_area", areas))
    y_area = a[[f"area_true::{x}" for x in areas]].to_numpy(dtype=bool)
    area_ev = evaluate_multilabel(
        y_area, pred_area, top, areas, groups=a["week"].to_numpy(), n_boot=n_boot, seed=seed
    )

    if "flags" not in heads:
        return type_ev, area_ev, None
    pred_flag, top_f = flag_prediction(_stack(preds, "logit_flag", FLAGS))
    y_flag = preds[[f"flag_true::{f}" for f in FLAGS]].to_numpy(dtype=bool)
    flag_ev = evaluate_multilabel(
        y_flag, pred_flag, top_f, FLAGS, groups=preds["week"].to_numpy(), n_boot=n_boot, seed=seed
    )
    return type_ev, area_ev, flag_ev
