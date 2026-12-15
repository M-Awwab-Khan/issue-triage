"""MLflow tracking helpers: every run records the code version and the dataset version.

PLAN.md rule: a result that cannot be reproduced from a commit plus a data hash does not go in
results.md. So each run is tagged with the git commit (and whether the tree was dirty) and the DVC
md5 of the raw and processed datasets, read from dvc.lock.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow
import yaml
from dotenv import load_dotenv

from triage.train.config import AreaConfig, BaselineConfig, FlagsConfig

DEFAULT_URI = "http://127.0.0.1:5000"


def git_info(root: Path = Path(".")) -> dict[str, str]:
    """Current commit and whether the working tree has uncommitted changes."""

    def run(*args: str) -> str:
        return subprocess.run(  # noqa: S603  (fixed git arguments, no user input)
            ["git", *args],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        return {
            "git_commit": run("rev-parse", "HEAD"),
            "git_dirty": str(bool(run("status", "--porcelain"))).lower(),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}


def dvc_hashes(lock_path: Path) -> dict[str, str]:
    """md5 of the raw export and the processed Parquet, from dvc.lock."""
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    stages = lock["stages"]
    raw = next(
        o["md5"] for o in stages["export_raw"]["outs"] if o["path"] == "data/raw/issues.parquet"
    )
    proc = next(
        o["md5"] for o in stages["clean"]["outs"] if o["path"] == "data/processed/issues.parquet"
    )
    return {"dvc_raw_md5": raw, "dvc_processed_md5": proc}


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested dict to dotted keys, the form MLflow params use."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


@contextmanager
def tracked_run(
    cfg: BaselineConfig | AreaConfig | FlagsConfig,
    *,
    run_name: str,
    extra_params: dict[str, Any] | None = None,
    mapping_version: int | None = None,
    root: Path = Path("."),
    tracking_uri: str | None = None,
) -> Iterator[mlflow.ActiveRun]:
    """Open an MLflow run with the config as params and code/data versions as tags."""
    load_dotenv()
    mlflow.set_tracking_uri(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(cfg.experiment)
    tags = git_info(root) | dvc_hashes(root / cfg.dataset.lock)
    if mapping_version is not None:
        tags["label_mapping_version"] = str(mapping_version)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(flatten(cfg.model_dump(mode="json")) | (extra_params or {}))
        mlflow.log_dict(cfg.model_dump(mode="json"), "config.json")
        yield run
