"""Phase 1 baseline training entry point (scaffold).

Flow per training-window start: load -> split (YOU write `splits.make_time_split`) -> fit ->
evaluate -> log to MLflow. Only the first two steps exist so far; fitting and evaluation are the
Phase 1 work (trivial baselines, TF-IDF + logistic regression, LightGBM), written step by step.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from triage.train.config import load_config
from triage.train.data import describe_windows, load_task_frame
from triage.train.splits import make_time_split
from triage.train.tracking import tracked_run


def dry_run(config_path: Path) -> pd.DataFrame:
    """Class counts per window for the configured ablation. Reads data, logs nothing."""
    cfg = load_config(config_path)
    df, _ = load_task_frame(cfg)
    return describe_windows(df, cfg)


def run(config_path: Path) -> None:
    """One run per (training start, fold). The test period is NOT touched here: it is scored once,
    for the chosen configuration, after model selection on the folds."""
    cfg = load_config(config_path)
    df, mapping = load_task_frame(cfg)
    w = cfg.window
    for start in w.train_starts:
        for fold in w.folds:
            split = make_time_split(
                df,
                train_start=start,
                val_start=fold.val_start,
                val_end=fold.val_end,
                test_start=w.test_start,
                test_end=w.test_end,
            )
            with tracked_run(
                cfg,
                run_name=f"train-from-{start}-fold-{fold.val_start}",
                extra_params={
                    "train_start": str(start),
                    "fold_val_start": str(fold.val_start),
                    "n_train": len(split.train),
                },
                mapping_version=mapping.version,
            ):
                # Next Phase 1 steps: fit the baselines on split.train, evaluate on split.val, log
                # metrics and the confusion matrix.
                raise NotImplementedError("fit and evaluate are the next Phase 1 steps")
