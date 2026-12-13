"""Load the cleaned issues for a task, and count what each window would contain.

`describe_windows` is for PLANNING ONLY: it gives class counts per training window so the window
and test period can be chosen with eyes open. The actual split is `splits.make_time_split`.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from triage.data.mapping import LabelMapping, load_mapping
from triage.data.schemas import load_processed
from triage.train.config import BaselineConfig


def ts(d: date) -> pd.Timestamp:
    return pd.Timestamp(d, tz="UTC")


def load_task_frame(
    cfg: BaselineConfig, root: Path = Path(".")
) -> tuple[pd.DataFrame, LabelMapping]:
    """Issues with settled labels and exactly one type label (the type task's population)."""
    mapping = load_mapping(root / cfg.dataset.mapping)
    df = load_processed(root / cfg.dataset.processed, mapping)
    df = df[df["labels_settled"] & df["type"].notna()].copy()
    return df.sort_values("created_at").reset_index(drop=True), mapping


def describe_windows(df: pd.DataFrame, cfg: BaselineConfig) -> pd.DataFrame:
    """Rows per (train start, period) with the class counts, applying the purge gap.

    A training issue counts only if its label cutoff (creation + ground-truth window) falls on or
    before the validation start, so no training label was set during the validation period.
    """
    w = cfg.window
    val_a, val_b, test_a = ts(w.val_start), ts(w.val_end), ts(w.test_start)
    test_b = ts(w.test_end) if w.test_end else None
    classes = sorted(df["type"].unique())
    rows = []
    for start in w.train_starts:
        masks = {
            "train": (df["created_at"] >= ts(start)) & (df["cutoff_at"] <= val_a),
            "val": (df["created_at"] >= val_a) & (df["created_at"] < val_b),
            "test": (df["created_at"] >= test_a)
            & ((df["created_at"] < test_b) if test_b else True),
        }
        for period, m in masks.items():
            sub = df[m]
            rows.append(
                {"train_start": start, "period": period, "n": len(sub)}
                | {c: int((sub["type"] == c).sum()) for c in classes}
            )
    return pd.DataFrame(rows)
