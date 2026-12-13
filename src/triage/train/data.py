"""Load the cleaned issues for a task, and count what each window contains.

`describe_windows` calls `splits.make_time_split`, so the planning counts are exactly what the
training runs will see (one implementation of the split rules, not two).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from triage.data.mapping import LabelMapping, load_mapping
from triage.data.schemas import load_processed
from triage.train.config import BaselineConfig
from triage.train.splits import make_time_split


def load_task_frame(
    cfg: BaselineConfig, root: Path = Path(".")
) -> tuple[pd.DataFrame, LabelMapping]:
    """Issues with settled labels and exactly one type label (the type task's population)."""
    mapping = load_mapping(root / cfg.dataset.mapping)
    df = load_processed(root / cfg.dataset.processed, mapping)
    df = df[df["labels_settled"] & df["type"].notna()].copy()
    return df.sort_values("created_at").reset_index(drop=True), mapping


def describe_windows(df: pd.DataFrame, cfg: BaselineConfig) -> pd.DataFrame:
    """Rows per (train start, fold) with class counts, plus the final test period.

    The test period is the same for every training start and fold.
    """
    w = cfg.window
    classes = sorted(df["type"].unique())

    def counts(sub: pd.DataFrame) -> dict[str, int]:
        return {"n": len(sub)} | {c: int((sub["type"] == c).sum()) for c in classes}

    rows = []
    for start in w.train_starts:
        split = None
        for fold in w.folds:
            split = make_time_split(
                df,
                train_start=start,
                val_start=fold.val_start,
                val_end=fold.val_end,
                test_start=w.test_start,
                test_end=w.test_end,
            )
            label = f"{fold.val_start}..{fold.val_end}"
            rows.append(
                {"train_start": start, "period": "train", "fold": label} | counts(split.train)
            )
            rows.append({"train_start": start, "period": "val", "fold": label} | counts(split.val))
        if split is not None:
            rows.append({"train_start": start, "period": "test", "fold": "-"} | counts(split.test))
    return pd.DataFrame(rows)
