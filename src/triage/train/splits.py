"""Time-based train / validation / test split. YOU implement `make_time_split`.

Why this file is left for you: the split is the core of the evaluation design, and you should be
able to defend every line of it in an interview (PLAN.md, "How we work"). The contract below is
enforced by tests/test_splits_contract.py, which are marked `xfail(strict=True)` until the function
exists: once you implement it they will start passing, strict xfail will then FAIL the run, and
that is your cue to delete the xfail marker.

The contract, and the reasoning to be able to explain:

1. Time order. Every training issue is created before every validation issue, which is created
   before every test issue. Never a random split: random splits leak future vocabulary.
2. Half-open periods. Train: created_at >= train_start. Val: [val_start, val_end). Test:
   [test_start, test_end) with test_end optional. An issue created exactly at a boundary belongs to
   the later period.
3. Purge gap (embargo). A training issue's label is read `ground_truth_days` after creation
   (`cutoff_at`). Keep it only if `cutoff_at <= val_start`, otherwise its label was set during the
   validation period and you could not have had it when predicting on validation. Same rule between
   validation and test (`cutoff_at <= test_start`).
4. Disjoint, deterministic, order-independent. No issue appears twice; shuffling the input rows
   gives the same output; the same input always gives the same output.
5. Bad configuration fails loudly (ValueError) instead of returning a silently empty split.

Inputs are the frame from `triage.train.data.load_task_frame` (columns include `issue_number`,
`created_at`, `cutoff_at`, `type`), already filtered to settled labels and exactly one type.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def make_time_split(
    df: pd.DataFrame,
    *,
    train_start: date,
    val_start: date,
    val_end: date,
    test_start: date,
    test_end: date | None = None,
) -> TimeSplit:
    """Split `df` by creation time following the contract in the module docstring."""
    raise NotImplementedError("Implement make_time_split (see the contract in this module)")
