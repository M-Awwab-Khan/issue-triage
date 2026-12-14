"""Time-based train / validation / test split.

The contract, and the reasoning behind each rule (enforced by tests/test_splits_contract.py):

1. Time order. Every training issue is created before every validation issue, which is created
   before every test issue. Never a random split: random splits leak future vocabulary and
   overstate accuracy, because a model sees tomorrow's issues while training.
2. Half-open periods. Train: created_at >= train_start. Val: [val_start, val_end). Test:
   [test_start, test_end) with test_end optional. An issue created exactly at a boundary belongs to
   the later period, so no instant belongs to two periods.
3. Purge gap (embargo). An issue's label is read `ground_truth_days` after creation (`cutoff_at`).
   Keep a training issue only if `cutoff_at <= val_start`; otherwise its label was set during the
   validation period and we could not have had it when predicting on validation. The same rule
   applies between validation and test (`cutoff_at <= test_start`). Features are fine either way,
   since they exist at creation; it is the LABEL that arrives later.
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

REQUIRED_COLUMNS = ("issue_number", "created_at", "cutoff_at")


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def to_utc(d: date) -> pd.Timestamp:
    """A calendar date as midnight UTC, the timezone `created_at` is stored in."""
    return pd.Timestamp(d, tz="UTC")


def _check(
    df: pd.DataFrame,
    train_start: date,
    val_start: date,
    val_end: date,
    test_start: date,
    test_end: date | None,
) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"frame is missing required columns: {missing}")
    if not train_start < val_start < val_end <= test_start:
        raise ValueError(
            "need train_start < val_start < val_end <= test_start, got "
            f"{train_start}, {val_start}, {val_end}, {test_start}"
        )
    if test_end is not None and test_end <= test_start:
        raise ValueError(f"test_end {test_end} must be after test_start {test_start}")


def _ordered(part: pd.DataFrame) -> pd.DataFrame:
    """Canonical row order, so the output does not depend on the input's row order."""
    return part.sort_values(["created_at", "issue_number"]).reset_index(drop=True)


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
    _check(df, train_start, val_start, val_end, test_start, test_end)
    created, cutoff = df["created_at"], df["cutoff_at"]

    # Rule 3: a training label must exist by the time validation starts.
    in_train = (created >= to_utc(train_start)) & (cutoff <= to_utc(val_start))
    # Rules 1-2: [val_start, val_end); rule 3 again: its labels must exist by test_start.
    in_val = (created >= to_utc(val_start)) & (created < to_utc(val_end))
    in_val &= cutoff <= to_utc(test_start)
    # Rule 2: [test_start, test_end), or open-ended when test_end is None.
    in_test = created >= to_utc(test_start)
    if test_end is not None:
        in_test &= created < to_utc(test_end)

    # Boolean indexing copies, so `df` is never modified. Rule 4: canonical order.
    return TimeSplit(
        train=_ordered(df[in_train]),
        val=_ordered(df[in_val]),
        test=_ordered(df[in_test]),
    )


def make_final_split(
    df: pd.DataFrame,
    *,
    train_start: date,
    test_start: date,
    test_end: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) for the one-time final scoring: train on everything before the test period.

    The validation folds exist to choose settings; once the settings are fixed, the final model
    uses all the labelled history, so the training set is every issue created in
    [train_start, test_start) whose label had arrived by test_start (the same purge rule as
    `make_time_split`, rule 3). The test set is [test_start, test_end), exactly as there. Nothing
    here reads tuning results; the caller must have fixed every setting beforehand.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"frame is missing required columns: {missing}")
    if not train_start < test_start:
        raise ValueError(f"need train_start < test_start, got {train_start}, {test_start}")
    if test_end is not None and test_end <= test_start:
        raise ValueError(f"test_end {test_end} must be after test_start {test_start}")
    created, cutoff = df["created_at"], df["cutoff_at"]
    in_train = (created >= to_utc(train_start)) & (created < to_utc(test_start))
    in_train &= cutoff <= to_utc(test_start)
    in_test = created >= to_utc(test_start)
    if test_end is not None:
        in_test &= created < to_utc(test_end)
    return _ordered(df[in_train]), _ordered(df[in_test])
