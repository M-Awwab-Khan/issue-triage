"""The contract `splits.make_time_split` must satisfy (see the module docstring there)."""

from datetime import date
from typing import Any

import pandas as pd
import pytest

from triage.train.splits import make_time_split

DAYS = 3  # ground-truth window used to compute cutoff_at
BOUNDS: dict[str, Any] = {
    "train_start": date(2024, 1, 1),
    "val_start": date(2025, 1, 1),
    "val_end": date(2025, 4, 1),
    "test_start": date(2025, 4, 1),
    "test_end": date(2025, 7, 1),
}


def frame(start: str = "2023-06-01", end: str = "2025-09-01") -> pd.DataFrame:
    created = pd.date_range(start, end, freq="12h", tz="UTC")
    return pd.DataFrame(
        {
            "issue_number": range(1, len(created) + 1),
            "created_at": created,
            "cutoff_at": created + pd.Timedelta(days=DAYS),
            "type": ["bug"] * len(created),
        }
    )


def ts(d: date) -> pd.Timestamp:
    return pd.Timestamp(d, tz="UTC")


def test_time_order_and_period_membership() -> None:
    s = make_time_split(frame(), **BOUNDS)
    assert s.train["created_at"].min() >= ts(BOUNDS["train_start"])
    assert (
        s.val["created_at"]
        .between(ts(BOUNDS["val_start"]), ts(BOUNDS["val_end"]), inclusive="left")
        .all()
    )
    assert (
        s.test["created_at"]
        .between(ts(BOUNDS["test_start"]), ts(BOUNDS["test_end"]), inclusive="left")
        .all()
    )
    assert s.train["created_at"].max() < s.val["created_at"].min()
    assert s.val["created_at"].max() < s.test["created_at"].min()


def test_purge_gap_no_label_set_during_the_next_period() -> None:
    s = make_time_split(frame(), **BOUNDS)
    assert (s.train["cutoff_at"] <= ts(BOUNDS["val_start"])).all()
    assert (s.val["cutoff_at"] <= ts(BOUNDS["test_start"])).all()


def test_boundary_issue_belongs_to_the_later_period() -> None:
    df = frame()
    boundary = df.loc[df["created_at"] == ts(BOUNDS["val_start"])]
    assert len(boundary) == 1
    s = make_time_split(df, **BOUNDS)
    assert boundary["issue_number"].iloc[0] in set(s.val["issue_number"])
    assert boundary["issue_number"].iloc[0] not in set(s.train["issue_number"])


def test_periods_are_disjoint_and_nothing_is_duplicated() -> None:
    s = make_time_split(frame(), **BOUNDS)
    ids = [*s.train["issue_number"], *s.val["issue_number"], *s.test["issue_number"]]
    assert len(ids) == len(set(ids))


def test_input_row_order_does_not_matter() -> None:
    df = frame()
    a = make_time_split(df, **BOUNDS)
    b = make_time_split(df.sample(frac=1.0, random_state=0), **BOUNDS)
    for part in ("train", "val", "test"):
        assert sorted(getattr(a, part)["issue_number"]) == sorted(getattr(b, part)["issue_number"])


def test_same_input_same_output() -> None:
    df = frame()
    a = make_time_split(df, **BOUNDS)
    b = make_time_split(df, **BOUNDS)
    assert a.train["issue_number"].tolist() == b.train["issue_number"].tolist()


def test_open_ended_test_period_includes_the_latest_issues() -> None:
    s = make_time_split(frame(), **{**BOUNDS, "test_end": None})
    assert s.test["created_at"].max() == frame()["created_at"].max()


def test_input_is_not_modified() -> None:
    df = frame()
    before = df.copy()
    make_time_split(df, **BOUNDS)
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize(
    "bad",
    [
        {"val_start": date(2023, 1, 1)},  # validation before training starts
        {"val_end": date(2024, 12, 1)},  # validation ends before it starts
        {"test_start": date(2025, 2, 1)},  # test overlaps validation
        {"test_end": date(2025, 3, 1)},  # test ends before it starts
    ],
)
def test_misordered_periods_fail_loudly(bad: dict[str, date]) -> None:
    with pytest.raises(ValueError):
        make_time_split(frame(), **{**BOUNDS, **bad})


def test_purge_boundary_is_inclusive_to_the_minute() -> None:
    """cutoff == val_start is kept (<=); one minute later is purged."""
    val_start = ts(BOUNDS["val_start"])
    created = [
        val_start - pd.Timedelta(days=DAYS),
        val_start - pd.Timedelta(days=DAYS) + pd.Timedelta(minutes=1),
    ]
    df = pd.DataFrame(
        {
            "issue_number": [1, 2],
            "created_at": created,
            "cutoff_at": [c + pd.Timedelta(days=DAYS) for c in created],
            "type": ["bug", "bug"],
        }
    )
    s = make_time_split(df, **BOUNDS)
    assert s.train["issue_number"].tolist() == [1]


def test_missing_columns_fail_loudly() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        make_time_split(frame().drop(columns=["cutoff_at"]), **BOUNDS)


def test_invariants_hold_on_random_data() -> None:
    """Randomised check of the contract: irregular timestamps, many seeds."""
    import numpy as np

    for seed in range(20):
        rng = np.random.default_rng(seed)
        offsets = rng.integers(0, 3 * 365 * 24 * 60, size=500)  # minutes over three years
        created = pd.Timestamp("2023-01-01", tz="UTC") + pd.to_timedelta(offsets, unit="m")
        df = pd.DataFrame(
            {
                "issue_number": rng.permutation(500) + 1,
                "created_at": created,
                "cutoff_at": created + pd.Timedelta(days=DAYS),
                "type": "bug",
            }
        )
        s = make_time_split(df, **BOUNDS)
        ids = [*s.train["issue_number"], *s.val["issue_number"], *s.test["issue_number"]]
        assert len(ids) == len(set(ids))
        for part in (s.train, s.val, s.test):
            assert part["created_at"].is_monotonic_increasing
        if len(s.train) and len(s.val):
            assert s.train["created_at"].max() < s.val["created_at"].min()
            assert (s.train["cutoff_at"] <= ts(BOUNDS["val_start"])).all()
        if len(s.val) and len(s.test):
            assert s.val["created_at"].max() < s.test["created_at"].min()
            assert (s.val["cutoff_at"] <= ts(BOUNDS["test_start"])).all()


# --- make_final_split: train on everything before the test period -------------------------------


def test_final_split_uses_all_history_and_purges_late_labels() -> None:
    from triage.train.splits import make_final_split

    df = frame()
    train, test = make_final_split(
        df, train_start=BOUNDS["train_start"], test_start=BOUNDS["test_start"]
    )
    assert train["created_at"].min() >= ts(BOUNDS["train_start"])
    assert train["created_at"].max() < ts(BOUNDS["test_start"])
    assert train["cutoff_at"].max() <= ts(
        BOUNDS["test_start"]
    )  # no label that arrives after test_start
    assert test["created_at"].min() >= ts(BOUNDS["test_start"])
    # it keeps the validation months the folds would have held out: more history than a fold's train
    fold_train = make_time_split(df, **BOUNDS).train
    assert len(train) > len(fold_train)
    # the purge drops exactly the issues created in the last DAYS days before test_start
    expected = df[
        (df["created_at"] >= ts(BOUNDS["train_start"]))
        & (df["created_at"] < ts(BOUNDS["test_start"]))
        & (df["cutoff_at"] <= ts(BOUNDS["test_start"]))
    ]
    assert len(train) == len(expected)
    assert set(train["issue_number"]).isdisjoint(test["issue_number"])


def test_final_split_test_period_matches_make_time_split() -> None:
    from triage.train.splits import make_final_split

    df = frame()
    _, test = make_final_split(
        df,
        train_start=BOUNDS["train_start"],
        test_start=BOUNDS["test_start"],
        test_end=BOUNDS["test_end"],
    )
    pd.testing.assert_frame_equal(test, make_time_split(df, **BOUNDS).test)


def test_final_split_is_order_independent_and_rejects_bad_config() -> None:
    from triage.train.splits import make_final_split

    df = frame()
    a = make_final_split(df, train_start=BOUNDS["train_start"], test_start=BOUNDS["test_start"])
    b = make_final_split(
        df.sample(frac=1, random_state=1),
        train_start=BOUNDS["train_start"],
        test_start=BOUNDS["test_start"],
    )
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])
    with pytest.raises(ValueError, match="train_start < test_start"):
        make_final_split(df, train_start=BOUNDS["test_start"], test_start=BOUNDS["train_start"])
    with pytest.raises(ValueError, match="test_end"):
        make_final_split(
            df,
            train_start=BOUNDS["train_start"],
            test_start=BOUNDS["test_start"],
            test_end=BOUNDS["train_start"],
        )
    with pytest.raises(ValueError, match="missing required columns"):
        make_final_split(
            df.drop(columns=["cutoff_at"]),
            train_start=BOUNDS["train_start"],
            test_start=BOUNDS["test_start"],
        )
