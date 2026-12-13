"""Pandera schema for the cleaned issues table. Runs on every write and every load."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pandera.pandas as pa

from triage.data.mapping import LabelMapping

ASSOCIATIONS = [
    "NONE",
    "CONTRIBUTOR",
    "MEMBER",
    "COLLABORATOR",
    "OWNER",
    "FIRST_TIMER",
    "FIRST_TIME_CONTRIBUTOR",
    "MANNEQUIN",
]


def _all_in(allowed: list[str]) -> pa.Check:
    s = set(allowed)
    return pa.Check(
        lambda col: col.map(lambda xs: all(x in s for x in xs)),
        error="list values must come from the label mapping",
    )


def schema_for(mapping: LabelMapping) -> pa.DataFrameSchema:
    flags = {f"flag_{f}": pa.Column(bool, nullable=False) for f in mapping.flags}
    return pa.DataFrameSchema(
        {
            "issue_number": pa.Column(int, pa.Check.gt(0), unique=True),
            "created_at": pa.Column(pd.DatetimeTZDtype(tz="UTC")),
            "cutoff_at": pa.Column(pd.DatetimeTZDtype(tz="UTC")),
            "labels_settled": pa.Column(bool),
            "title": pa.Column(str),
            "body": pa.Column(str),
            "author_association": pa.Column(str, pa.Check.isin(ASSOCIATIONS)),
            "author_hash": pa.Column(str, pa.Check.str_matches(r"^([0-9a-f]{16}|deleted)$")),
            "type": pa.Column(str, pa.Check.isin(mapping.types), nullable=True),
            "type_conflict": pa.Column(bool),
            "type_labels": pa.Column(object, _all_in(mapping.types)),
            "areas": pa.Column(object, _all_in(mapping.areas)),
            **flags,
            "n_deleted_actor_labels": pa.Column(int, pa.Check.ge(0)),
            "outcome_state": pa.Column(str, pa.Check.isin(["OPEN", "CLOSED"])),
            "outcome_state_reason": pa.Column(str, nullable=True),
            "outcome_closed_as_duplicate": pa.Column(bool),
            "outcome_duplicate_of": pa.Column(float, nullable=True),
            "outcome_n_duplicates_marked": pa.Column(int, pa.Check.ge(0)),
        },
        checks=[
            pa.Check(lambda df: df["cutoff_at"] > df["created_at"], error="cutoff before creation"),
            pa.Check(
                lambda df: df["type"].notna() == (df["type_labels"].map(len) == 1),
                error="type must be set exactly when one type label stands",
            ),
        ],
        strict=True,  # unknown columns (for example a raw login) fail validation
        coerce=True,
    )


def validate(df: pd.DataFrame, mapping: LabelMapping) -> pd.DataFrame:
    return schema_for(mapping).validate(df)


def load_processed(path: Path, mapping: LabelMapping) -> pd.DataFrame:
    """Read the cleaned Parquet and validate it; the only sanctioned way to load it."""
    df = pd.read_parquet(path)
    for col in ("type_labels", "areas"):
        df[col] = df[col].map(list)  # Parquet returns arrays
    return validate(df, mapping)
