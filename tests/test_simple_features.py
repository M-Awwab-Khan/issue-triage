import numpy as np
import pandas as pd
import pytest

from triage.features.simple import simple_features

FORM = "### Issue description\nx\n### System information\ny\n### Steps to reproduce\nz"


def frame(**cols: list[object]) -> pd.DataFrame:
    n = len(next(iter(cols.values())))
    base: dict[str, list[object]] = {
        "title": ["t"] * n,
        "body": [""] * n,
        "author_association": ["NONE"] * n,
    }
    base.update(cols)
    return pd.DataFrame(base)


def test_features_are_float32_with_one_row_per_issue_in_order() -> None:
    df = frame(title=["a", "bb", "ccc"]).set_index(pd.Index([10, 20, 30]))
    f = simple_features(df)
    assert len(f) == 3 and list(f.index) == [10, 20, 30]
    assert (f.dtypes == np.float32).all()


def test_lengths_are_log_scaled() -> None:
    f = simple_features(frame(title=["abcd"], body=["x" * 99]))
    assert f.loc[0, "title_chars"] == pytest.approx(np.log1p(4))
    assert f.loc[0, "body_chars"] == pytest.approx(np.log1p(99))


def test_code_blocks_urls_form_and_question_marks() -> None:
    body = FORM + "\n```\ncode\n```\nsee https://a.b/c and https://d.e/f"
    f = simple_features(frame(title=["Why does 4.2 crash?"], body=[body]))
    assert f.loc[0, "n_code_blocks"] == 1 and f.loc[0, "n_urls"] == 2
    assert f.loc[0, "has_form"] == 1 and f.loc[0, "title_question"] == 1
    assert f.loc[0, "title_has_digit"] == 1
    plain = simple_features(frame(title=["plain"], body=["no form here"]))
    assert plain.loc[0, "has_form"] == 0 and plain.loc[0, "n_code_blocks"] == 0


def test_author_association_is_one_hot_and_missing_means_none() -> None:
    f = simple_features(frame(author_association=["MEMBER", None, "CONTRIBUTOR"]))
    assert f.loc[0, "assoc_member"] == 1 and f.loc[0, "assoc_none"] == 0
    assert f.loc[1, "assoc_none"] == 1  # missing is treated as NONE
    assert f.loc[2, "assoc_contributor"] == 1
    assoc_cols = [c for c in f.columns if c.startswith("assoc_")]
    assert (f[assoc_cols].sum(axis=1) == 1).all()


def test_missing_text_does_not_crash() -> None:
    f = simple_features(frame(title=[None, "x"], body=[None, None]))
    assert not f.isna().any().any()


def test_only_creation_time_columns_are_read() -> None:
    """The features must work with just title, body and author_association present."""
    df = frame(title=["a"])[["title", "body", "author_association"]]
    simple_features(df)  # a KeyError here would mean a feature reads some other column
