from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from nn_stub import CLS, SEP, TOK
from pydantic import ValidationError

from triage.nn.config import NNDataConfig, load_nn_config
from triage.nn.encode import (
    FLAGS,
    TYPES,
    build_input,
    clip_chars,
    encode_frame,
    head_tail_body,
)

# --- head + tail truncation ---------------------------------------------------------------------


def test_body_that_fits_is_unchanged() -> None:
    assert head_tail_body([1, 2, 3], budget=3, head_fraction=0.75) == [1, 2, 3]
    assert head_tail_body([], budget=5, head_fraction=0.75) == []


def test_long_body_keeps_the_start_and_the_end() -> None:
    body = list(range(100))
    out = head_tail_body(body, budget=10, head_fraction=0.7)
    assert len(out) == 10
    assert out[:7] == [0, 1, 2, 3, 4, 5, 6]  # head: round(10 * 0.7) = 7 from the start
    assert out[7:] == [97, 98, 99]  # tail: the remaining 3 from the end
    assert 50 not in out  # the middle is dropped


def test_zero_tail_does_not_return_the_whole_list() -> None:
    """ids[-0:] is the whole list in Python; head_fraction = 1.0 must give exactly `budget` ids."""
    out = head_tail_body(list(range(100)), budget=10, head_fraction=1.0)
    assert out == list(range(10))


@pytest.mark.parametrize("budget", [0, -5])
def test_no_budget_gives_an_empty_body(budget: int) -> None:
    assert head_tail_body(list(range(50)), budget=budget, head_fraction=0.75) == []


def test_build_input_never_exceeds_max_len_and_keeps_the_title() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        title = rng.integers(10, 200, size=rng.integers(0, 90)).tolist()
        body = rng.integers(10, 200, size=rng.integers(0, 900)).tolist()
        ids = build_input(title, body, TOK, max_len=128, title_max_tokens=20, head_fraction=0.75)
        assert len(ids) <= 128
        assert ids[0] == CLS and ids[-1] == SEP
        kept_title = title[:20]
        assert ids[1 : 1 + len(kept_title)] == kept_title  # the title is always first, after [CLS]


def test_a_long_title_is_cut_and_leaves_room_for_the_specials() -> None:
    ids = build_input(
        list(range(500)),
        list(range(500)),
        TOK,
        max_len=64,
        title_max_tokens=500,
        head_fraction=0.75,
    )
    assert len(ids) <= 64
    assert ids[0] == CLS and ids[-1] == SEP


def test_truncated_body_keeps_its_first_and_last_tokens() -> None:
    body = list(range(100, 700))
    ids = build_input([50], body, TOK, max_len=64, title_max_tokens=10, head_fraction=0.75)
    assert body[0] in ids and body[-1] in ids
    assert body[300] not in ids


def test_body_that_fits_is_complete() -> None:
    ids = build_input(
        [50, 51], [60, 61, 62], TOK, max_len=64, title_max_tokens=10, head_fraction=0.75
    )
    assert ids == [CLS, 50, 51, SEP, 60, 61, 62, SEP]


def test_clip_chars_bounds_huge_texts_and_keeps_both_ends() -> None:
    assert clip_chars("short", 10) == "short"
    text = "A" * 5000 + "B" * 5000 + "C" * 5000
    out = clip_chars(text, 1000)
    assert len(out) < 2100
    assert out.startswith("A" * 1000) and out.endswith("C" * 1000)
    assert "B" not in out


# --- labels and masks ---------------------------------------------------------------------------


def _config() -> NNDataConfig:
    return load_nn_config(Path("configs/nn_data.yaml")).model_copy(
        update={"max_len": 40, "title_max_tokens": 10}
    )


def _frame() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "issue_number": [1, 2, 3, 4],
            "created_at": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-02-01", "2024-02-02"], utc=True
            ),
            "title": ["crash on open", "add a feature", "docs typo", "slow import"],
            "body": ["it crashes " * 30, "please add", None, "very slow " * 40],
            "type": ["bug", "enhancement", None, "documentation"],
            "areas": [["topic:editor", "topic:gui"], None, ["topic:core"], []],
        }
    )
    for f in FLAGS:
        df[f] = False
    df.loc[0, "flag_crash"] = True
    df.loc[3, "flag_performance"] = True
    return df


AREAS = ["topic:core", "topic:editor", "topic:gui"]


def test_labels_and_masks() -> None:
    enc = encode_frame(_frame(), TOK, _config(), AREAS)
    assert len(enc) == 4
    assert enc.type_label.tolist() == [
        TYPES.index("bug"),
        TYPES.index("enhancement"),
        -1,
        TYPES.index("documentation"),
    ]
    assert enc.type_mask.tolist() == [
        True,
        True,
        False,
        True,
    ]  # a missing type is masked, not a class
    assert enc.area_labels.tolist() == [[0, 1, 1], [0, 0, 0], [1, 0, 0], [0, 0, 0]]
    assert enc.area_mask.tolist() == [
        True,
        False,
        True,
        False,
    ]  # None and [] both mean "no area label"
    assert enc.flag_labels[0, FLAGS.index("flag_crash")] == 1.0
    assert enc.flag_labels[3, FLAGS.index("flag_performance")] == 1.0
    assert enc.flag_labels.sum() == 2.0
    assert enc.truncated.tolist() == [True, False, False, True]  # the long bodies lost tokens


def test_inputs_respect_max_len_and_dtype() -> None:
    enc = encode_frame(_frame(), TOK, _config(), AREAS)
    for ids in enc.input_ids:
        assert ids.dtype == np.int32 and len(ids) <= 40
        assert ids[0] == CLS and ids[-1] == SEP


def test_only_title_and_body_reach_the_model() -> None:
    """Leakage canary: labels, dates and ids must not change the input; the text must."""
    cfg = _config()
    base = encode_frame(_frame(), TOK, cfg, AREAS)
    other = _frame()
    other["type"] = "bug"
    other["areas"] = [["topic:gui"]] * 4
    other["issue_number"] = [9, 8, 7, 6]
    other["created_at"] = pd.Timestamp("2030-01-01", tz="UTC")
    for f in FLAGS:
        other[f] = True
    changed = encode_frame(other, TOK, cfg, AREAS)
    assert all(np.array_equal(a, b) for a, b in zip(base.input_ids, changed.input_ids, strict=True))
    text = _frame()
    text.loc[0, "title"] = "something else"
    edited = encode_frame(text, TOK, cfg, AREAS)
    assert not np.array_equal(base.input_ids[0], edited.input_ids[0])


def test_subset_keeps_rows_aligned() -> None:
    enc = encode_frame(_frame(), TOK, _config(), AREAS)
    sub = enc.subset(enc.type_mask)
    assert sub.issue_numbers.tolist() == [1, 2, 4]
    assert len(sub.input_ids) == 3 and sub.area_labels.shape == (3, 3)
    assert sub.type_label.tolist() == [
        TYPES.index("bug"),
        TYPES.index("enhancement"),
        TYPES.index("documentation"),
    ]


def test_encoding_is_deterministic() -> None:
    a = encode_frame(_frame(), TOK, _config(), AREAS)
    b = encode_frame(_frame(), TOK, _config(), AREAS)
    assert all(np.array_equal(x, y) for x, y in zip(a.input_ids, b.input_ids, strict=True))


# --- config -------------------------------------------------------------------------------------


def test_config_loads_and_validates() -> None:
    cfg = load_nn_config(Path("configs/nn_data.yaml"))
    assert cfg.search_fold == date(2024, 7, 1) and cfg.check_fold == date(2024, 1, 1)
    data = cfg.model_dump(mode="json")
    with pytest.raises(ValidationError, match="search_fold"):
        NNDataConfig.model_validate(data | {"search_fold": "2024-08-01"})
    with pytest.raises(ValidationError, match="earlier"):
        NNDataConfig.model_validate(data | {"check_fold": "2024-07-01"})
    with pytest.raises(ValidationError, match="room for the body"):
        NNDataConfig.model_validate(data | {"max_len": 40, "title_max_tokens": 39})


def test_unknown_area_raises_instead_of_being_dropped() -> None:
    df = _frame()
    df.loc[0, "areas"] = ["topic:not-an-area"]
    with pytest.raises(KeyError):
        encode_frame(df, TOK, _config(), AREAS)


def test_a_long_title_is_cut_to_title_max_tokens() -> None:
    """The title must end after title_max_tokens tokens, with the separator right behind it."""
    ids = build_input(
        list(range(100, 180)),
        list(range(200, 400)),
        TOK,
        max_len=128,
        title_max_tokens=20,
        head_fraction=0.75,
    )
    assert ids[1:21] == list(range(100, 120))
    assert ids[21] == SEP
    assert len(ids) == 128  # the rest of the budget goes to the body


def test_a_missing_flag_value_means_false_not_true() -> None:
    df = _frame()
    df["flag_crash"] = pd.Series([True, None, False, None], dtype=object)
    enc = encode_frame(df, TOK, _config(), AREAS)
    assert enc.flag_labels[:, FLAGS.index("flag_crash")].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_week_labels_equal_the_phase_1_groups_and_import_stays_light() -> None:
    import subprocess
    import sys

    from triage.nn.encode import week_labels
    from triage.train.baseline import week_groups

    created = pd.Series(
        pd.to_datetime(["2024-12-30", "2025-01-01", "2024-01-01", "2023-01-01"], utc=True)
    )
    assert week_labels(created).tolist() == week_groups(created).tolist()
    # a notebook imports triage.nn.encode without the Phase 1 training stack
    heavy = ("mlflow", "lightgbm", "sklearn")
    code = f"import sys, triage.nn.encode; print([m for m in {heavy} if m in sys.modules])"
    out = subprocess.run(  # noqa: S603 (fixed arguments, no user input)
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"
