"""Checks against the real cleaned data (skipped when data/ is absent, e.g. in a fresh clone)."""

from pathlib import Path

import pandas as pd
import pytest

from triage.nn.config import load_nn_config
from triage.nn.encode import (
    area_names,
    encode_frame,
    final_frames,
    fold_frames,
    load_multitask_frame,
    with_special_tokens,
)
from triage.train.area import load_area_frame
from triage.train.config import load_area_config, load_config
from triage.train.data import load_task_frame
from triage.train.splits import make_final_split, make_time_split

CFG = load_nn_config(Path("configs/nn_data.yaml"))
pytestmark = pytest.mark.skipif(
    not Path(CFG.dataset.processed).exists(), reason="cleaned data not present"
)


def test_masked_populations_match_the_phase_1_tasks() -> None:
    """The multi-task frame with masks must give exactly the Phase 1 type and area populations."""
    df = load_multitask_frame(CFG)
    train, val = fold_frames(df, CFG, CFG.search_fold)
    fold = next(f for f in CFG.window.folds if f.val_start == CFG.search_fold)

    base = load_config(Path("configs/baseline.yaml"))
    type_df, _ = load_task_frame(base)
    t = make_time_split(
        type_df,
        train_start=CFG.train_start,
        val_start=fold.val_start,
        val_end=fold.val_end,
        test_start=CFG.window.test_start,
    )
    assert set(val.loc[val["type"].notna(), "issue_number"]) == set(t.val["issue_number"])
    assert set(train.loc[train["type"].notna(), "issue_number"]) == set(t.train["issue_number"])

    area_cfg = load_area_config(Path("configs/area.yaml"))
    area_df, _ = load_area_frame(area_cfg)
    a = make_time_split(
        area_df,
        train_start=CFG.train_start,
        val_start=fold.val_start,
        val_end=fold.val_end,
        test_start=CFG.window.test_start,
    )
    has_area = val["areas"].apply(lambda x: x is not None and len(x) > 0)
    assert set(val.loc[has_area, "issue_number"]) == set(a.val["issue_number"])


def test_final_split_populations_match_phase_1() -> None:
    df = load_multitask_frame(CFG)
    train, test = final_frames(df, CFG)
    type_df, _ = load_task_frame(load_config(Path("configs/baseline.yaml")))
    t_train, t_test = make_final_split(
        type_df, train_start=CFG.train_start, test_start=CFG.window.test_start
    )
    assert set(test.loc[test["type"].notna(), "issue_number"]) == set(t_test["issue_number"])
    assert set(train.loc[train["type"].notna(), "issue_number"]) == set(t_train["issue_number"])
    assert len(test) > 0 and test["created_at"].min() >= pd.Timestamp("2025-01-01", tz="UTC")


def test_real_tokenizer_respects_max_len_and_truncates_about_a_fifth() -> None:
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(CFG.tokenizer)
    except Exception as e:  # no network or no cache
        pytest.skip(f"tokenizer not available: {e}")
    df = load_multitask_frame(CFG)
    _, val = fold_frames(df, CFG, CFG.search_fold)
    sample = val.sample(300, random_state=0)
    enc = encode_frame(sample, tok, CFG, area_names(df))
    assert max(len(x) for x in enc.input_ids) <= CFG.max_len
    assert 0.05 < enc.truncated.mean() < 0.40  # about 1 in 5 issues is longer than 512 tokens
    cls, sep = tok.cls_token_id, tok.sep_token_id
    assert all(x[0] == cls and x[-1] == sep for x in enc.input_ids)


@pytest.mark.parametrize(
    "repo",
    [
        "answerdotai/ModernBERT-base",
        "microsoft/deberta-v3-small",
        "distilbert/distilbert-base-uncased",
    ],
)
def test_pair_layout_equals_each_candidate_tokenizers_own_encoding(repo: str) -> None:
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(repo)
    except Exception as e:
        pytest.skip(f"tokenizer not available: {e}")
    title, body = "editor crashes on open", "Steps to reproduce: open a scene and press play."
    t = tok(title, add_special_tokens=False)["input_ids"]
    b = tok(body, add_special_tokens=False)["input_ids"]
    assert with_special_tokens(tok, t, b) == tok(title, body)["input_ids"]
    assert tok.num_special_tokens_to_add(pair=True) == 3
