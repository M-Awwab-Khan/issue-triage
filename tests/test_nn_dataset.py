from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from nn_stub import CLS, SEP, TOK  # noqa: E402

from triage.nn.config import load_nn_config  # noqa: E402
from triage.nn.dataset import IssueDataset, collate  # noqa: E402
from triage.nn.encode import FLAGS, encode_frame  # noqa: E402

AREAS = ["topic:core", "topic:editor"]


def _encoded():  # type: ignore[no-untyped-def]
    df = pd.DataFrame(
        {
            "issue_number": [1, 2, 3],
            "created_at": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True),
            "title": ["a", "bb", "ccc"],
            "body": ["x" * 3, "y" * 200, "z"],
            "type": ["bug", None, "enhancement"],
            "areas": [["topic:core"], ["topic:editor"], None],
        }
    )
    for f in FLAGS:
        df[f] = False
    cfg = load_nn_config(Path("configs/nn_data.yaml")).model_copy(
        update={"max_len": 30, "title_max_tokens": 5}
    )
    return encode_frame(df, TOK, cfg, AREAS)


def test_collate_pads_to_the_longest_in_the_batch() -> None:
    enc = _encoded()
    ds = IssueDataset(enc)
    assert len(ds) == 3
    batch = collate([ds[0], ds[1], ds[2]], pad_id=0)
    lengths = [len(x) for x in enc.input_ids]
    assert batch["input_ids"].shape == (3, max(lengths))
    assert batch["attention_mask"].sum(dim=1).tolist() == lengths
    for r, n in enumerate(lengths):
        assert (batch["input_ids"][r, n:] == 0).all()  # padding
        assert batch["input_ids"][r, 0] == CLS
        assert batch["input_ids"][r, n - 1] == SEP


def test_a_short_batch_is_not_padded_to_max_len() -> None:
    enc = _encoded()
    ds = IssueDataset(enc)
    batch = collate([ds[0], ds[2]], pad_id=0)
    assert batch["input_ids"].shape[1] < 30


def test_missing_type_is_ignored_and_masks_are_passed_through() -> None:
    ds = IssueDataset(_encoded())
    batch = collate([ds[0], ds[1], ds[2]], pad_id=0)
    assert batch["type_label"].tolist() == [
        0,
        -100,
        3,
    ]  # bug = 0, enhancement = 3, missing = ignore
    assert batch["type_mask"].tolist() == [True, False, True]
    assert batch["area_mask"].tolist() == [True, True, False]
    assert batch["area_labels"].dtype == torch.float32 and batch["area_labels"].shape == (3, 2)
    assert batch["flag_labels"].shape == (3, 4)
    assert batch["index"].tolist() == [0, 1, 2]


def test_dataloader_round_trip() -> None:
    ds = IssueDataset(_encoded())
    loader = torch.utils.data.DataLoader(
        ds, batch_size=2, collate_fn=lambda b: collate(b, pad_id=0)
    )
    sizes = [int(b["input_ids"].shape[0]) for b in loader]
    assert sizes == [2, 1]
    assert np.sum(sizes) == 3
