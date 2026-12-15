"""PyTorch side of the Phase 2 data: a Dataset over an EncodedSet and a padding collate function.

Needs torch (the optional `nn` dependency group); the tokenization and labels in `encode.py` do not.

Dynamic padding: each batch is padded to its own longest sequence, not to max_len, because the
median issue is about 280 tokens and padding everything to 512 would waste about half of the
compute.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from triage.nn.encode import EncodedSet


class IssueDataset(Dataset[dict[str, Any]]):
    def __init__(self, data: EncodedSet) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> dict[str, Any]:
        d = self.data
        return {
            "input_ids": d.input_ids[i],
            "type_label": d.type_label[i],
            "type_mask": d.type_mask[i],
            "area_labels": d.area_labels[i],
            "area_mask": d.area_mask[i],
            "flag_labels": d.flag_labels[i],
            "index": i,
        }


def collate(items: Sequence[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    """Stack a list of items into tensors, padding input_ids to the longest sequence in the batch.

    attention_mask is 1 for real tokens and 0 for padding. type_label is -100 where the head has no
    label (the default `ignore_index` of cross-entropy); the masks say which rows count for each
    head.
    """
    longest = max(len(x["input_ids"]) for x in items)
    ids = np.full((len(items), longest), pad_id, dtype=np.int64)
    attention = np.zeros((len(items), longest), dtype=np.int64)
    for r, x in enumerate(items):
        n = len(x["input_ids"])
        ids[r, :n] = x["input_ids"]
        attention[r, :n] = 1
    type_mask = np.array([x["type_mask"] for x in items], dtype=bool)
    type_label = np.where(type_mask, [x["type_label"] for x in items], -100)
    return {
        "input_ids": torch.from_numpy(ids),
        "attention_mask": torch.from_numpy(attention),
        "type_label": torch.from_numpy(type_label.astype(np.int64)),
        "type_mask": torch.from_numpy(type_mask),
        "area_labels": torch.from_numpy(np.stack([x["area_labels"] for x in items])),
        "area_mask": torch.from_numpy(np.array([x["area_mask"] for x in items], dtype=bool)),
        "flag_labels": torch.from_numpy(np.stack([x["flag_labels"] for x in items])),
        "index": torch.tensor([x["index"] for x in items], dtype=torch.int64),
    }
