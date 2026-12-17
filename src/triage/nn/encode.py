"""Turn issues into model input: token ids with head+tail truncation, and masked multi-head labels.

What the model sees. Only the title and the ORIGINAL body (what existed when the issue was created,
the same rule as every other model in this project). The two are encoded as a pair,
`[CLS] title [SEP] body [SEP]`, using the tokenizer's own CLS and SEP ids.

Why truncation needs a rule. About 1 issue in 5 is longer than 512 tokens (results.md, scoping
entry), and the encoder has a fixed maximum length. Cutting off the end loses the end of the report,
which is often an error message or a stack trace and carries signal. Cutting off the middle keeps
both the description at the top and the trace at the bottom. So:

  1. The title is always kept (cut to `title_max_tokens` if it is absurdly long).
  2. The body gets the remaining token budget: max_len - special tokens - title tokens.
  3. If the body fits, it is used whole. If not, take the first `head_fraction` of the budget from
     the START of the body and the rest from the END (head + tail), and drop the middle.

Labels. An issue can have labels for some heads and not others, and a missing label is NOT a
negative:
  type:  4-way, an index into TYPES; -1 when the issue has no (or more than one) type label,
         and then type_mask is False
  area:  28-way multi-label 0/1 row; all zeros and area_mask False when it has no area label
  flags: 4 independent 0/1 labels, always present for an issue with settled labels
The masks are what the loss and the evaluation use to ignore a head for an issue that has no label
for it. They reproduce the populations of the Phase 1 tasks exactly (a test compares them on the
real data).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from triage.data.mapping import load_mapping
from triage.data.schemas import load_processed
from triage.nn.config import NNDataConfig
from triage.train.splits import make_final_split, make_time_split

TYPES = ["bug", "discussion", "documentation", "enhancement"]  # alphabetical, as in Phase 1
FLAGS = ["flag_regression", "flag_crash", "flag_usability", "flag_performance"]
_BATCH = 512


def week_labels(created_at: pd.Series) -> np.ndarray:
    """ISO year-week label per issue: the unit the bootstrap resamples (same rule as Phase 1).

    Kept here, not imported from the Phase 1 runner, so a notebook can use this module without
    installing MLflow, LightGBM and scikit-learn; a test checks it equals
    `train.baseline.week_groups`.
    """
    return np.asarray(created_at.dt.strftime("%G-W%V").to_numpy())


class Tokenizer(Protocol):
    """The part of a Hugging Face tokenizer this module needs (so tests can use a tiny stand-in).

    The pair layout `[CLS] a [SEP] b [SEP]` is built from the CLS and SEP ids directly: recent
    `transformers` versions removed `build_inputs_with_special_tokens`, and the tests check that
    this layout equals each candidate tokenizer's own pair encoding.
    """

    cls_token_id: int | None
    sep_token_id: int | None

    def __call__(self, texts: list[str], **kwargs: Any) -> Any: ...

    def num_special_tokens_to_add(self, pair: bool = False) -> int: ...


def with_special_tokens(
    tokenizer: Tokenizer, title: Sequence[int], body: Sequence[int]
) -> list[int]:
    """`[CLS] title [SEP] body [SEP]` as token ids."""
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cls is None or sep is None:
        raise ValueError("this tokenizer has no CLS/SEP ids; the pair layout needs them")
    return [cls, *title, sep, *body, sep]


def head_tail_body(body_ids: Sequence[int], budget: int, head_fraction: float) -> list[int]:
    """Keep at most `budget` ids of the body: the first part from the start, the rest from the end.

    head = round(budget * head_fraction) tokens from the start, budget - head from the end. A body
    that already fits is returned unchanged. A zero or negative budget gives an empty body.
    """
    if budget <= 0:
        return []
    ids = list(body_ids)
    if len(ids) <= budget:
        return ids
    head = round(budget * head_fraction)
    tail = budget - head
    # ids[-0:] would be the WHOLE list, so a zero tail needs its own case
    return ids[:head] + (ids[-tail:] if tail > 0 else [])


def build_input(
    title_ids: Sequence[int],
    body_ids: Sequence[int],
    tokenizer: Tokenizer,
    *,
    max_len: int,
    title_max_tokens: int,
    head_fraction: float,
) -> list[int]:
    """Final token ids for one issue, never longer than max_len."""
    n_special = tokenizer.num_special_tokens_to_add(pair=True)
    title = list(title_ids)[: min(title_max_tokens, max_len - n_special)]
    budget = max_len - n_special - len(title)
    body = head_tail_body(body_ids, budget, head_fraction)
    return with_special_tokens(tokenizer, title, body)


def clip_chars(text: str, limit: int) -> str:
    """Bound the work on huge pasted logs: keep `limit` characters at each end of a very long text.

    A body of more than 2 * limit characters is far beyond any token budget (6,000 characters is
    well over 1,000 tokens), so only the ends can survive head + tail truncation anyway.
    """
    if len(text) <= 2 * limit:
        return text
    return text[:limit] + "\n" + text[-limit:]


@dataclass(frozen=True)
class EncodedSet:
    """Tokenized issues with masked labels for every head. Row i of every array is one issue."""

    issue_numbers: np.ndarray  # (n,) int64
    groups: np.ndarray  # (n,) ISO week label, the unit the bootstrap resamples
    input_ids: list[np.ndarray]  # n arrays of int32, each at most max_len long
    type_label: np.ndarray  # (n,) int64, -1 where the issue has no single type label
    type_mask: np.ndarray  # (n,) bool
    area_labels: np.ndarray  # (n, n_areas) float32, zeros where there is no area label
    area_mask: np.ndarray  # (n,) bool
    flag_labels: np.ndarray  # (n, 4) float32
    truncated: np.ndarray  # (n,) bool, True where the body lost tokens
    areas: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.input_ids)

    def subset(self, mask: np.ndarray) -> EncodedSet:
        idx = np.flatnonzero(mask)
        return EncodedSet(
            issue_numbers=self.issue_numbers[idx],
            groups=self.groups[idx],
            input_ids=[self.input_ids[i] for i in idx],
            type_label=self.type_label[idx],
            type_mask=self.type_mask[idx],
            area_labels=self.area_labels[idx],
            area_mask=self.area_mask[idx],
            flag_labels=self.flag_labels[idx],
            truncated=self.truncated[idx],
            areas=self.areas,
        )


def area_names(df: pd.DataFrame) -> list[str]:
    """All area labels in the frame, sorted (the same order the Phase 1 area task uses)."""
    return sorted({a for xs in df["areas"] if xs is not None for a in xs})


def load_multitask_frame(cfg: NNDataConfig, root: Path = Path(".")) -> pd.DataFrame:
    """Every issue with settled labels, oldest first (a missing label is masked)."""
    mapping = load_mapping(root / cfg.dataset.mapping)
    df = load_processed(root / cfg.dataset.processed, mapping)
    df = df[df["labels_settled"]]
    return df.sort_values("created_at").reset_index(drop=True)


def _tokenize(tokenizer: Tokenizer, texts: list[str]) -> list[list[int]]:
    out: list[list[int]] = []
    for i in range(0, len(texts), _BATCH):
        enc = tokenizer(texts[i : i + _BATCH], add_special_tokens=False, truncation=False)
        out.extend(enc["input_ids"])
    return out


def _labels(
    df: pd.DataFrame, areas: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Type index (-1 = none), area indicator matrix, has-area mask and flag matrix per row."""
    type_index = {t: i for i, t in enumerate(TYPES)}
    type_label = np.array(
        [type_index[t] if isinstance(t, str) else -1 for t in df["type"]], dtype=np.int64
    )
    has_area = np.array([xs is not None and len(xs) > 0 for xs in df["areas"]], dtype=bool)
    area_index = {a: i for i, a in enumerate(areas)}
    area_labels = np.zeros((len(df), len(areas)), dtype=np.float32)
    for r, xs in enumerate(df["areas"]):
        for a in xs if xs is not None else []:
            area_labels[r, area_index[a]] = 1.0
    flags = np.column_stack([df[f].fillna(False).to_numpy(dtype=bool) for f in FLAGS])
    return type_label, area_labels, has_area, flags


def label_set(df: pd.DataFrame, areas: Sequence[str]) -> EncodedSet:
    """Labels and week groups of every row, no token ids (for models that read the text)."""
    type_label, area_labels, has_area, flags = _labels(df, areas)
    return EncodedSet(
        issue_numbers=df["issue_number"].to_numpy(dtype=np.int64),
        groups=week_labels(df["created_at"]),
        input_ids=[np.zeros(0, dtype=np.int32) for _ in range(len(df))],
        type_label=type_label,
        type_mask=type_label >= 0,
        area_labels=area_labels,
        area_mask=has_area,
        flag_labels=flags.astype(np.float32),
        truncated=np.zeros(len(df), dtype=bool),
        areas=tuple(areas),
    )


def encode_frame(
    df: pd.DataFrame, tokenizer: Tokenizer, cfg: NNDataConfig, areas: Sequence[str]
) -> EncodedSet:
    """Tokenize and label every row of `df`. Reads only title, body and the label columns."""
    titles = df["title"].fillna("").tolist()
    bodies = [clip_chars(b, cfg.body_char_limit) for b in df["body"].fillna("").tolist()]
    n_special = tokenizer.num_special_tokens_to_add(pair=True)
    ids, truncated = [], []
    for t_ids, b_ids in zip(
        _tokenize(tokenizer, titles), _tokenize(tokenizer, bodies), strict=True
    ):
        title_len = min(len(t_ids), cfg.title_max_tokens, cfg.max_len - n_special)
        budget = cfg.max_len - n_special - title_len
        truncated.append(len(b_ids) > max(budget, 0))
        ids.append(
            np.asarray(
                build_input(
                    t_ids,
                    b_ids,
                    tokenizer,
                    max_len=cfg.max_len,
                    title_max_tokens=cfg.title_max_tokens,
                    head_fraction=cfg.head_fraction,
                ),
                dtype=np.int32,
            )
        )
    type_label, area_labels, has_area, flags = _labels(df, areas)
    return EncodedSet(
        issue_numbers=df["issue_number"].to_numpy(dtype=np.int64),
        groups=week_labels(df["created_at"]),
        input_ids=ids,
        type_label=type_label,
        type_mask=type_label >= 0,
        area_labels=area_labels,
        area_mask=has_area,
        flag_labels=flags.astype(np.float32),
        truncated=np.asarray(truncated, dtype=bool),
        areas=tuple(areas),
    )


def fold_frames(
    df: pd.DataFrame, cfg: NNDataConfig, val_start: date
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, validation) rows for one fold, by the Phase 1 split rules (time order, purge gap)."""
    fold = next(f for f in cfg.window.folds if f.val_start == val_start)
    s = make_time_split(
        df,
        train_start=cfg.train_start,
        val_start=fold.val_start,
        val_end=fold.val_end,
        test_start=cfg.window.test_start,
    )
    return s.train, s.val


def final_frames(df: pd.DataFrame, cfg: NNDataConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) rows for the one-time final scoring: all labelled history before the test
    period."""
    return make_final_split(
        df,
        train_start=cfg.train_start,
        test_start=cfg.window.test_start,
        test_end=cfg.window.test_end,
    )
