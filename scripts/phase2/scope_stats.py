"""Phase 2 scoping measurements: label counts per head and token lengths per candidate tokenizer.

Reads only the cleaned layer (data/processed/issues.parquet) and the tokenizer files of the candidate
models; trains nothing. Text is title + original body, exactly what a model may see (no leakage).
The token statistics use a seeded sample of issues created before the test period (the test period is
not used to choose the input length).

Needs `transformers` and `sentencepiece` (not project dependencies; run with
`python -m uv run --with transformers --with sentencepiece python scripts/phase2/scope_stats.py`).
Raw issue text is never printed or saved.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from triage.data.mapping import load_mapping
from triage.data.schemas import load_processed

TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
TOKENIZERS = {
    "ModernBERT-base": "answerdotai/ModernBERT-base",
    "DeBERTa-v3-small": "microsoft/deberta-v3-small",
    "DistilBERT": "distilbert/distilbert-base-uncased",
}
LIMITS = (128, 256, 384, 512, 1024)
FLAGS = ("flag_regression", "flag_crash", "flag_usability", "flag_performance")


def label_counts(df: pd.DataFrame) -> None:
    train = df[df["created_at"] < TEST_START]
    test = df[df["created_at"] >= TEST_START]
    print("== heads and their populations (settled labels) ==")
    for name, mask in (
        ("type (exactly one type)", df["type"].notna()),
        ("area (at least one area)", df["areas"].apply(lambda a: a is not None and len(a) > 0)),
        ("flags (all settled issues)", pd.Series(True, index=df.index)),
    ):
        print(
            f"  {name:28s} before test: {int(mask[train.index].sum()):6,}   "
            f"test: {int(mask[test.index].sum()):6,}"
        )
    both = df["type"].notna() & df["areas"].apply(lambda a: a is not None and len(a) > 0)
    only_area = ~df["type"].notna() & df["areas"].apply(lambda a: a is not None and len(a) > 0)
    print(
        f"  with both type and area:    {int(both.sum()):,}; area but no type: {int(only_area.sum()):,}"
    )
    print("== flag positive rate (before test / test) ==")
    for f in FLAGS:
        print(
            f"  {f:18s} {train[f].mean():.3f} / {test[f].mean():.3f}   n positive before test: {int(train[f].sum()):,}"
        )
    types = df["type"].dropna()
    print("== type counts before test ==", train["type"].value_counts().to_dict())
    print(
        "== test ==",
        test["type"].value_counts().to_dict(),
        "| types missing:",
        int(test["type"].isna().sum()),
    )
    n_areas = len({a for xs in df["areas"] if xs is not None for a in xs})
    print(
        "== areas ==",
        n_areas,
        "distinct;",
        "median areas per area-labelled issue:",
        float(
            df["areas"][df["areas"].apply(lambda a: a is not None and len(a) > 0)]
            .apply(len)
            .median()
        ),
        "| types seen:",
        types.nunique(),
    )


def token_lengths(df: pd.DataFrame, n: int = 4000) -> None:
    from transformers import AutoTokenizer

    sample = df[df["created_at"] < TEST_START].sample(n, random_state=42)
    titles, bodies = sample["title"].fillna("").tolist(), sample["body"].fillna("").tolist()
    print(f"== token length of title + body, {n} issues from before the test period ==")
    for name, repo in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        ids = tok(titles, bodies, add_special_tokens=True, truncation=False)["input_ids"]
        lengths = np.array([len(x) for x in ids])
        pct = {p: int(np.percentile(lengths, p)) for p in (50, 75, 90, 95, 99)}
        over = {k: float((lengths > k).mean()) for k in LIMITS}
        print(f"  {name:18s} percentiles {pct}")
        print(
            f"  {'':18s} share longer than " + ", ".join(f"{k}: {v:.1%}" for k, v in over.items())
        )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    mapping = load_mapping(Path("configs/label_mapping.yaml"))
    df = load_processed(Path("data/processed/issues.parquet"), mapping)
    df = df[df["labels_settled"]].reset_index(drop=True)
    label_counts(df)
    token_lengths(df)


if __name__ == "__main__":
    main()
