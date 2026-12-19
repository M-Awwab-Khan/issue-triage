"""Phase 3.7 step 1: build the Kaggle inputs for the token classifier.

Usage: python scripts/phase3/ner_prepare_tokcls.py

Writes data/interim/ner/kaggle37/ (private, gitignored):
  ner_train.parquet  issue_number, text, spans (JSON [[label, start, end], ...]), headers_dropped
  ner_val.parquet    same columns, silver labels, text as written (headers kept)
  ner_gold.parquet   issue_number, text (the 200 gold issues; never trained on)

Rules fixed in advance (decisions.md, 2026-12-19):
  - Silver labels come from `triage.ner.silver` run on line-ending-normalised text (the same
    normalisation the gold texts use).
  - Train: 15,000 issues drawn at random (seed 42) from issues created before 2024-07-01, text at
    most 8,000 characters. Validation: 1,500 drawn the same way from 2024-07-01 to 2025-01-01.
    The 200 gold issues are excluded from both.
  - In half of the training issues (a coin per issue, seed 42) every markdown heading line is
    deleted, with the spans shifted, so the model cannot rely on "the text after `### System
    information`".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.ner.gold import normalize_text
from triage.ner.silver import Extractor, load_classes, ner_text
from triage.ner.tokcls import strip_headers

OUT = Path("data/interim/ner")
SEED, N_TRAIN, N_VAL, MAX_CHARS = 42, 15_000, 1_500, 8_000


def silver(ex: Extractor, title: object, body: object) -> tuple[str, list[tuple[str, int, int]]]:
    text = normalize_text(ner_text(title, body))
    spans = [(s.label, s.start, s.end) for s in ex.extract(*_split(title, body))]
    return text, spans


def _split(title: object, body: object) -> tuple[str, str]:
    def s(x: object) -> str:
        return "" if x is None or (isinstance(x, float) and x != x) else normalize_text(str(x))

    return s(title), s(body)


def main() -> None:
    gold = pd.read_parquet(OUT / "gold_sample.parquet")
    gold_ids = set(gold.issue_number.astype(int))
    df = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df = df[~df.issue_number.isin(gold_ids)]
    df = df[df["body"].fillna("").str.len() + df["title"].fillna("").str.len() <= MAX_CHARS]
    rng = np.random.default_rng(SEED)
    t1, t2 = pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")
    pools = {
        "train": (df[df.created_at < t1], N_TRAIN),
        "val": (df[(df.created_at >= t1) & (df.created_at < t2)], N_VAL),
    }
    ex = Extractor(load_classes())
    dest = OUT / "kaggle37"
    dest.mkdir(exist_ok=True)
    for name, (pool, n) in pools.items():
        pick = pool.iloc[np.sort(rng.choice(len(pool), n, replace=False))]
        drop = rng.random(len(pick)) < 0.5 if name == "train" else np.zeros(len(pick), bool)
        rows = []
        for (_, r), d in zip(pick.iterrows(), drop, strict=True):
            text, spans = silver(ex, r.title, r.body)
            if d:
                text, spans = strip_headers(text, spans)
            rows.append((int(r.issue_number), text, json.dumps(spans), bool(d)))
        out = pd.DataFrame(rows, columns=["issue_number", "text", "spans", "headers_dropped"])
        out.to_parquet(dest / f"ner_{name}.parquet")
        counts = pd.Series([s[0] for x in out.spans for s in json.loads(x)]).value_counts()
        print(f"{name}: pool {len(pool)}, drawn {len(out)}, headers dropped {int(drop.sum())}")
        print(
            "  spans per label:", counts.to_dict(), "| chars total", int(out.text.str.len().sum())
        )
    gold[["issue_number", "text"]].to_parquet(dest / "ner_gold.parquet")
    print(f"gold: {len(gold)} issues")
    for name in ("train", "val"):
        if gold_ids & set(pd.read_parquet(dest / f"ner_{name}.parquet").issue_number):
            raise SystemExit(f"a gold issue is in {name}: stop")
    print("no gold issue in train or val")


if __name__ == "__main__":
    main()
