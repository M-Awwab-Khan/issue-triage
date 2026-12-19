"""Phase 3 NER round 2: draw the fresh 150-issue test set and write annotator batches.

Usage: python scripts/phase3/ner_gold2_sample.py

Same strata logic as `ner_gold_sample.py` (seed 43): A 75 (no template field, no "ERROR:" line),
B 20 (no template field, has an "ERROR:" line), C 55 (template field present); body 40 to 5,000
characters. Excluded: the 200 round-1 gold issues and every issue in the round-1 training and
validation samples. Writes (private): data/interim/ner/gold2_sample.parquet and
gold_batches/gold2_{1..4}.jsonl. Nothing is run on these texts here except the template-field
test used to define the strata (it only decides which stratum an issue is in).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.ner.gold import normalize_text
from triage.ner.silver import Extractor, load_classes, ner_text

OUT = Path("data/interim/ner")
SEED = 43
N = {"A": 75, "B": 20, "C": 55}


def main() -> None:
    used = set(pd.read_parquet(OUT / "gold_sample.parquet").issue_number)
    for name in ("train", "val"):
        used |= set(pd.read_parquet(OUT / "kaggle37" / f"ner_{name}.parquet").issue_number)
    df = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    df = df[~df.issue_number.isin(used)].copy()
    df["year"] = pd.to_datetime(df["created_at"], utc=True).dt.year
    blen = df["body"].fillna("").str.len()
    df = df[(blen >= 40) & (blen <= 5000)].copy()
    df["text"] = [normalize_text(ner_text(t, b)) for t, b in zip(df.title, df.body, strict=True)]
    ex = Extractor(load_classes())
    template = np.array([bool(ex.fields(t)) for t in df["text"]])
    has_err = df["text"].str.contains(r"^(?:SCRIPT |USER )?ERROR:", regex=True, flags=8).to_numpy()
    df["stratum"] = np.where(template, "C", np.where(has_err, "B", "A"))
    rng = np.random.default_rng(SEED)
    parts = []
    for k, n in N.items():
        pool = df[df["stratum"] == k]
        parts.append(pool.iloc[rng.choice(len(pool), n, replace=False)])
        print(f"stratum {k}: pool {len(pool)}, drawn {n}")
    s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s = s[["issue_number", "year", "stratum", "text"]]
    if set(s.issue_number) & used:
        raise SystemExit("overlap with round-1 issues: stop")
    s.to_parquet(OUT / "gold2_sample.parquet")
    bd = OUT / "gold_batches"
    sizes = [38, 38, 37, 37]
    start = 0
    for i, size in enumerate(sizes, 1):
        with open(bd / f"gold2_{i}.jsonl", "w", encoding="utf-8") as f:
            for r in s.iloc[start : start + size].itertuples():
                f.write(json.dumps({"issue_number": int(r.issue_number), "text": r.text}) + "\n")
        start += size
    print(f"wrote {len(s)} issues in {len(sizes)} batches")


if __name__ == "__main__":
    main()
