"""Phase 3.6 step 1: draw the 200 issues for the gold NER set and write annotator batches.

Usage: python scripts/phase3/ner_gold_sample.py

Strata (seed 42, uniform within a stratum; body 40 to 5,000 characters so one issue is annotatable):
  A  no version/system template field, no "ERROR:" line    100
  B  no template field, has an "ERROR:" line (oversampled, entity is rare)    30
  C  has a version or system template field    70
The strata decide WHICH issues are drawn. No silver span is shown to annotators or used as a
pre-label. Output (private layer, gitignored):
  data/interim/ner/gold_sample.parquet           issue_number, year, stratum, text
  data/interim/ner/gold_batches/pilot.jsonl      10 issues (a random 10 of the 200)
  data/interim/ner/gold_batches/batch_{1..}.jsonl  the remaining 190 in batches of 38
  data/interim/ner/gold_batches/recheck.jsonl    30 of the 200 drawn at random, for a second pass
The texts are issue_number + normalised `ner_text`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.ner.gold import normalize_text
from triage.ner.silver import Extractor, load_classes, ner_text

OUT = Path("data/interim/ner")
SEED = 42
N = {"A": 100, "B": 30, "C": 70}


def main() -> None:
    df = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    df["year"] = pd.to_datetime(df["created_at"], utc=True).dt.year
    df["text"] = [normalize_text(ner_text(t, b)) for t, b in zip(df.title, df.body, strict=True)]
    blen = df["body"].fillna("").str.len()
    df = df[(blen >= 40) & (blen <= 5000)].copy()
    ex = Extractor(load_classes())
    template = np.array([bool(ex.fields(t)) for t in df["text"]])
    has_err = df["text"].str.contains(r"^(?:SCRIPT |USER )?ERROR:", regex=True, flags=8).to_numpy()
    stratum = np.where(template, "C", np.where(has_err, "B", "A"))
    df["stratum"] = stratum
    rng = np.random.default_rng(SEED)
    parts = []
    for k, n in N.items():
        pool = df[df["stratum"] == k]
        parts.append(pool.iloc[rng.choice(len(pool), n, replace=False)])
        print(f"stratum {k}: pool {len(pool)}, drawn {n}")
    s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s = s[["issue_number", "year", "stratum", "text"]]
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_parquet(OUT / "gold_sample.parquet")
    print(s.groupby("stratum").year.describe()[["min", "50%", "max"]])

    bd = OUT / "gold_batches"
    bd.mkdir(exist_ok=True)

    def write(name: str, rows: pd.DataFrame) -> None:
        with open(bd / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows.itertuples():
                f.write(json.dumps({"issue_number": int(r.issue_number), "text": r.text}) + "\n")

    write("pilot", s.iloc[:10])
    rest = s.iloc[10:]
    for i in range(5):
        write(f"batch_{i + 1}", rest.iloc[i * 38 : (i + 1) * 38])
    write("recheck", s.sample(30, random_state=SEED + 1))


if __name__ == "__main__":
    main()
