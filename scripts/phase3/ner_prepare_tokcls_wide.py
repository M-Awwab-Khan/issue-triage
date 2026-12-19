"""NER round 2, step: relabel the round-1 training and validation issues with the WIDENED rules.

Usage: python scripts/phase3/ner_prepare_tokcls_wide.py

Same issues, same heading-drop coin as round 1 (read from kaggle37), only the silver labels change.
Writes data/interim/ner/kaggle38/ (private, gitignored):
  ner_train.parquet, ner_val.parquet   as in round 1, spans from the widened rules
  ner_gold.parquet                     issue_number, text, split ("dev" = round-1 gold 200,
                                       "test" = round-2 test 150): none is in train or val
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from triage.ner.gold import normalize_text
from triage.ner.silver import Extractor, load_classes
from triage.ner.tokcls import strip_headers

OUT = Path("data/interim/ner")


def main() -> None:
    ex = Extractor(load_classes(), wide=True)
    iss = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "title", "body"]
    ).set_index("issue_number")
    dest = OUT / "kaggle38"
    dest.mkdir(exist_ok=True)

    def clean(x: object) -> str:
        return "" if x is None or (isinstance(x, float) and x != x) else normalize_text(str(x))

    for name in ("train", "val"):
        old = pd.read_parquet(OUT / "kaggle37" / f"ner_{name}.parquet")
        rows = []
        for n, dropped in zip(old.issue_number, old.headers_dropped, strict=True):
            r = iss.loc[int(n)]
            title, body = clean(r.title), clean(r.body)
            spans = [(s.label, s.start, s.end) for s in ex.extract(title, body)]
            text = f"{title}\n\n{body}"
            if dropped:
                text, spans = strip_headers(text, spans)
            rows.append((int(n), text, json.dumps(spans), bool(dropped)))
        out = pd.DataFrame(rows, columns=["issue_number", "text", "spans", "headers_dropped"])
        out.to_parquet(dest / f"ner_{name}.parquet")
        counts = pd.Series([s[0] for x in out.spans for s in json.loads(x)]).value_counts()
        print(f"{name}: {len(out)} issues, spans per label {counts.to_dict()}")
    g1 = pd.read_parquet(OUT / "gold_sample.parquet")[["issue_number", "text"]].assign(split="dev")
    g2 = pd.read_parquet(OUT / "gold2_sample.parquet")[["issue_number", "text"]].assign(
        split="test"
    )
    gold = pd.concat([g1, g2], ignore_index=True)
    gold.to_parquet(dest / "ner_gold.parquet")
    ids = set(gold.issue_number)
    for name in ("train", "val"):
        if ids & set(pd.read_parquet(dest / f"ner_{name}.parquet").issue_number):
            raise SystemExit(f"a gold issue is in {name}: stop")
    print(f"gold: {len(g1)} dev + {len(g2)} test, none in train or val")


if __name__ == "__main__":
    main()
