"""NER round 2, development tool: narrow vs widened rules on the DEVELOPMENT set (round-1 gold).

Usage: python scripts/phase3/ner_rules_dev.py [--show N]

The 200 round-1 gold issues are the development set for the widened rules (decisions.md,
2026-12-19): scores here are for debugging and are NOT evidence. `--show N` prints up to N false
positives and N missed spans per label for the widened rules (short entity strings only), so a
precision bug can be found. The fresh test set is never read by this script.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from triage.ner import evaluate as ev
from triage.ner.gold import normalize_text
from triage.ner.silver import Extractor, load_classes

ROOT = Path("data/interim/ner")
FOUR = ("VERSION", "OS", "RENDERER", "GPU")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    gold = {
        k: [(s[0], s[1], s[2]) for s in v]
        for k, v in json.load(open(ROOT / "gold_spans_all.json", encoding="utf-8")).items()
    }
    text = dict(
        zip(
            *(
                pd.read_parquet(ROOT / "gold_sample.parquet")[c].astype(
                    str if c == "issue_number" else object
                )
                for c in ("issue_number", "text")
            ),
            strict=True,
        )
    )
    iss = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "title", "body"]
    ).set_index("issue_number")
    classes = load_classes()
    narrow, wide = Extractor(classes), Extractor(classes, wide=True)
    preds: dict[str, dict[str, list]] = {"narrow": {}, "wide": {}}
    for n in gold:
        r = iss.loc[int(n)]
        t, b = (normalize_text("" if pd.isna(x) else str(x)) for x in (r.title, r.body))
        for name, ex in (("narrow", narrow), ("wide", wide)):
            preds[name][n] = [(s.label, s.start, s.end) for s in ex.extract(t, b)]
    for name in preds:
        _, arr = ev.counts_table(gold, preds[name], "exact")
        p, r, f = ev.prf(*arr.sum(axis=(0, 1)))
        print(f"{name:7s} all labels P {p:.3f} R {r:.3f} F1 {f:.3f}")
        for label in ev.LABELS:
            k = ev.LABELS.index(label)
            pl, rl, fl = ev.prf(*arr[:, k].sum(axis=0))
            print(f"   {label:14s} P {pl:.2f} R {rl:.2f} F1 {fl:.2f}")
    if a.show:
        fp: dict[str, list[str]] = defaultdict(list)
        fn: dict[str, list[str]] = defaultdict(list)
        for n in gold:
            g, w = set(gold[n]), set(preds["wide"][n])
            for lab, s, e in w - g:
                if lab in FOUR:
                    fp[lab].append(text[n][max(0, s - 12) : e + 12].replace("\n", " "))
            for lab, s, e in g - w:
                if lab in FOUR:
                    fn[lab].append(text[n][s:e])
        for lab in FOUR:
            print(f"\n{lab} false positives ({len(fp[lab])}):")
            for x in fp[lab][: a.show]:
                print("   ", x)
            print(f"{lab} missed ({len(fn[lab])}):")
            for x in fn[lab][: a.show]:
                print("   ", x)


if __name__ == "__main__":
    main()
