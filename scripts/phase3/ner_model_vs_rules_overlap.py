"""NER round 2, analysis added AFTER rule R2 was evaluated: where do the model and the rules differ?

Usage: python scripts/phase3/ner_model_vs_rules_overlap.py

On the 150 test issues (exact match): of the spans only the widened rules predict, how many are in
the gold set; the same for spans only the model predicts; and how many gold spans each system
finds that the other misses. This shows whether the model adds correct entities the rules lack
(a reason to combine them) or only copies the rules with extra errors.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from triage.ner.gold import drop_value_types, normalize_text
from triage.ner.silver import Extractor, load_classes

ROOT = Path("data/interim/ner")


def main() -> None:
    s2 = pd.read_parquet(ROOT / "gold2_sample.parquet")
    text = dict(zip(s2.issue_number.astype(str), s2.text, strict=True))
    gold: dict[str, set] = {}
    for i in range(1, 5):
        for n, sp in json.load(
            open(ROOT / "gold_spans" / f"gold2_{i}.json", encoding="utf-8")
        ).items():
            gold[n] = {tuple(x) for x in drop_value_types(text[n], sp)}
    model = {
        k: {tuple(x) for x in v}
        for k, v in json.load(
            open(ROOT / "kaggle38" / "pred_gold_wide.json", encoding="utf-8")
        ).items()
    }
    cols = ["issue_number", "title", "body"]
    iss = pd.read_parquet("data/processed/issues.parquet", columns=cols).set_index("issue_number")
    ex = Extractor(load_classes(), wide=True)
    c: Counter[str] = Counter()
    by_label: dict[str, Counter[str]] = {}
    for n in gold:
        r = iss.loc[int(n)]
        t, b = (normalize_text("" if pd.isna(x) else str(x)) for x in (r.title, r.body))
        rules = {(s.label, s.start, s.end) for s in ex.extract(t, b)}
        m, g = model[n], gold[n]
        for name, a, _other in (("rules_only", rules - m, m), ("model_only", m - rules, rules)):
            for sp in a:
                c[f"{name}_total"] += 1
                c[f"{name}_in_gold"] += sp in g
                by_label.setdefault(sp[0], Counter())[f"{name}_total"] += 1
                by_label[sp[0]][f"{name}_in_gold"] += sp in g
        c["both_in_gold"] += len(rules & m & g)
        c["both_total"] += len(rules & m)
        c["gold_total"] += len(g)
        c["gold_found_by_rules_only"] += len((g & rules) - m)
        c["gold_found_by_model_only"] += len((g & m) - rules)
        c["gold_found_by_neither"] += len(g - rules - m)
    for k in sorted(c):
        print(f"{k:28s} {c[k]}")
    for name in ("rules_only", "model_only"):
        print(f"{name}: {c[name + '_in_gold']} of {c[name + '_total']} are gold spans")
    print("by label (in gold / total):")
    for lab, cc in sorted(by_label.items()):
        print(
            f"  {lab:14s} rules-only {cc['rules_only_in_gold']}/{cc['rules_only_total']}"
            f"  model-only {cc['model_only_in_gold']}/{cc['model_only_total']}"
        )


if __name__ == "__main__":
    main()
