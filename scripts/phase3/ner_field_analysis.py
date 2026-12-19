"""Phase 3.8, analysis added AFTER the pass rule was evaluated: where are the gold spans?

Usage: python scripts/phase3/ner_field_analysis.py

The rule extractor reads VERSION, OS, RENDERER and GPU only inside the version and system fields,
so a model trained on its output has no examples of the same entities written elsewhere. This
counts, for the gold spans of those four labels, how many lie inside such a field and how many
outside, and the share the rules and the model recover exactly in each group.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from triage.ner.gold import normalize_text
from triage.ner.silver import Extractor, load_classes

R = Path("data/interim/ner")
LABELS = ("VERSION", "OS", "RENDERER", "GPU")


def main() -> None:
    gold = json.load(open(R / "gold_spans_all.json", encoding="utf-8"))
    model = json.load(open(R / "kaggle37" / "pred_gold.json", encoding="utf-8"))
    s = pd.read_parquet(R / "gold_sample.parquet")
    text = dict(zip(s.issue_number.astype(str), s.text, strict=True))
    cols = ["issue_number", "title", "body"]
    iss = pd.read_parquet("data/processed/issues.parquet", columns=cols).set_index("issue_number")
    ex = Extractor(load_classes())
    res = {lab: {"in": [0, 0, 0], "out": [0, 0, 0]} for lab in LABELS}
    for n, sp in gold.items():
        fields = ex.fields(text[n])
        r = iss.loc[int(n)]
        t, b = (normalize_text("" if pd.isna(v) else str(v)) for v in (r.title, r.body))
        rules = {(x.label, x.start, x.end) for x in ex.extract(t, b)}
        mod = {(x[0], x[1], x[2]) for x in model[n]}
        for lab, a, b2 in sp:
            if lab in res:
                where = "in" if any(x <= a and b2 <= y for x, y in fields.values()) else "out"
                c = res[lab][where]
                c[0] += 1
                c[1] += (lab, a, b2) in rules
                c[2] += (lab, a, b2) in mod
    for lab, d in res.items():
        for where, (n, rr, mm) in d.items():
            print(
                f"{lab:9s} {where:3s} n={n:3d} rules {rr / max(n, 1):.2f} model {mm / max(n, 1):.2f}"
            )
    n_in = sum(d["in"][0] for d in res.values())
    n_out = sum(d["out"][0] for d in res.values())
    print(f"inside a field: {n_in}, outside: {n_out}")


if __name__ == "__main__":
    main()
