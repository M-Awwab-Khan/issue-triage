"""Phase 3.6 step 3: assemble the gold set, report agreement of the recheck pass, export Label Studio.

Usage: python scripts/phase3/ner_gold_assemble.py

Reads gold_spans/{pilot,batch_1..5,recheck}.json. Writes (private layer, data/interim/ner/):
  gold_all.json            200 tasks for Label Studio (spans as annotations, to be reviewed)
  gold_spans_all.json      {issue_number: [[label, start, end], ...]} first-pass spans
Prints counts per label and per stratum, and the agreement between the first pass and the
independent second pass on the 30 re-annotated issues: entity-level F1 (exact span and label), the
same ignoring the label, and Cohen's kappa over characters (label or none). Both passes are by the
same model with the same guide, so this is self-consistency, not inter-annotator agreement.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from triage.ner.gold import LABELS

ROOT = Path("data/interim/ner")


VALUE_TYPES = {
    "Vector2",
    "Vector3",
    "Vector2i",
    "Rect2",
    "Color",
    "Transform2D",
    "Transform3D",
    "Basis",
    "Quaternion",
    "AABB",
    "Plane",
    "String",
    "Array",
    "Dictionary",
    "Object",
    "Variant",
}  # guide ruling: built-in value types are not COMPONENT (annotators were inconsistent)


def load(name: str) -> dict[str, list[list]]:
    """Spans per issue; COMPONENT spans on built-in value types are removed (guide ruling)."""
    raw = json.load(open(ROOT / "gold_spans" / f"{name}.json", encoding="utf-8"))
    sample = pd.read_parquet(ROOT / "gold_sample.parquet")
    text = dict(zip(sample.issue_number.astype(str), sample.text, strict=True))
    return {
        n: [s for s in sp if not (s[0] == "COMPONENT" and text[n][s[1] : s[2]] in VALUE_TYPES)]
        for n, sp in raw.items()
    }


def prf(a: set, b: set) -> tuple[float, float, float]:
    tp = len(a & b)
    p = tp / len(b) if b else 1.0
    r = tp / len(a) if a else 1.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def kappa(first: list[list], second: list[list], n: int) -> float:
    def chars(spans: list[list]) -> list[str]:
        v = ["O"] * n
        for label, a, b in spans:
            v[a:b] = [label] * (b - a)
        return v

    x, y = chars(first), chars(second)
    po = sum(i == j for i, j in zip(x, y, strict=True)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy.get(k, 0) for k in cx) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    first: dict[str, list[list]] = {}
    for name in ["pilot", *[f"batch_{i}" for i in range(1, 6)]]:
        first.update(load(name))
    sample = pd.read_parquet(ROOT / "gold_sample.parquet")
    text = dict(zip(sample.issue_number.astype(str), sample.text, strict=True))
    stratum = dict(zip(sample.issue_number.astype(str), sample.stratum, strict=True))
    if set(first) != set(text):
        raise SystemExit(f"annotated {len(first)} issues, sample has {len(text)}")
    print(f"issues {len(first)}")
    c: Counter[str] = Counter(label for sp in first.values() for label, _, _ in sp)
    print("spans per label:", {k: c[k] for k in LABELS}, "total", sum(c.values()))
    print("issues with at least one span, per label:")
    for lab in LABELS:
        print(f"  {lab:14s} {sum(any(s[0] == lab for s in sp) for sp in first.values())}")
    print("issues with no span:", sum(not sp for sp in first.values()))
    print("per stratum (issues, spans):")
    for k in "ABC":
        ids = [i for i in first if stratum[i] == k]
        print(f"  {k}: {len(ids)}, {sum(len(first[i]) for i in ids)}")

    from triage.ner import gold

    with open(ROOT / "gold_spans_all.json", "w", encoding="utf-8") as f:
        json.dump(first, f, ensure_ascii=False)
    tasks = [
        gold.to_label_studio(int(i), text[i], [tuple(s) for s in first[i]], who="claude-sonnet-5-5")
        for i in sorted(first, key=int)
    ]
    with open(ROOT / "gold_all.json", "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False)
    print(f"wrote {ROOT / 'gold_all.json'} ({len(tasks)} tasks)")

    if not (ROOT / "gold_spans" / "recheck.json").exists():
        return
    second = load("recheck")
    ids = sorted(second)
    exact_a = {(i, *map(tuple, [s])) for i in ids for s in first[i]}
    exact_b = {(i, *map(tuple, [s])) for i in ids for s in second[i]}
    p, r, f1 = prf(exact_a, exact_b)
    print(f"\nrecheck on {len(ids)} issues: first pass {len(exact_a)} spans, second {len(exact_b)}")
    print(f"  exact span+label: precision {p:.3f} recall {r:.3f} F1 {f1:.3f} (second vs first)")
    ign_a = {(i, s[1], s[2]) for i in ids for s in first[i]}
    ign_b = {(i, s[1], s[2]) for i in ids for s in second[i]}
    print(f"  span only (label ignored): F1 {prf(ign_a, ign_b)[2]:.3f}")
    for lab in LABELS:
        a = {x for x in exact_a if x[1][0] == lab}
        b = {x for x in exact_b if x[1][0] == lab}
        if a or b:
            print(f"  {lab:14s} first {len(a):3d} second {len(b):3d} F1 {prf(a, b)[2]:.3f}")
    tot_chars = sum(len(text[i]) for i in ids)
    k = sum(len(text[i]) * kappa(first[i], second[i], len(text[i])) for i in ids) / tot_chars
    print(f"  character-level kappa (length-weighted mean over issues): {k:.3f}")
    miss = [(i, s) for i, s in exact_a - exact_b]
    print(f"  in first only: {len(miss)}; in second only: {len(exact_b - exact_a)}")


if __name__ == "__main__":
    main()
