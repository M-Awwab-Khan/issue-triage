"""Phase 3.5: run the silver extractor over every issue; report coverage per year.

Usage: python scripts/phase3/ner_silver.py [--audit N]

Writes data/interim/ner/silver.parquet (private layer, gitignored): one row per span with
issue_number, label, start, end, source (offsets into `ner_text(title, body)`; the span text is not
stored, because error lines can contain paths). Prints, per creation year, the share of issues that
have each field (template presence) and the share with at least one span of each label.
`--audit N` prints N random span strings per label for a read-through (error lines are shortened and
paths masked; nothing is written for them).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from triage.ner.silver import LABELS, Extractor, load_classes, ner_text

OUT = Path("data/interim/ner")
PATH = re.compile(r"(?:[A-Za-z]:[\\/]|/home/|/Users/)[^\s\"']*")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", type=int, default=0)
    a = ap.parse_args()
    df = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    df["year"] = pd.to_datetime(df["created_at"], utc=True).dt.year
    ex = Extractor(load_classes())
    rows, has_version, has_system = [], [], []
    audit: dict[str, list[str]] = {k: [] for k in LABELS}
    rng = np.random.default_rng(42)
    for n, (num, title, body) in enumerate(
        zip(df["issue_number"], df["title"], df["body"], strict=True)
    ):
        doc = ner_text(title, body)
        fields = ex.fields(doc)
        has_version.append("version" in fields)
        has_system.append("system" in fields)
        spans = ex.extract(title, body)
        for s in spans:
            rows.append((int(num), s.label, s.start, s.end, s.source))
            if a.audit and rng.random() < 0.002:
                t = s.text(doc)
                audit[s.label].append(
                    PATH.sub("<path>", t[:70]) if s.label == "ERROR_MESSAGE" else t
                )
        if n % 10000 == 0:
            print(f"  {n}/{len(df)}", flush=True)
    spans_df = pd.DataFrame(rows, columns=["issue_number", "label", "start", "end", "source"])
    OUT.mkdir(parents=True, exist_ok=True)
    spans_df.to_parquet(OUT / "silver.parquet")

    present = pd.DataFrame(
        {"year": df["year"], "version_field": has_version, "system_field": has_system}
    )
    for label in LABELS:
        have = set(spans_df.loc[spans_df["label"] == label, "issue_number"])
        present[label] = df["issue_number"].isin(have).to_numpy()
    table = (present.groupby("year").mean() * 100).round(1)
    table.insert(0, "issues", present.groupby("year").size())
    print("\nShare of issues (%) per creation year with the field, and with at least one span:")
    print(table.to_string())
    overall = present.drop(columns="year").mean() * 100
    print("\nall years (%):", overall.round(1).to_dict())
    print("\nspans per label:", spans_df["label"].value_counts().to_dict())
    print("spans by source:", spans_df["source"].value_counts().to_dict())
    n_with_any = spans_df["issue_number"].nunique()
    print(
        f"issues with at least one span: {n_with_any} of {len(df)} ({100 * n_with_any / len(df):.1f}%)"
    )
    # among issues that HAVE the field, how often is something extracted?
    for field, labels in (
        ("version_field", ["VERSION"]),
        ("system_field", ["OS", "RENDERER", "GPU"]),
    ):
        sub = present[present[field]]
        print(
            f"given {field} ({len(sub)} issues): "
            + ", ".join(f"{k} {100 * sub[k].mean():.0f}%" for k in labels)
        )
    if a.audit:
        for label, items in audit.items():
            print(f"\n[{label}] {len(items)} samples:", items[: a.audit])


if __name__ == "__main__":
    main()
