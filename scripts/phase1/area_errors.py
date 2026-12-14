"""Phase 1: hand-read area errors (validation folds only). Reproducible sample plus the tags from the reading.

Needs the saved predictions from scripts/phase1/area_check.py. The sample is 30 random top-1 misses (the
top-scored area is not a true area) plus up to 10 issues each where core, platforms or thirdparty is a true
area but was not predicted (seed 42). The tags are one reader's judgement of the title and the first ~260
characters of the body; they were not verified by a maintainer.

Tags: ambiguous (the prediction, or another area, is also defensible: labels are incomplete or overlap),
model-miss (the text clearly names the area, e.g. Android, macOS, HTML5, C#), resolution-label (the label records
a cause found after triage, such as a driver or browser bug, so it cannot be read from the report),
label-questionable (the true label looks off), needs-context (title only or empty body).

Usage: python scripts/phase1/area_errors.py            # tally of the tags
       python scripts/phase1/area_errors.py 0 10       # also print rows 0-9 (raw issue text; never commit the output)
"""

import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
ROOT = Path("data/interim/predictions/area_check")
pr = pd.read_parquet(ROOT / "lr_balanced__2016-01-01.parquet")
df = pr.merge(
    pd.read_parquet("data/processed/issues.parquet"), on="issue_number", validate="one_to_one"
)
df["true"] = df["true"].apply(list)
df["pred"] = df["pred"].apply(list)

miss1 = df[[t not in tr for t, tr in zip(df.top, df.true, strict=True)]]
parts = [("top1-miss", miss1.sample(30, random_state=42))]
for area in ["topic:core", "topic:platforms", "topic:thirdparty"]:
    m = df[[area in t and area not in p for t, p in zip(df.true, df.pred, strict=True)]]
    parts.append((area + "-missed", m.sample(10, random_state=42)))
sample = (
    pd.concat([g.assign(group=n) for n, g in parts])
    .drop_duplicates("issue_number")
    .reset_index(drop=True)
)

GROUPS = {  # sample row index -> tag
    "ambiguous": [0, 3, 4, 7, 8, 9, 11, 15, 17, 18, 19, 20, 21, 22, 24, 26, 28, 29]
    + [30, 31, 32, 33, 35, 36, 37, 38, 39, 41, 57],
    "model-miss": [1, 2, 5, 6, 10, 12, 16, 23, 25, 27] + [34, 40, 42, 44, 47, 48, 49, 50],
    "resolution-label": [52, 53, 54, 55, 56, 58],
    "label-questionable": [13, 45],
    "needs-context": [14, 43, 46, 51],
}
tags = {i: t for t, idx in GROUPS.items() for i in idx}
if sorted(tags) != list(range(len(sample))):
    raise SystemExit("every sample row needs exactly one tag")
sample["tag"] = pd.Series(tags)

print(f"{len(sample)} rows from {len(df):,} validation rows ({len(miss1):,} top-1 misses)\n")
print(pd.crosstab(sample.group, sample.tag, margins=True))


def body(text: str | None, n: int = 260) -> str:
    text = re.sub(
        r"### (Tested versions|System information|Godot version)\s*.*?(?=###)",
        "",
        text or "",
        flags=re.S,
    )
    return re.sub(r"\s+", " ", re.sub(r"!\[[^\]]*\]\([^)]*\)|https?://\S+", "", text))[:n]


if len(sys.argv) == 3:
    for i in range(int(sys.argv[1]), min(int(sys.argv[2]), len(sample))):
        r = sample.iloc[i]
        print(f"[{i}] {r.tag} true={r.true} pred={r.pred} | {r.title}\n    {body(r.body)}")
