"""Phase 0: what are the issues with no type label at the 3-day cutoff? (aggregates only)

Scope: issues created 2021-01-01 or later whose labels are settled and that have no conflicting
types. Groups: `none` (no type at the cutoff) vs `typed` (exactly one type). For each group:
state and close reason, closed within the window, comment count, body length, template use,
current (today's) labels, and for `none` whether a type was added after the cutoff.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from triage.data.clean import stream_raw_parquet
from triage.data.mapping import load_mapping
from triage.data.schemas import load_processed
from triage.eda.metrics import template_used

ROOT = Path(".")
mapping = load_mapping(ROOT / "configs/label_mapping.yaml")
df = load_processed(ROOT / "data/processed/issues.parquet", mapping)
df = df[(df["created_at"] >= "2021-01-01") & df["labels_settled"] & ~df["type_conflict"]].copy()
df["group"] = np.where(df["type"].isna(), "none", "typed")
group = dict(zip(df["issue_number"], df["group"], strict=True))
cutoff = dict(zip(df["issue_number"], df["cutoff_at"], strict=True))
print(
    f"issues: {len(df):,} | none {int((df['group'] == 'none').sum()):,} "
    f"({(df['group'] == 'none').mean():.1%}) | typed {int((df['group'] == 'typed').sum()):,}"
)

rows = []
now_labels: dict[str, Counter[str]] = {"none": Counter(), "typed": Counter()}
for node in stream_raw_parquet(ROOT / "data/raw/issues.parquet"):
    g = group.get(node["number"])
    if g is None:
        continue
    labels = {x["name"] for x in node["labels"]["nodes"]}
    types_now = [t for t in mapping.types if t in labels]
    closed = pd.Timestamp(node["closedAt"]) if node["closedAt"] else None
    created = pd.Timestamp(node["createdAt"])
    body = node["body"] or ""
    rows.append(
        {
            "group": g,
            "year": created.year,
            "state": node["state"],
            "reason": node["stateReason"] or "OPEN",
            "closed_within_window": closed is not None and closed <= cutoff[node["number"]],
            "closed_within_1d": closed is not None and (closed - created).total_seconds() <= 86400,
            "comments": node["comments"]["totalCount"],
            "body_chars": len(body),
            "template": template_used(body),
            "type_now": "one" if len(types_now) == 1 else ("conflict" if types_now else "none"),
            "has_area_now": any(a in labels for a in mapping.areas),
        }
    )
    now_labels[g].update(labels - set(mapping.types))
d = pd.DataFrame(rows)

print("\n-- share by state and close reason (within group) --")
print(
    (d.groupby("group")["reason"].value_counts(normalize=True).unstack(fill_value=0) * 100)
    .round(1)
    .to_string()
)
print("\n-- closed within the 3-day window / within 1 day (share) --")
print(
    (d.groupby("group")[["closed_within_window", "closed_within_1d"]].mean() * 100)
    .round(1)
    .to_string()
)
print("\n-- comments (median, mean) and body chars (median); template share --")
print(
    d.groupby("group")
    .agg(
        comments_median=("comments", "median"),
        comments_mean=("comments", "mean"),
        body_median=("body_chars", "median"),
        template=("template", "mean"),
    )
    .round(2)
    .to_string()
)

none = d[d["group"] == "none"]
print("\n-- 'none' issues: type today (did a type arrive after day 3?) --")
print((none["type_now"].value_counts(normalize=True) * 100).round(1).to_string())
print("\n-- 'none' issues with an area label today (share):", f"{none['has_area_now'].mean():.1%}")

still = none[none["type_now"] == "none"]
print(f"\nstill no type today: {len(still):,} ({len(still) / len(none):.1%} of none)")
print("   by reason:", (still["reason"].value_counts(normalize=True) * 100).round(1).to_dict())
print(
    "   closed within 1 day:",
    f"{still['closed_within_1d'].mean():.1%}",
    "| zero comments:",
    f"{(still['comments'] == 0).mean():.1%}",
)

print(
    "\n-- by year: share of issues with no type at cutoff; of those, share that gained a type later --"
)
yr = d.assign(none=d["group"] == "none")
by = yr.groupby("year").apply(
    lambda x: pd.Series(
        {
            "none_share": x["none"].mean(),
            "gained_later": ((x["type_now"] == "one") & x["none"]).sum() / max(x["none"].sum(), 1),
        }
    ),
    include_groups=False,
)
print((by * 100).round(1).to_string())

print("\n-- top non-type labels today, share of issues in group --")
for g in ("none", "typed"):
    n = int((d["group"] == g).sum())
    print(g, [(k, f"{v / n:.1%}") for k, v in now_labels[g].most_common(8)])
