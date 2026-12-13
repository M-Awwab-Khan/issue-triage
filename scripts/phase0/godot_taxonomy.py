"""Phase 0: godotengine/godot label taxonomy per quarter (exact search counts; aggregates only).

Per quarter: issues created, share per type label, coverage of any type / any topic label.
Issues from the last 30 days are marked provisional because labels may not have arrived yet.
"""

import re
from pathlib import Path

from triage.ingest.github import GitHubClient

REPO = "godotengine/godot"
TYPES = ["bug", "enhancement", "discussion", "documentation"]
EXTRA = ["regression", "crash", "usability", "performance"]
QUARTERS = [
    (f"{y}-{a}-01", f"{y}-{b}-{d}")
    for y in (2024, 2025, 2026)
    for a, b, d in (("01", "03", "31"), ("04", "06", "30"), ("07", "09", "30"), ("10", "12", "31"))
]
S = "query($s:String!){search(query:$s,type:ISSUE){issueCount}}"
c = GitHubClient()


def n(extra: str, lo: str, hi: str) -> int:
    q = f"repo:{REPO} is:issue created:{lo}..{hi} {extra}".strip()
    return int(c.graphql(S, {"s": q})["search"]["issueCount"])


# topic labels from the label listing produced earlier (scripts/phase0/godot_labels.py)
txt = Path(__file__).with_name("godot_topics.txt")
topics = [t for t in re.findall(r"topic:[a-z0-9]+", txt.read_text())] if txt.exists() else []
topics = [t for t in topics if t not in ("topic:visualscript", "topic:codestyle", "topic:tests")]
or_topics = "label:" + ",".join(f'"{t}"' for t in topics)
or_types = "label:" + ",".join(f'"{t}"' for t in TYPES)

for lo, hi in QUARTERS:
    tot = n("", lo, hi)
    if tot == 0:
        continue
    cnt = {t: n(f'label:"{t}"', lo, hi) for t in TYPES + EXTRA}
    any_type = n(or_types, lo, hi)
    any_topic = n(or_topics, lo, hi) if topics else -1
    tp = {t: n(f'label:"{t}"', lo, hi) for t in topics}
    top = sorted(tp.items(), key=lambda kv: -kv[1])[:6]
    shares = " ".join(f"{t} {cnt[t] / tot:.0%}" for t in TYPES + EXTRA)
    print(
        f"{lo[:7]}..{hi[:7]} n={tot} | any type {any_type / tot:.0%} | any topic {any_topic / tot:.0%} | {shares}"
    )
    print("    top topics:", ", ".join(f"{t.removeprefix('topic:')} {v / tot:.0%}" for t, v in top))
