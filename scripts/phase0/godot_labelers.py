"""Phase 0: how concentrated is godot labeling per quarter? (aggregates only)

Samples the first 60 issues created in each quarter (created-asc, so biased to quarter start),
counts type/topic label events by actor. Events by the issue author within 60 s are excluded.
"""

import re
from collections import Counter
from datetime import datetime

from triage.ingest.github import GitHubClient

LAB = re.compile(r"^(topic:|bug$|enhancement$|discussion$|documentation$)")
Q = """query($s:String!){search(query:$s,type:ISSUE,first:60){nodes{...on Issue{createdAt author{login}
timelineItems(first:50,itemTypes:[LABELED_EVENT]){nodes{...on LabeledEvent{createdAt actor{login}
label{name}}}}}}}}"""
c = GitHubClient()
for y in (2024, 2025, 2026):
    for a, b, d in (("01", "03", "31"), ("04", "06", "30"), ("07", "09", "30"), ("10", "12", "13")):
        q = f"repo:godotengine/godot is:issue created:{y}-{a}-01..{y}-{b}-{d} sort:created-asc"
        cnt: Counter[str] = Counter()
        for i in c.graphql(Q, {"s": q})["search"]["nodes"]:
            t0 = datetime.fromisoformat(i["createdAt"])
            author = (i["author"] or {}).get("login")
            for e in i["timelineItems"]["nodes"]:
                act = (e["actor"] or {}).get("login")
                dt = (datetime.fromisoformat(e["createdAt"]) - t0).total_seconds()
                if act and LAB.search(e["label"]["name"]) and not (act == author and dt <= 60):
                    cnt[act] += 1
        t = sum(cnt.values())
        top = cnt.most_common(3)
        print(
            f"{y}-{a}: events {t:4d} | actors {len(cnt):2d} | top1 {top[0][1] / t:4.0%} "
            f"| top3 {sum(v for _, v in top) / t:4.0%} | {[k for k, _ in top]}"
        )
