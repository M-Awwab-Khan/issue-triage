"""Phase 0: share of label events on pytorch/pytorch applied by bots vs humans, per creation month."""

from collections import Counter
from datetime import date

from triage.ingest.github import GitHubClient
from triage.ingest.label_actors import is_bot

Q = """query($s:String!){search(query:$s,type:ISSUE,first:100){nodes{...on Issue{
timelineItems(first:50,itemTypes:[LABELED_EVENT]){nodes{...on LabeledEvent{actor{login __typename}}}}}}}}"""
c = GitHubClient()
months = [(2025, m) for m in range(12, 13)] + [(2026, m) for m in range(1, 12)]
for y, m in months:
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    q = f"repo:pytorch/pytorch is:issue created:{y}-{m:02d}-01..{nxt.isoformat()} sort:created-asc"
    cnt: Counter[str] = Counter()
    for i in c.graphql(Q, {"s": q})["search"]["nodes"]:
        for e in i["timelineItems"]["nodes"]:
            a = e["actor"]
            if a:
                cnt["bot" if is_bot(a["login"], a["__typename"]) else "human"] += 1
    t = sum(cnt.values()) or 1
    print(f"{y}-{m:02d}  events {t:5d}  bot {cnt['bot'] / t:5.1%}")
