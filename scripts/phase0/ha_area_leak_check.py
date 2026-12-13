"""Phase 0: is the bot-applied `integration:` label recoverable from the issue form fields?

Prints aggregate rates only; no issue text is stored or printed.
"""

import re
from datetime import UTC, datetime, timedelta

from triage.ingest.github import GitHubClient

Q = """query($c:String){repository(owner:"home-assistant",name:"core"){issues(first:50,after:$c,
orderBy:{field:CREATED_AT,direction:DESC}){pageInfo{hasNextPage endCursor}nodes{createdAt body
timelineItems(first:30,itemTypes:[LABELED_EVENT]){nodes{...on LabeledEvent{actor{login __typename}label{name}}}}}}}}"""
NAME = re.compile(r"### Integration causing the issue\s+(.*?)\s+###", re.S)
LINK = re.compile(r"home-assistant\.io/integrations/([a-z0-9_]+)")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


c = GitHubClient()
cut = datetime.now(UTC) - timedelta(days=30)
cur, seen = None, 0
tally = dict(total=0, template=0, bot_area=0, link_match=0, name_match=0, either=0, none=0)
while seen < 800:
    d = c.graphql(Q, {"c": cur})["repository"]["issues"]
    for i in d["nodes"]:
        if datetime.fromisoformat(i["createdAt"]) > cut:
            continue
        seen += 1
        tally["total"] += 1
        body = i["body"] or ""
        if "### Integration causing the issue" not in body:
            continue
        tally["template"] += 1
        labels = {
            e["label"]["name"].removeprefix("integration: ")
            for e in i["timelineItems"]["nodes"]
            if e["actor"]
            and e["actor"]["login"] == "home-assistant"
            and e["label"]["name"].startswith("integration: ")
        }
        if not labels:
            continue
        tally["bot_area"] += 1
        m = NAME.search(body)
        link = LINK.search(body)
        by_link = bool(link and link.group(1) in {norm(x) for x in labels} | labels)
        by_name = bool(m and norm(m.group(1)) in {norm(x) for x in labels})
        tally["link_match"] += by_link
        tally["name_match"] += by_name
        tally["either"] += by_link or by_name
        tally["none"] += not (by_link or by_name)
    if not d["pageInfo"]["hasNextPage"]:
        break
    cur = d["pageInfo"]["endCursor"]
print(tally)
ba = tally["bot_area"] or 1
print(f"template share of issues: {tally['template'] / tally['total']:.1%}")
print(f"bot area label recoverable from form (link or name): {tally['either'] / ba:.1%}")
print(f"  via link {tally['link_match'] / ba:.1%}, via name {tally['name_match'] / ba:.1%}")
