"""Phase 0: which labels do bots vs humans apply on home-assistant/core, and how are duplicates marked."""

from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

from triage.ingest.github import GitHubClient
from triage.ingest.label_actors import is_bot

c = GitHubClient()
Q = """query($c:String){repository(owner:"home-assistant",name:"core"){issues(first:50,after:$c,
orderBy:{field:CREATED_AT,direction:DESC}){pageInfo{hasNextPage endCursor}nodes{createdAt state stateReason
timelineItems(first:50,itemTypes:[LABELED_EVENT]){nodes{...on LabeledEvent{createdAt actor{login __typename}label{name}}}}}}}}"""
cut = datetime.now(UTC) - timedelta(days=30)
by_actor = defaultdict(Counter)
cur = None
n = 0
reasons = Counter()
lat = defaultdict(list)
while n < 600:
    d = c.graphql(Q, {"c": cur})["repository"]["issues"]
    for i in d["nodes"]:
        t0 = datetime.fromisoformat(i["createdAt"])
        if t0 > cut:
            continue
        n += 1
        reasons[i["stateReason"]] += 1
        for e in i["timelineItems"]["nodes"]:
            a = e["actor"]
            if not a:
                continue
            kind = "bot:" + a["login"] if is_bot(a["login"], a["__typename"]) else "human"
            by_actor[kind][e["label"]["name"]] += 1
    if not d["pageInfo"]["hasNextPage"]:
        break
    cur = d["pageInfo"]["endCursor"]
print("issues", n, "stateReasons", dict(reasons))
for k, cnt in by_actor.items():
    print("\n", k, sum(cnt.values()))
    print("  ", cnt.most_common(14))
for lab in ["duplicate", "bug", "integration: zha"]:
    r = c.graphql(
        "query($s:String!){search(query:$s,type:ISSUE){issueCount}}",
        {"s": f'repo:home-assistant/core is:issue label:"{lab}"'},
    )
    print(lab, r["search"]["issueCount"])
r = c.graphql(
    "query($s:String!){search(query:$s,type:ISSUE){issueCount}}",
    {"s": "repo:home-assistant/core is:issue is:closed reason:duplicate"},
)
print("closed as duplicate (stateReason)", r["search"]["issueCount"])
r = c.graphql(
    "query($s:String!){search(query:$s,type:ISSUE){issueCount}}",
    {"s": 'repo:home-assistant/core is:issue is:closed "duplicate of" in:comments'},
)
print("closed w/ 'duplicate of' in comments", r["search"]["issueCount"])
