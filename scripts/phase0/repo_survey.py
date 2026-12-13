"""Phase 0: survey candidate repos for volume, label provenance, type labels and duplicates.

Usage: python scripts/phase0/repo_survey.py owner/name [owner/name ...]
Prints aggregates only; no issue text is stored or printed.
"""

import re
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta

from triage.ingest.github import GitHubClient, GitHubError
from triage.ingest.label_actors import is_bot

TYPE = re.compile(
    r"(^|[\s:/_-])(bug|feature|feature request|enhancement|question|docs?|documentation|"
    r"regression|crash|c-bug|c-enhancement|a-docs|kind/\w+|type[:/ ]\s*\w+)($|[\s_-])",
    re.I,
)
Q = """query($o:String!,$n:String!,$c:String){repository(owner:$o,name:$n){issues(first:50,after:$c,
orderBy:{field:CREATED_AT,direction:DESC}){pageInfo{hasNextPage endCursor}nodes{createdAt
timelineItems(first:50,itemTypes:[LABELED_EVENT]){nodes{...on LabeledEvent{actor{login __typename}label{name}}}}}}}}"""
S = "query($s:String!){search(query:$s,type:ISSUE){issueCount}}"


def count(c: GitHubClient, q: str) -> int:
    return int(c.graphql(S, {"s": q})["search"]["issueCount"])


def survey(c: GitHubClient, repo: str, target: int = 200) -> None:
    o, n = repo.split("/")
    since = (datetime.now(UTC) - timedelta(days=30)).strftime("%Y-%m-%d")
    vol = count(c, f"repo:{repo} is:issue created:>={since}") / 30
    cut = datetime.now(UTC) - timedelta(days=30)
    ev: Counter[str] = Counter()
    tev: Counter[str] = Counter()
    bots: Counter[str] = Counter()
    actors: Counter[str] = Counter()
    humans: Counter[str] = Counter()
    seen = labeled = typed = 0
    cur = None
    while seen < target:
        d = c.graphql(Q, {"o": o, "n": n, "c": cur})["repository"]["issues"]
        for i in d["nodes"]:
            if datetime.fromisoformat(i["createdAt"]) > cut:
                continue
            seen += 1
            evs = [e for e in i["timelineItems"]["nodes"] if e["actor"]]
            labeled += bool(evs)
            has_type = False
            for e in evs:
                a, name = e["actor"], e["label"]["name"]
                k = "bot" if is_bot(a["login"], a["__typename"]) else "human"
                ev[k] += 1
                actors[f"{a['login']}({a['__typename']})"] += 1
                (bots if k == "bot" else humans)[name] += 1
                if TYPE.search(name):
                    tev[k] += 1
                    has_type = True
            typed += has_type
        if not d["pageInfo"]["hasNextPage"]:
            break
        cur = d["pageInfo"]["endCursor"]
    dup_reason = count(c, f"repo:{repo} is:issue is:closed reason:duplicate")
    dup_text = count(c, f'repo:{repo} is:issue is:closed "duplicate of" in:comments')
    t = sum(ev.values()) or 1
    tt = sum(tev.values())
    print(
        f"\n{repo}: {vol:.1f}/day | sample {seen} issues, {labeled / max(seen, 1):.0%} labeled"
        f" | label events {t}, bot {ev['bot'] / t:.0%}"
        f" | issues w/ type label {typed / max(seen, 1):.0%}"
        f" (type events bot {tev['bot']}, human {tev['human']}, of {tt})"
        f" | dup: reason {dup_reason}, text {dup_text}"
    )
    print("  actors:", actors.most_common(4))
    print("  human top:", humans.most_common(6))
    print("  bot top:  ", bots.most_common(4))


if __name__ == "__main__":
    c = GitHubClient()
    for r in sys.argv[1:]:
        try:
            survey(c, r)
        except (GitHubError, KeyError, TypeError) as e:
            print(f"\n{r}: skipped ({type(e).__name__})")
