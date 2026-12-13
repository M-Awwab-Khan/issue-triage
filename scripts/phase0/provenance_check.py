"""Phase 0: for each repo, who applies type/area labels, when, and is the area derivable from the body?

Usage: python scripts/phase0/provenance_check.py owner/name [...]

Template-applied = label added by the issue author within 60 s of creation (what GitHub
issue-template `labels:` produce). Prints aggregates only; no issue text is stored.
Body-derivability: share of area labels whose name token appears in the issue body, versus a
baseline pairing each issue with another issue's area label (so common words don't inflate it).
Limitation: GraphQL `body` is the current body, which may have been edited after creation.
"""

import random
import re
import statistics
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

from triage.ingest.github import GitHubClient
from triage.ingest.label_actors import is_bot

TYPE = re.compile(
    r"(^|[\s:/_-])(bug|feature|feature request|enhancement|question|docs?|documentation|"
    r"regression|crash|c-bug|c-enhancement|a-docs|kind/\w+|type[:/ ]\s*\w+)($|[\s_-])",
    re.I,
)
AREA = {
    "godotengine/godot": re.compile(r"^topic:"),
    "rust-lang/rust": re.compile(r"^T-"),
    "flutter/flutter": re.compile(r"^(team-|platform-|framework$|engine$)"),
    "microsoft/PowerToys": re.compile(r"^Product-"),
}
PREFIX = re.compile(r"^(topic:|T-|team-|platform-|Product-)")
TEMPLATE_WINDOW_S = 60
Q = """query($o:String!,$n:String!,$c:String){repository(owner:$o,name:$n){issues(first:40,after:$c,
orderBy:{field:CREATED_AT,direction:DESC}){pageInfo{hasNextPage endCursor}nodes{createdAt body
author{login} timelineItems(first:50,itemTypes:[LABELED_EVENT]){nodes{...on LabeledEvent{createdAt
actor{login __typename}label{name}}}}}}}}"""


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def pct(x: float, n: int) -> str:
    return f"{x / n:.0%}" if n else "n/a"


def hours(xs: list[float]) -> str:
    if not xs:
        return "n/a"
    xs = sorted(xs)
    return f"median {statistics.median(xs):.1f}h, p90 {xs[int(0.9 * (len(xs) - 1))]:.1f}h (n={len(xs)})"


def analyse(c: GitHubClient, repo: str, target: int = 240) -> None:
    o, n = repo.split("/")
    cut = datetime.now(UTC) - timedelta(days=30)
    area_re = AREA[repo]
    kinds = {"type": TYPE, "area": area_re}
    stat: dict[str, dict[str, Any]] = {
        k: {
            "tpl": 0,
            "bot": 0,
            "other": 0,
            "actors": Counter(),
            "first": [],
            "iss_tpl_only": 0,
            "iss": 0,
            "iss_later": 0,
        }
        for k in kinds
    }
    area_pairs: list[tuple[str, str]] = []
    seen, cur = 0, None
    while seen < target:
        d = c.graphql(Q, {"o": o, "n": n, "c": cur})["repository"]["issues"]
        for i in d["nodes"]:
            t0 = datetime.fromisoformat(i["createdAt"])
            if t0 > cut:
                continue
            seen += 1
            author = (i["author"] or {}).get("login")
            for k, rx in kinds.items():
                tpl = later = 0
                firsts: list[float] = []
                for e in i["timelineItems"]["nodes"]:
                    a, name = e["actor"], e["label"]["name"]
                    if not a or not rx.search(name):
                        continue
                    dt = (datetime.fromisoformat(e["createdAt"]) - t0).total_seconds()
                    st = stat[k]
                    if a["login"] == author and dt <= TEMPLATE_WINDOW_S:
                        st["tpl"] += 1
                        tpl += 1
                    else:
                        group = "bot" if is_bot(a["login"], a["__typename"]) else "other"
                        st[group] += 1
                        st["actors"][f"{a['login']}"] += 1
                        later += 1
                        firsts.append(dt / 3600)
                    if k == "area":
                        area_pairs.append((name, i["body"] or ""))
                if tpl or later:
                    stat[k]["iss"] += 1
                    stat[k]["iss_tpl_only"] += bool(tpl and not later)
                    stat[k]["iss_later"] += bool(later)
                if firsts:
                    stat[k]["first"].append(min(firsts))
        if not d["pageInfo"]["hasNextPage"]:
            break
        cur = d["pageInfo"]["endCursor"]
    print(f"\n=== {repo}: {seen} issues")
    for k, st in stat.items():
        tot = st["tpl"] + st["bot"] + st["other"]
        print(
            f" {k}: {tot} events | template-applied {pct(st['tpl'], tot)} | bot {pct(st['bot'], tot)}"
            f" | other accounts {pct(st['other'], tot)} | issues with {k} label {st['iss']}:"
            f" template-only {pct(st['iss_tpl_only'], st['iss'])}, later-applied {pct(st['iss_later'], st['iss'])}"
        )
        print(f"   top later actors: {st['actors'].most_common(3)}")
        print(f"   latency to first non-template {k} label: {hours(st['first'])}")
    rng = random.Random(0)  # noqa: S311  (seeded baseline sampling, not security)
    hit = base = 0
    for name, body in area_pairs:
        tok = norm(PREFIX.sub("", name))
        if len(tok) < 3:
            continue
        hit += tok in norm(body)
        base += tok in norm(rng.choice(area_pairs)[1])
    m = len([1 for nme, _ in area_pairs if len(norm(PREFIX.sub("", nme))) >= 3])
    print(
        f" area label token appears in body: {pct(hit, m)} (baseline with shuffled bodies {pct(base, m)}, n={m})"
    )


if __name__ == "__main__":
    c = GitHubClient()
    for r in sys.argv[1:]:
        analyse(c, r)
