"""Phase 0 analysis: who applies labels, bots or humans?

Samples recent issues (older than MIN_AGE_DAYS so labels have settled) per
candidate repo and counts label events by actor. Prints aggregates only: no
issue text is stored.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

from triage.ingest.github import GitHubClient

CANDIDATES = [
    "microsoft/vscode",
    "kubernetes/kubernetes",
    "pytorch/pytorch",
    "facebook/react",
    "home-assistant/core",
]
MIN_AGE_DAYS = 30

QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    issues(first: 50, after: $cursor, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        createdAt
        timelineItems(first: 50, itemTypes: [LABELED_EVENT]) {
          nodes { ... on LabeledEvent { actor { login __typename } label { name } } }
        }
      }
    }
  }
}
"""


def is_bot(login: str, typename: str) -> bool:
    return typename == "Bot" or login.endswith("[bot]") or login.endswith("-bot")


def sample_label_actors(
    client: GitHubClient, repo: str, n_issues: int
) -> tuple[Counter[str], dict[str, str], int]:
    owner, name = repo.split("/")
    cutoff = datetime.now(UTC) - timedelta(days=MIN_AGE_DAYS)
    actors: Counter[str] = Counter()
    kinds: dict[str, str] = {}
    seen = 0
    cursor: str | None = None
    while seen < n_issues:
        data = client.graphql(QUERY, {"owner": owner, "name": name, "cursor": cursor})
        page: dict[str, Any] = data["repository"]["issues"]
        for issue in page["nodes"]:
            created = datetime.fromisoformat(issue["createdAt"])
            if created > cutoff:
                continue
            seen += 1
            for ev in issue["timelineItems"]["nodes"]:
                actor = ev.get("actor")
                if actor:
                    actors[actor["login"]] += 1
                    kinds[actor["login"]] = actor["__typename"]
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = page["pageInfo"]["endCursor"]
    return actors, kinds, seen


def main() -> None:
    n_issues = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    client = GitHubClient()
    for repo in CANDIDATES:
        actors, kinds, seen = sample_label_actors(client, repo, n_issues)
        total = sum(actors.values())
        bot_total = sum(c for a, c in actors.items() if is_bot(a, kinds[a]))
        share = bot_total / total if total else float("nan")
        print(f"\n{repo}: {seen} issues, {total} label events, bot share {share:.1%}")
        for login, count in actors.most_common(5):
            print(f"  {login:30s} {kinds[login]:6s} {count}")


if __name__ == "__main__":
    main()
