"""Fetch a repo's published releases (public data) for the release-spike analysis."""

from __future__ import annotations

import re

import pandas as pd

from triage.ingest.github import GitHubClient

QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    releases(first: 50, after: $cursor, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes { tagName publishedAt isPrerelease isDraft }
    }
  }
}
"""
# Godot tags look like 4.3-stable (minor release) or 4.3.1-stable (patch). Keep minor releases
# only: patch tags and maintenance releases of old branches are many and often backfilled on the
# same day, which would count one event several times.
STABLE = re.compile(r"^\d+\.\d+-stable$")


def fetch_releases(client: GitHubClient, repo: str) -> pd.DataFrame:
    owner, name = repo.split("/")
    rows: list[dict[str, object]] = []
    cursor: str | None = None
    while True:
        page = client.graphql(QUERY, {"owner": owner, "name": name, "cursor": cursor})
        rel = page["repository"]["releases"]
        for n in rel["nodes"]:
            if n["publishedAt"] and not n["isDraft"] and STABLE.match(n["tagName"]):
                rows.append({"tag": n["tagName"], "published_at": pd.Timestamp(n["publishedAt"])})
        if not rel["pageInfo"]["hasNextPage"]:
            break
        cursor = rel["pageInfo"]["endCursor"]
    out = pd.DataFrame(rows).sort_values("published_at")
    return out.drop_duplicates("published_at").reset_index(drop=True)
