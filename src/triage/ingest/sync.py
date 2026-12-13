"""Incremental sync of GitHub issues into the raw Postgres layer.

Reads issues ordered by updatedAt ascending, upserts each full GraphQL node as JSONB, and
advances a per-repo watermark in the same transaction as the page it covers, so an
interrupted run resumes without gaps. Re-fetching the boundary issue is harmless (upsert).

Only issues are fetched (the issues connection excludes pull requests). Timeline events kept:
label add/remove, marked-as-duplicate, closed, reopened. Comments are a later step.
Limitation: `body` is the current body, which may have been edited after creation.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from importlib import resources
from typing import Any, Protocol

import psycopg
from dotenv import load_dotenv

from triage.ingest.github import GitHubClient

EVENT_TYPES = (
    "[LABELED_EVENT, UNLABELED_EVENT, MARKED_AS_DUPLICATE_EVENT, CLOSED_EVENT, REOPENED_EVENT]"
)
TIMELINE_FIELDS = """
  totalCount
  pageInfo { hasNextPage endCursor }
  nodes {
    __typename
    ... on LabeledEvent { createdAt actor { login __typename } label { name } }
    ... on UnlabeledEvent { createdAt actor { login __typename } label { name } }
    ... on MarkedAsDuplicateEvent {
      createdAt actor { login __typename }
      canonical { ... on Issue { number } }
      duplicate { ... on Issue { number } }
    }
    ... on ClosedEvent {
      createdAt actor { login __typename } stateReason
      duplicateOf { ... on Issue { number } }
    }
    ... on ReopenedEvent { createdAt actor { login __typename } }
  }
"""
ISSUE_FIELDS = f"""
  id number title body createdAt updatedAt closedAt state stateReason authorAssociation
  author {{ login __typename }}
  labels(first: 50) {{ nodes {{ name }} }}
  comments {{ totalCount }}
  timelineItems(first: 100, itemTypes: {EVENT_TYPES}) {{ {TIMELINE_FIELDS} }}
"""
ISSUES_QUERY = f"""
query($owner: String!, $name: String!, $cursor: String, $since: DateTime, $size: Int!) {{
  repository(owner: $owner, name: $name) {{
    issues(first: $size, after: $cursor, orderBy: {{field: UPDATED_AT, direction: ASC}},
           filterBy: {{since: $since}}) {{
      pageInfo {{ hasNextPage endCursor }}
      nodes {{ {ISSUE_FIELDS} }}
    }}
  }}
}}
"""
TIMELINE_PAGE_QUERY = f"""
query($id: ID!, $cursor: String) {{
  node(id: $id) {{ ... on Issue {{
    timelineItems(first: 100, after: $cursor, itemTypes: {EVENT_TYPES}) {{ {TIMELINE_FIELDS} }}
  }} }}
}}
"""


class GraphQLClient(Protocol):
    def graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]: ...


def complete_timeline(client: GraphQLClient, node: dict[str, Any]) -> dict[str, Any]:
    """Fetch remaining timeline pages so the stored node has every event."""
    tl = node["timelineItems"]
    while tl["pageInfo"]["hasNextPage"]:
        page = client.graphql(
            TIMELINE_PAGE_QUERY, {"id": node["id"], "cursor": tl["pageInfo"]["endCursor"]}
        )["node"]["timelineItems"]
        tl["nodes"].extend(page["nodes"])
        tl["pageInfo"] = page["pageInfo"]
    return node


def to_row(repo: str, node: dict[str, Any]) -> tuple[Any, ...]:
    return (
        repo,
        node["number"],
        node["id"],
        datetime.fromisoformat(node["createdAt"]),
        datetime.fromisoformat(node["updatedAt"]),
        json.dumps(node),
    )


UPSERT = """
INSERT INTO raw_issues (repo, number, node_id, created_at, updated_at, payload)
VALUES (%s, %s, %s, %s, %s, %s::jsonb)
ON CONFLICT (repo, number) DO UPDATE
SET node_id = EXCLUDED.node_id, created_at = EXCLUDED.created_at,
    updated_at = EXCLUDED.updated_at, payload = EXCLUDED.payload, fetched_at = now()
"""
WATERMARK = """
INSERT INTO sync_state (repo, updated_since) VALUES (%s, %s)
ON CONFLICT (repo) DO UPDATE SET updated_since = EXCLUDED.updated_since, synced_at = now()
"""


def ensure_schema(conn: psycopg.Connection[Any]) -> None:
    sql = resources.files("triage.ingest").joinpath("schema.sql").read_text(encoding="utf-8")
    with conn.transaction():
        conn.execute(sql)


def get_watermark(conn: psycopg.Connection[Any], repo: str) -> datetime | None:
    row = conn.execute("SELECT updated_since FROM sync_state WHERE repo = %s", (repo,)).fetchone()
    return row[0] if row else None


def sync_repo(
    client: GraphQLClient,
    conn: psycopg.Connection[Any],
    repo: str,
    *,
    page_size: int = 25,
    max_pages: int | None = None,
    since: datetime | None = None,
) -> int:
    """Sync issues updated since the watermark (or `since`). Returns issues upserted."""
    owner, name = repo.split("/")
    start = get_watermark(conn, repo) or since
    cursor: str | None = None
    pages = total = 0
    while max_pages is None or pages < max_pages:
        data = client.graphql(
            ISSUES_QUERY,
            {
                "owner": owner,
                "name": name,
                "cursor": cursor,
                "since": start.isoformat() if start else None,
                "size": page_size,
            },
        )["repository"]["issues"]
        nodes = [complete_timeline(client, n) for n in data["nodes"]]
        if nodes:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.executemany(UPSERT, [to_row(repo, n) for n in nodes])
                conn.execute(WATERMARK, (repo, datetime.fromisoformat(nodes[-1]["updatedAt"])))
            conn.commit()  # make the page durable: outside autocommit, transaction() is a savepoint
            total += len(nodes)
        pages += 1
        if not data["pageInfo"]["hasNextPage"]:
            break
        cursor = data["pageInfo"]["endCursor"]
    return total


# Issues whose stored timeline predates the duplicate fields: closed as duplicate (need
# ClosedEvent.duplicateOf) or carrying a marked-as-duplicate event (need .duplicate). A stored node
# that was fetched with the new query contains the key, even when its value is null.
NEEDS_DUPLICATE_FIELDS = """
SELECT number FROM raw_issues
WHERE repo = %s
  AND (payload->>'stateReason' = 'DUPLICATE'
       OR payload::text LIKE '%%"MarkedAsDuplicateEvent"%%')
  AND NOT (payload::text LIKE '%%"duplicateOf"%%' OR payload::text LIKE '%%"duplicate":%%')
ORDER BY number
"""


def numbers_needing_duplicate_fields(conn: psycopg.Connection[Any], repo: str) -> list[int]:
    return [r[0] for r in conn.execute(NEEDS_DUPLICATE_FIELDS, (repo,)).fetchall()]


def refetch_query(numbers: list[int]) -> str:
    """One request for several issues by number, using aliases i0, i1, ..."""
    aliases = [f"i{k}: issue(number: {int(n)}) {{ {ISSUE_FIELDS} }}" for k, n in enumerate(numbers)]
    body = "\n".join(aliases)
    return (
        "query($owner: String!, $name: String!) "
        f"{{ repository(owner: $owner, name: $name) {{ {body} }} }}"
    )


def refetch_numbers(
    client: GraphQLClient,
    conn: psycopg.Connection[Any],
    repo: str,
    numbers: list[int],
    *,
    batch: int = 10,
) -> int:
    """Re-fetch specific issues and upsert them. Does not touch the sync watermark."""
    owner, name = repo.split("/")
    done = 0
    for i in range(0, len(numbers), batch):
        chunk = numbers[i : i + batch]
        data = client.graphql(refetch_query(chunk), {"owner": owner, "name": name})["repository"]
        nodes = [complete_timeline(client, n) for n in data.values() if n is not None]
        with conn.transaction():
            with conn.cursor() as cur:
                cur.executemany(UPSERT, [to_row(repo, n) for n in nodes])
        conn.commit()
        done += len(nodes)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync GitHub issues into Postgres (raw layer)")
    parser.add_argument("--repo", default="godotengine/godot")
    parser.add_argument("--since", help="ISO date to start from when no watermark exists")
    parser.add_argument("--max-pages", type=int)
    parser.add_argument("--page-size", type=int, default=25)
    parser.add_argument(
        "--refetch-duplicates",
        action="store_true",
        help="re-fetch only issues whose stored timeline lacks the duplicate fields",
    )
    args = parser.parse_args()
    load_dotenv()
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        ensure_schema(conn)
        if args.refetch_duplicates:
            todo = numbers_needing_duplicate_fields(conn, args.repo)
            print(f"{len(todo)} issues need the duplicate fields")
            n = refetch_numbers(GitHubClient(), conn, args.repo, todo)
            print(f"re-fetched {n} issues from {args.repo}")
            return
        n = sync_repo(
            GitHubClient(),
            conn,
            args.repo,
            page_size=args.page_size,
            max_pages=args.max_pages,
            since=datetime.fromisoformat(args.since) if args.since else None,
        )
    print(f"synced {n} issues from {args.repo}")


if __name__ == "__main__":
    main()
