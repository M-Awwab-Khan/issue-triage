"""Fetch comment threads for long issues (Phase 3.9): read-only GraphQL, resumable, private output.

For every issue with at least `MIN_COMMENTS` comments we store each comment's id, position, time,
author login and association, text and minimised flag. The text and the logins are private data
(usernames, e-mails and logs): the output goes to the gitignored raw layer, is never committed, and
the usernames are replaced before any text leaves the machine (3.10).

Only queries are sent (no mutations). The token comes from the GitHubClient (GITHUB_TOKEN env).
Rate limits: every response carries `rateLimit { remaining resetAt }`; when fewer than
`LOW_WATER` points remain the fetcher sleeps until the reset, on top of the client's own
Retry-After and 5xx backoff.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

MIN_COMMENTS = 10
PAGE = 100
BATCH = 10
LOW_WATER = 200

COMMENT_FIELDS = """
  id createdAt authorAssociation isMinimized minimizedReason body
  author { login __typename }
"""
RATE = "rateLimit { remaining resetAt cost }"


class GraphQLClient(Protocol):
    def graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]: ...


def threads_to_fetch(
    raw_issues: Iterable[tuple[int, str]], minimum: int = MIN_COMMENTS
) -> list[int]:
    """Issue numbers whose raw payload (JSON text) reports at least `minimum` comments."""
    return sorted(
        n for n, payload in raw_issues if json.loads(payload)["comments"]["totalCount"] >= minimum
    )


def batch_query(numbers: list[int]) -> str:
    """One request for several issues, aliases i0, i1, ...; the first page of comments for each."""
    parts = [
        f"i{k}: issue(number: {int(n)}) {{ number comments(first: {PAGE}) {{ totalCount "
        f"pageInfo {{ hasNextPage endCursor }} nodes {{ {COMMENT_FIELDS} }} }} }}"
        for k, n in enumerate(numbers)
    ]
    body = "\n".join(parts)
    return (
        f"query($owner: String!, $name: String!) {{ {RATE} "
        f"repository(owner: $owner, name: $name) {{ {body} }} }}"
    )


NEXT_QUERY = f"""
query($owner: String!, $name: String!, $number: Int!, $cursor: String) {{
  {RATE}
  repository(owner: $owner, name: $name) {{ issue(number: $number) {{
    comments(first: {PAGE}, after: $cursor) {{
      pageInfo {{ hasNextPage endCursor }} nodes {{ {COMMENT_FIELDS} }}
    }}
  }} }}
}}
"""


def _wait_if_low(
    rate: dict[str, Any] | None, sleep: Callable[[float], None], now: Callable[[], float]
) -> float:
    """Sleep until the reset if the quota is nearly used up; returns the seconds slept."""
    if not rate or rate["remaining"] >= LOW_WATER:
        return 0.0
    reset = datetime.fromisoformat(rate["resetAt"].replace("Z", "+00:00")).timestamp()
    wait = max(reset - now(), 0.0) + 1
    sleep(wait)
    return wait


def _rows(number: int, nodes: list[dict[str, Any]], offset: int) -> list[dict[str, Any]]:
    out = []
    for i, c in enumerate(nodes):
        a = c.get("author") or {}
        out.append(
            {
                "issue_number": number,
                "position": offset + i,  # 0-based place in the thread
                "comment_id": c["id"],
                "created_at": c["createdAt"],
                "author_login": a.get("login"),  # private: replaced before text leaves the machine
                "author_type": a.get("__typename"),
                "author_association": c.get("authorAssociation"),
                "is_minimized": bool(c.get("isMinimized")),
                "minimized_reason": c.get("minimizedReason"),
                "body": c.get("body") or "",
            }
        )
    return out


def fetch_batch(
    client: GraphQLClient,
    repo: str,
    numbers: list[int],
    *,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.time,
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """All comments of the given issues (follows pages), plus each issue's reported total."""
    owner, name = repo.split("/")
    data = client.graphql(batch_query(numbers), {"owner": owner, "name": name})
    _wait_if_low(data.get("rateLimit"), sleep, now)
    rows: list[dict[str, Any]] = []
    totals: dict[int, int] = {}
    for node in data["repository"].values():
        if node is None:  # the issue was deleted or transferred since the sync
            continue
        n, c = node["number"], node["comments"]
        totals[n] = c["totalCount"]
        rows += _rows(n, c["nodes"], 0)
        page, got = c["pageInfo"], len(c["nodes"])
        while page["hasNextPage"]:
            nxt = client.graphql(
                NEXT_QUERY,
                {"owner": owner, "name": name, "number": n, "cursor": page["endCursor"]},
            )
            _wait_if_low(nxt.get("rateLimit"), sleep, now)
            comments = nxt["repository"]["issue"]["comments"]
            rows += _rows(n, comments["nodes"], got)
            got += len(comments["nodes"])
            page = comments["pageInfo"]
    return rows, totals


def fetch_all(
    client: GraphQLClient,
    repo: str,
    numbers: list[int],
    out: Path,
    *,
    batch: int = BATCH,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.time,
    log: Callable[[str], None] = print,
) -> dict[int, int]:
    """Fetch into `out` (JSON lines, appended batch by batch; issues already in it are skipped).

    Returns the reported comment totals of the issues fetched in this call.
    """
    done: set[int] = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(line)["issue_number"] for line in f}
    todo = [n for n in numbers if n not in done]
    log(f"{len(numbers)} threads wanted, {len(done)} already stored, {len(todo)} to fetch")
    out.parent.mkdir(parents=True, exist_ok=True)
    totals: dict[int, int] = {}
    started = time.time()
    for i in range(0, len(todo), batch):
        rows, t = fetch_batch(client, repo, todo[i : i + batch], sleep=sleep, now=now)
        totals.update(t)
        with open(out, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if (i // batch) % 20 == 0:
            rate = (i + batch) / max(time.time() - started, 1e-9)
            log(f"{min(i + batch, len(todo))}/{len(todo)} threads ({rate:.1f}/s)")
    return totals


def validate(out: Path, totals: dict[int, int]) -> list[str]:
    """Problems found in the stored file: counts that do not match GitHub's total, or gaps."""
    by: dict[int, list[int]] = {}
    with open(out, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by.setdefault(r["issue_number"], []).append(r["position"])
    problems = []
    for n, pos in by.items():
        if sorted(pos) != list(range(len(pos))):
            problems.append(f"issue {n}: positions are not 0..{len(pos) - 1}")
        if n in totals and len(pos) != totals[n]:
            problems.append(f"issue {n}: stored {len(pos)}, GitHub reports {totals[n]}")
    return problems


def utc_now() -> str:
    return datetime.now(UTC).isoformat()
