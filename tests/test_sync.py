"""Unit tests (no DB) plus an integration test against the compose Postgres (skipped if absent)."""

import os
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from dotenv import load_dotenv

from triage.ingest import sync


def node(number: int, updated: str, *, truncated: bool = False) -> dict[str, Any]:
    return {
        "id": f"I_{number}",
        "number": number,
        "title": "t",
        "body": "b",
        "createdAt": "2026-01-01T00:00:00Z",
        "updatedAt": updated,
        "timelineItems": {
            "totalCount": 2,
            "pageInfo": {"hasNextPage": truncated, "endCursor": "c1" if truncated else None},
            "nodes": [{"__typename": "LabeledEvent", "label": {"name": "bug"}}],
        },
    }


class FakeClient:
    """Serves canned issue pages and one extra timeline page; records each `since` requested."""

    def __init__(self, pages: list[list[dict[str, Any]]]) -> None:
        self.pages = pages
        self.sinces: list[str | None] = []
        self.i = 0

    def graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        variables = variables or {}
        if "node(id" in query:
            return {
                "node": {
                    "timelineItems": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [{"__typename": "ClosedEvent"}],
                    }
                }
            }
        self.sinces.append(variables["since"])
        page = self.pages[self.i]
        self.i += 1
        return {
            "repository": {
                "issues": {
                    "pageInfo": {
                        "hasNextPage": self.i < len(self.pages),
                        "endCursor": f"p{self.i}",
                    },
                    "nodes": page,
                }
            }
        }


def test_complete_timeline_merges_extra_pages() -> None:
    n = sync.complete_timeline(FakeClient([]), node(1, "2026-01-02T00:00:00Z", truncated=True))
    assert [e["__typename"] for e in n["timelineItems"]["nodes"]] == ["LabeledEvent", "ClosedEvent"]
    assert n["timelineItems"]["pageInfo"]["hasNextPage"] is False


def test_to_row_parses_times_and_serializes_payload() -> None:
    row = sync.to_row("o/r", node(7, "2026-01-02T00:00:00Z"))
    assert row[:3] == ("o/r", 7, "I_7")
    assert row[4] == datetime(2026, 1, 2, tzinfo=UTC)
    assert '"number": 7' in row[5]


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[Any]]:
    load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    try:
        c = psycopg.connect(url, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    with c:
        sync.ensure_schema(c)
        c.execute("DELETE FROM raw_issues WHERE repo = 'test/repo'")
        c.execute("DELETE FROM sync_state WHERE repo = 'test/repo'")
        c.commit()
        yield c
        c.rollback()
        c.execute("DELETE FROM raw_issues WHERE repo = 'test/repo'")
        c.execute("DELETE FROM sync_state WHERE repo = 'test/repo'")
        c.commit()


@pytest.mark.integration
def test_sync_is_incremental_and_idempotent(conn: psycopg.Connection[Any]) -> None:
    first = FakeClient(
        [[node(1, "2026-01-02T00:00:00Z"), node(2, "2026-01-03T00:00:00Z", truncated=True)]]
    )
    assert sync.sync_repo(first, conn, "test/repo") == 2
    assert sync.get_watermark(conn, "test/repo") == datetime(2026, 1, 3, tzinfo=UTC)
    stored = conn.execute(
        "SELECT payload->'timelineItems'->'nodes' FROM raw_issues "
        "WHERE repo = 'test/repo' AND number = 2"
    ).fetchone()
    assert stored is not None and len(stored[0]) == 2  # truncated timeline was completed

    # Second run resumes from the watermark; the boundary issue is re-fetched without duplicating.
    second = FakeClient([[node(2, "2026-01-03T00:00:00Z"), node(3, "2026-01-04T00:00:00Z")]])
    assert sync.sync_repo(second, conn, "test/repo") == 2
    assert second.sinces == ["2026-01-03T00:00:00+00:00"]
    count = conn.execute("SELECT count(*) FROM raw_issues WHERE repo = 'test/repo'").fetchone()
    assert count is not None and count[0] == 3
    assert sync.get_watermark(conn, "test/repo") == datetime(2026, 1, 4, tzinfo=UTC)


@pytest.mark.integration
def test_each_page_is_committed_and_visible_to_other_connections(
    conn: psycopg.Connection[Any],
) -> None:
    """A crash after page 1 must keep page 1: read through a second connection, not the writer."""

    class DiesOnSecondPage(FakeClient):
        def graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
            if self.i == 1 and "node(id" not in query:
                raise RuntimeError("simulated crash")
            return super().graphql(query, variables)

    client = DiesOnSecondPage(
        [[node(1, "2026-01-02T00:00:00Z")], [node(2, "2026-01-03T00:00:00Z")]]
    )
    with pytest.raises(RuntimeError):
        sync.sync_repo(client, conn, "test/repo")
    other = psycopg.connect(os.environ["DATABASE_URL"])
    with other:
        rows = other.execute("SELECT number FROM raw_issues WHERE repo = 'test/repo'").fetchall()
        mark = sync.get_watermark(other, "test/repo")
    assert rows == [(1,)]
    assert mark == datetime(2026, 1, 2, tzinfo=UTC)


def test_refetch_query_uses_one_alias_per_issue_and_requests_duplicate_fields() -> None:
    q = sync.refetch_query([5, 9])
    assert "i0: issue(number: 5)" in q and "i1: issue(number: 9)" in q
    assert "duplicateOf" in q and "duplicate {" in q


class RefetchClient:
    """Answers refetch queries with nodes that now carry duplicateOf."""

    def graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        assert "i0: issue(number: 7)" in query
        n = node(7, "2026-03-01T00:00:00Z")
        n["stateReason"] = "DUPLICATE"
        n["timelineItems"]["nodes"] = [
            {"__typename": "ClosedEvent", "stateReason": "DUPLICATE", "duplicateOf": {"number": 3}}
        ]
        return {"repository": {"i0": n}}


@pytest.mark.integration
def test_refetch_updates_only_stale_duplicate_issues_and_keeps_the_watermark(
    conn: psycopg.Connection[Any],
) -> None:
    stale = node(7, "2026-01-02T00:00:00Z")
    stale["stateReason"] = "DUPLICATE"  # closed as duplicate, stored without duplicateOf
    stale["timelineItems"]["nodes"] = [{"__typename": "ClosedEvent", "stateReason": "DUPLICATE"}]
    plain = node(8, "2026-01-03T00:00:00Z")  # not a duplicate: must not be refetched
    for n in (stale, plain):
        conn.execute(sync.UPSERT, sync.to_row("test/repo", n))
    conn.commit()
    assert sync.numbers_needing_duplicate_fields(conn, "test/repo") == [7]

    assert sync.refetch_numbers(RefetchClient(), conn, "test/repo", [7]) == 1
    assert sync.numbers_needing_duplicate_fields(conn, "test/repo") == []
    stored = conn.execute(
        "SELECT payload->'timelineItems'->'nodes'->0->'duplicateOf'->>'number' "
        "FROM raw_issues WHERE repo = 'test/repo' AND number = 7"
    ).fetchone()
    assert stored == ("3",)
    assert sync.get_watermark(conn, "test/repo") is None  # refetch never advances the watermark
