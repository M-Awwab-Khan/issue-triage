"""Phase 6.2: the shadow results table (decisions.md, "Phase 6 design", rule D8).

One row per (repository, issue number, the issue's `updated_at` when it was triaged). The row holds
the engine's result (model outputs, no title or body) and nothing else about the issue. Rows older
than 30 days are purged.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import psycopg

SCHEMA = """
CREATE TABLE IF NOT EXISTS triage_results (
    id            bigserial PRIMARY KEY,
    repo          text NOT NULL,
    issue_number  integer NOT NULL,
    source_stamp  text NOT NULL,
    result        jsonb NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (repo, issue_number, source_stamp)
);
CREATE INDEX IF NOT EXISTS triage_results_created ON triage_results (created_at);
"""

RETENTION_DAYS = 30
Conn = psycopg.Connection[Any]


def ensure_schema(conn: Conn) -> None:
    conn.execute(SCHEMA)
    conn.commit()


def save_result(
    conn: Conn, repo: str, issue_number: int, source_stamp: str, result: dict[str, Any]
) -> bool:
    """Store a result; False (and no change) when this (repo, issue, stamp) already has one, so a
    job that runs twice leaves one row."""
    cur = conn.execute(
        "INSERT INTO triage_results (repo, issue_number, source_stamp, result) "
        "VALUES (%s, %s, %s, %s::jsonb) ON CONFLICT DO NOTHING",
        (repo, issue_number, source_stamp, json.dumps(result)),
    )
    conn.commit()
    return cur.rowcount == 1


def latest(conn: Conn, repo: str, issue_number: int) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT result, created_at FROM triage_results WHERE repo = %s AND issue_number = %s "
        "ORDER BY created_at DESC, id DESC LIMIT 1",
        (repo, issue_number),
    ).fetchone()
    if row is None:
        return None
    created: datetime = row[1]
    return {"result": row[0], "created_at": created.isoformat()}


def purge_older_than(conn: Conn, days: int = RETENTION_DAYS) -> int:
    cur = conn.execute(
        "DELETE FROM triage_results WHERE created_at < now() - make_interval(days => %s)", (days,)
    )
    conn.commit()
    return cur.rowcount
