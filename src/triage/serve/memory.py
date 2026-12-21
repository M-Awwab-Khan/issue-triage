"""Phase 4.7: conversation memory in Postgres (decisions.md, "Phase 4.7 design").

Two small tables. A conversation is an id; a turn is one user message or one assistant reply, in
order. Turn text can hold personal data, so: it is never logged (callers log ids and sizes), a
conversation can be deleted at once, and `purge_older_than` implements the 30-day retention rule.
The stored text is untrusted input whenever it is read back into a prompt (see `pipeline.py`).
"""

from __future__ import annotations

import json
from typing import Any

import psycopg

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS turns (
    conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    position        integer NOT NULL,
    role            text NOT NULL CHECK (role IN ('user', 'assistant')),
    text            text NOT NULL,
    answered        boolean,
    sources         jsonb,
    created_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (conversation_id, position)
);
"""

RETENTION_DAYS = 30
HISTORY_TURNS = 6

Conn = psycopg.Connection[Any]


def ensure_schema(conn: Conn) -> None:
    conn.execute(SCHEMA)
    conn.commit()


def new_conversation(conn: Conn) -> str:
    row = conn.execute("INSERT INTO conversations DEFAULT VALUES RETURNING id").fetchone()
    conn.commit()
    if row is None:
        raise RuntimeError("could not create a conversation")
    return str(row[0])


def exists(conn: Conn, conversation_id: str) -> bool:
    """False for an unknown id and for a malformed one (never an error to the caller)."""
    try:
        row = conn.execute(
            "SELECT 1 FROM conversations WHERE id = %s::uuid", (conversation_id,)
        ).fetchone()
    except psycopg.errors.InvalidTextRepresentation:
        conn.rollback()
        return False
    return row is not None


def add_turn(
    conn: Conn,
    conversation_id: str,
    role: str,
    text: str,
    answered: bool | None = None,
    sources: list[str] | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO turns (conversation_id, position, role, text, answered, sources)
        SELECT %s::uuid, COALESCE(MAX(position) + 1, 0), %s, %s, %s, %s::jsonb
        FROM turns WHERE conversation_id = %s::uuid
        """,
        (
            conversation_id,
            role,
            text,
            answered,
            json.dumps(sources) if sources is not None else None,
            conversation_id,
        ),
    )
    conn.commit()


def history(conn: Conn, conversation_id: str, n: int = HISTORY_TURNS) -> list[dict[str, str]]:
    """The last `n` turns, oldest first, as {"role", "text"}."""
    rows = conn.execute(
        "SELECT role, text FROM turns WHERE conversation_id = %s::uuid "
        "ORDER BY position DESC LIMIT %s",
        (conversation_id, n),
    ).fetchall()
    return [{"role": r[0], "text": r[1]} for r in reversed(rows)]


def delete(conn: Conn, conversation_id: str) -> bool:
    """Remove a conversation and its turns. True if it existed."""
    try:
        cur = conn.execute("DELETE FROM conversations WHERE id = %s::uuid", (conversation_id,))
    except psycopg.errors.InvalidTextRepresentation:
        conn.rollback()
        return False
    conn.commit()
    return cur.rowcount > 0


def purge_older_than(conn: Conn, days: int = RETENTION_DAYS) -> int:
    """The retention job: delete conversations created more than `days` days ago (their turns go
    with them). Returns how many conversations were removed."""
    cur = conn.execute(
        "DELETE FROM conversations WHERE created_at < now() - make_interval(days => %s)",
        (days,),
    )
    conn.commit()
    return cur.rowcount
