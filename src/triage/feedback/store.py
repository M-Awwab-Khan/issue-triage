"""Phase 8.5: tables for reviewer corrections (rule F2) and the blind rating (rule F3).

Labels, numbers and a reviewer id only: no title, no body. The blind draw is stored the first time
it is made, so the same 100 issues stay the same whatever happens to the pool afterwards.
"""

from __future__ import annotations

import random
from typing import Any

import psycopg

Conn = psycopg.Connection[Any]

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id           bigserial PRIMARY KEY,
    repo         text NOT NULL,
    issue_number integer NOT NULL,
    target       text NOT NULL CHECK (target IN ('type', 'areas', 'both')),
    action       text NOT NULL CHECK (action IN ('approve', 'correct', 'flag')),
    labels       text[] NOT NULL,
    reviewer     text NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS blind_draw (
    repo         text NOT NULL,
    position     integer NOT NULL,
    issue_number integer NOT NULL,
    seed         integer NOT NULL,
    PRIMARY KEY (repo, position)
);
CREATE TABLE IF NOT EXISTS blind_rating (
    repo         text NOT NULL,
    issue_number integer NOT NULL,
    rated_type   text,
    rated_areas  text[] NOT NULL,
    skipped      boolean NOT NULL DEFAULT false,
    reviewer     text NOT NULL,
    rated_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (repo, issue_number)
);
"""

DRAW_SIZE, SEED = 100, 42


def ensure_schema(conn: Conn) -> None:
    conn.execute(SCHEMA)
    conn.commit()


def eligible(conn: Conn, repo: str) -> list[int]:
    """Replayed, human-authored issues with at least one maintainer area label, so that the owner
    can be compared with the maintainers (issues nobody labelled are left out; disclosed)."""
    rows = conn.execute(
        "SELECT issue_number FROM live_scores WHERE repo = %s AND source = 'replay' "
        "AND skipped IS NULL AND cardinality(true_areas) > 0 ORDER BY issue_number",
        (repo,),
    ).fetchall()
    return [r[0] for r in rows]


def make_draw(conn: Conn, repo: str, size: int = DRAW_SIZE, seed: int = SEED) -> list[int]:
    """The stored draw, created on first use with a seeded sample of the eligible issues."""
    have = draw(conn, repo)
    if have:
        return have
    pool = eligible(conn, repo)
    pick = random.Random(seed).sample(pool, min(size, len(pool)))  # noqa: S311 (a seeded draw, not security)
    for pos, n in enumerate(pick):
        conn.execute(
            "INSERT INTO blind_draw (repo, position, issue_number, seed) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT DO NOTHING",
            (repo, pos, n, seed),
        )
    conn.commit()
    return draw(conn, repo)


def draw(conn: Conn, repo: str) -> list[int]:
    rows = conn.execute(
        "SELECT issue_number FROM blind_draw WHERE repo = %s ORDER BY position", (repo,)
    ).fetchall()
    return [r[0] for r in rows]


def rated(conn: Conn, repo: str) -> set[int]:
    rows = conn.execute("SELECT issue_number FROM blind_rating WHERE repo = %s", (repo,)).fetchall()
    return {r[0] for r in rows}


def save_rating(
    conn: Conn, repo: str, number: int, type_: str | None, areas: list[str], reviewer: str,
    skipped: bool = False,
) -> bool:  # fmt: skip
    cur = conn.execute(
        "INSERT INTO blind_rating (repo, issue_number, rated_type, rated_areas, skipped, reviewer) "
        "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
        (repo, number, type_, areas, skipped, reviewer),
    )
    conn.commit()
    return cur.rowcount == 1


def save_feedback(
    conn: Conn, repo: str, number: int, target: str, action: str, labels: list[str], reviewer: str
) -> None:
    conn.execute(
        "INSERT INTO feedback (repo, issue_number, target, action, labels, reviewer) "
        "VALUES (%s, %s, %s, %s, %s, %s)",
        (repo, number, target, action, labels, reviewer),
    )
    conn.commit()


def truth_and_prediction(conn: Conn, repo: str, number: int) -> dict[str, Any] | None:
    r = conn.execute(
        "SELECT pred_type, pred_areas, top_area, true_type, true_areas FROM live_scores "
        "WHERE repo = %s AND issue_number = %s AND source = 'replay' LIMIT 1",
        (repo, number),
    ).fetchone()
    if r is None:
        return None
    return {"pred_type": r[0], "pred_areas": list(r[1]), "top_area": r[2],
            "true_type": r[3], "true_areas": list(r[4])}  # fmt: skip
