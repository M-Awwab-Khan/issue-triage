"""Phase 8.2: the `live_scores` table (decisions.md, Phase 8 design, rule L4).

One row per (repo, issue, source, model version): the model's prediction and the human truth at the
label cutoff, as label NAMES and a model version. No title, body, or user name. Kept 180 days (the
shadow results table keeps 30). `skipped` marks an issue that cannot be scored (bot-authored, a pull
request, deleted) so that it is not fetched again on every pass.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import psycopg

from triage.monitor.scoring import ScoredIssue

SCHEMA = """
CREATE TABLE IF NOT EXISTS live_scores (
    id               bigserial PRIMARY KEY,
    repo             text NOT NULL,
    issue_number     integer NOT NULL,
    source           text NOT NULL CHECK (source IN ('live', 'replay')),
    model_version    text NOT NULL,
    issue_created_at timestamptz NOT NULL,
    scored_at        timestamptz NOT NULL DEFAULT now(),
    pred_type        text NOT NULL,
    pred_areas       text[] NOT NULL,
    top_area         text NOT NULL,
    true_type        text,
    true_areas       text[] NOT NULL,
    skipped          text,
    UNIQUE (repo, issue_number, source, model_version)
);
CREATE INDEX IF NOT EXISTS live_scores_created ON live_scores (source, issue_created_at);
"""

RETENTION_DAYS = 180
Conn = psycopg.Connection[Any]


def ensure_schema(conn: Conn) -> None:
    conn.execute(SCHEMA)
    conn.commit()


def save(conn: Conn, row: ScoredIssue, skipped: str | None = None) -> bool:
    cur = conn.execute(
        "INSERT INTO live_scores (repo, issue_number, source, model_version, issue_created_at, "
        "pred_type, pred_areas, top_area, true_type, true_areas, skipped) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
        (
            row.repo, row.number, row.source, row.model_version, row.created_at, row.pred_type,
            list(row.pred_areas), row.top_area, row.true_type, list(row.true_areas), skipped,
        ),
    )  # fmt: skip
    conn.commit()
    return cur.rowcount == 1


def window(conn: Conn, source: str, since: datetime, until: datetime) -> list[ScoredIssue]:
    """Scored issues created in [since, until), skipped ones excluded."""
    rows = conn.execute(
        "SELECT repo, issue_number, source, model_version, issue_created_at, pred_type, "
        "pred_areas, top_area, true_type, true_areas FROM live_scores "
        "WHERE source = %s AND skipped IS NULL AND issue_created_at >= %s "
        "AND issue_created_at < %s ORDER BY issue_created_at",
        (source, since, until),
    ).fetchall()
    return [
        ScoredIssue(r[0], r[1], r[2], r[3], r[4], r[5], tuple(r[6]), r[7], r[8], tuple(r[9]))
        for r in rows
    ]


def purge_older_than(conn: Conn, days: int = RETENTION_DAYS) -> int:
    cur = conn.execute(
        "DELETE FROM live_scores WHERE scored_at < now() - make_interval(days => %s)", (days,)
    )
    conn.commit()
    return cur.rowcount
