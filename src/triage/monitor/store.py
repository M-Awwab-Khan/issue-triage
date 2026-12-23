"""Phase 8.2: the `live_scores` table (decisions.md, Phase 8 design, rule L4).

One row per (repo, issue, source, model version): the model's prediction and the human truth at the
label cutoff, as label NAMES and a model version. No title, body, or user name. Kept 180 days (the
shadow results table keeps 30). `skipped` marks an issue that cannot be scored (bot-authored, a pull
request, deleted) so that it is not fetched again on every pass.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import psycopg
import psycopg.types.json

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

SCHEMA += """
CREATE TABLE IF NOT EXISTS drift_features (
    repo         text NOT NULL,
    issue_number integer NOT NULL,
    created_at   timestamptz NOT NULL,
    features     jsonb NOT NULL,
    PRIMARY KEY (repo, issue_number)
);
CREATE INDEX IF NOT EXISTS drift_features_created ON drift_features (repo, created_at);
CREATE TABLE IF NOT EXISTS drift_daily (
    repo    text NOT NULL,
    day     date NOT NULL,
    drifted boolean NOT NULL,
    share   real NOT NULL,
    n       integer NOT NULL,
    PRIMARY KEY (repo, day)
);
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


def save_features(
    conn: Conn, repo: str, number: int, created_at: datetime, features: dict[str, Any]
) -> None:
    """Counts and labels only (decisions.md, amendment 8.3b): never text."""
    conn.execute(
        "INSERT INTO drift_features (repo, issue_number, created_at, features) "
        "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
        (repo, number, created_at, psycopg.types.json.Jsonb(features)),
    )
    conn.commit()


def feature_rows(conn: Conn, repo: str, since: datetime) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT features FROM drift_features WHERE repo = %s AND created_at >= %s", (repo, since)
    ).fetchall()
    return [r[0] for r in rows]


def save_day(conn: Conn, repo: str, day: date, drifted: bool, share: float, n: int) -> None:
    conn.execute(
        "INSERT INTO drift_daily (repo, day, drifted, share, n) VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (repo, day) DO UPDATE SET drifted = EXCLUDED.drifted, "
        "share = EXCLUDED.share, n = EXCLUDED.n",
        (repo, day, drifted, share, n),
    )
    conn.commit()


def consecutive_drift_days(conn: Conn, repo: str, today: date) -> int:
    """Days in a row, ending today, with a dataset-drift verdict (a missing day breaks it)."""
    rows = conn.execute(
        "SELECT day, drifted FROM drift_daily WHERE repo = %s AND day <= %s ORDER BY day DESC "
        "LIMIT 30",
        (repo, today),
    ).fetchall()
    n, expect = 0, today
    for day, drifted in rows:
        if day != expect or not drifted:
            break
        n += 1
        expect = day - timedelta(days=1)
    return n
