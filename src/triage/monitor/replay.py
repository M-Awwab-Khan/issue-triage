"""Phase 8.2: replay recent, already labelled issues through the live scoring path (rule L5).

The service only has live data from 2026-12-22 on. Until enough live issues are old enough to score,
this takes issues that were created after the training period, runs the served model on them NOW,
builds their truth the same way the live job does, and stores the rows with `source = "replay"`.
A replay number says how the served model agrees with maintainers on recent issues; it is not a
prospective measurement (the labels were known before the model ran) and is always shown apart.

Issue text is read from GitHub into memory and passed to the model; it is never stored or logged.
Run it where the models are (the server image):

    python -m triage.monitor.replay --repo godotengine/godot --start 2026-10-01 --end 2026-12-15
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import UTC, datetime, timedelta

import psycopg
from dotenv import load_dotenv

from triage.data.mapping import load_mapping
from triage.monitor import store, truth
from triage.monitor.scoring import ScoredIssue
from triage.service.core import TriageEngine
from triage.service.github_read import GitHubReader, RateLimited

log = logging.getLogger("triage.replay")


def main(argv: list[str] | None = None) -> int:
    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--start", required=True, help="first creation date, YYYY-MM-DD (UTC)")
    ap.add_argument("--end", required=True, help="last creation date (exclusive)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many (0: all)")
    a = ap.parse_args(argv)
    mapping = load_mapping()
    cutoff = datetime.now(UTC) - timedelta(days=truth.maturity_days(mapping))
    if datetime.fromisoformat(a.end + "T00:00:00+00:00") > cutoff:
        raise SystemExit("--end is too recent: those issues have not reached their label cutoff")
    reader = GitHubReader(os.environ.get("GITHUB_TOKEN") or None)
    issues = reader.issues_created_between(a.repo, a.start + "T00:00:00Z", a.end + "T00:00:00Z")
    log.info("%d issues created in [%s, %s)", len(issues), a.start, a.end)
    engine = TriageEngine.from_real()
    version = str(engine.models.get("label_model", "unknown"))
    done = 0
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        store.ensure_schema(conn)
        for issue in reversed(issues):  # oldest first, so a stop leaves a contiguous window
            if issue.author_type == "Bot":
                continue
            try:
                pred = engine.labels(issue.title, issue.body)
                events = reader.issue_events(a.repo, issue.number)
            except RateLimited as e:
                log.warning("rate limited: %s; stopping (re-run to continue)", e)
                break
            t = truth.truth_for(issue.created_at, events, mapping)
            row = ScoredIssue(
                a.repo,
                issue.number,
                "replay",
                version,
                datetime.fromisoformat(issue.created_at),
                str(pred["type"]["label"]),
                tuple(pred["areas_suggested"]),
                str(pred["areas"][0]["label"]),
                t.type,
                t.areas,
            )
            if store.save(conn, row):
                done += 1
            if done and done % 25 == 0:
                log.info("replayed %d", done)
            if a.limit and done >= a.limit:
                break
    log.info("replayed %d new issues", done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
