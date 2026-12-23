"""Phase 8.2: the live scoring job (decisions.md, Phase 8 design, rules L1 to L6).

Every pass it (1) finds issues that were triaged by the running service and are now old enough for
their label cutoff, fetches their label events from GitHub (read-only), builds the human truth with
the same function the offline data uses and stores prediction plus truth in `live_scores`, and
(2) recomputes the 7-day and 30-day quality gauges from that table.

Only repositories whose labels are applied by humans are scored: the watched repositories minus the
ones this project writes to (its own test repository's labels come from its own writer, so scoring
against them would be circular).
"""

from __future__ import annotations

import logging
import os
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
from dotenv import load_dotenv

from triage.data.mapping import LabelMapping, load_mapping
from triage.monitor import store, truth, watch
from triage.monitor.metrics import LiveQualityMetrics
from triage.monitor.scoring import ScoredIssue, pred_from_result, score_area, score_type
from triage.service import heartbeat, obs
from triage.service.github_read import GitHubReader, RateLimited

log = logging.getLogger("triage.monitor")

WINDOWS = {"7d": 7, "30d": 30}


def human_repos(watch: str, write: str) -> list[str]:
    written = {r.strip().lower() for r in write.split(",") if r.strip()}
    return [r.strip() for r in watch.split(",") if r.strip() and r.strip().lower() not in written]


def candidates(
    conn: store.Conn, repos: list[str], older_than: datetime, limit: int
) -> list[tuple[str, int, dict[str, Any]]]:
    """The first stored result of each issue (the model's view of the issue as it was created),
    for issues with no live score yet and a first result old enough that the issue is too."""
    rows = conn.execute(
        "SELECT repo, issue_number, result FROM ("
        "  SELECT DISTINCT ON (repo, issue_number) repo, issue_number, result, created_at, id "
        "  FROM triage_results WHERE repo = ANY(%s) ORDER BY repo, issue_number, id"
        ") first_results "
        "WHERE created_at <= %s AND NOT EXISTS ("
        "  SELECT 1 FROM live_scores s WHERE s.repo = first_results.repo "
        "  AND s.issue_number = first_results.issue_number AND s.source = 'live') "
        "ORDER BY created_at LIMIT %s",
        (repos, older_than, limit),
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def score_new(
    conn: store.Conn,
    reader: GitHubReader,
    mapping: LabelMapping,
    repos: list[str],
    metrics: LiveQualityMetrics,
    now: datetime,
    limit: int = 40,
) -> int:
    older = now - timedelta(days=truth.maturity_days(mapping))
    done = 0
    for repo, number, result in candidates(conn, repos, older, limit):
        try:
            issue = reader.get_issue(repo, number)
            ptype, pareas, top = pred_from_result(result)
            version = str(result.get("models", {}).get("label_model", "unknown"))
            if issue is None or issue.author_type == "Bot":
                row = ScoredIssue(repo, number, "live", version, now, ptype, pareas, top, None, ())
                store.save(conn, row, skipped="bot" if issue else "gone")
                metrics.processed.labels("skipped").inc()
                continue
            created = datetime.fromisoformat(issue.created_at)
            if created > older:  # triaged late but the issue itself is still too young
                metrics.processed.labels("not_mature").inc()
                continue
            events = reader.issue_events(repo, number)
            t = truth.truth_for(issue.created_at, events, mapping)
            row = ScoredIssue(
                repo, number, "live", version, created, ptype, pareas, top, t.type, t.areas
            )
            store.save(conn, row)
            metrics.processed.labels("scored").inc()
            done += 1
        except RateLimited as e:
            metrics.processed.labels("rate_limited").inc()
            log.warning("rate limited, stopping this pass: %s", e)
            break
        except Exception as e:  # noqa: BLE001 (one bad issue must not stop the pass)
            metrics.processed.labels("error").inc()
            log.warning("scoring failed for %s#%d: %s", repo, number, type(e).__name__)
    return done


def aggregate(
    conn: store.Conn,
    metrics: LiveQualityMetrics,
    mapping: LabelMapping,
    now: datetime,
    sources: tuple[str, ...] = ("live", "replay"),
) -> None:
    """Recompute every gauge from `live_scores`. A window is the issues CREATED in the last N days
    that have already reached their cutoff (so it ends `maturity_days` before now)."""
    end = now - timedelta(days=truth.maturity_days(mapping))
    for source in sources:
        for name, days in WINDOWS.items():
            rows = store.window(conn, source, end - timedelta(days=days), end)
            metrics.replace(
                source,
                name,
                score_area(rows, mapping.areas) if rows else None,
                score_type(rows) if rows else None,
            )
    metrics.ran()


def watch_pass(
    conn: store.Conn,
    reader: GitHubReader,
    repos: list[str],
    profile: dict[str, object],
    bursts: watch.BurstWatcher,
    metrics: watch.WatchMetrics,
    now: datetime,
) -> None:
    """Drift features and verdict, and the burst check; each repository and step on its own so one
    failure (a rate limit, a bad issue) does not stop the others."""
    try:
        watch.collect_features(conn, reader, repos)
    except Exception as e:  # noqa: BLE001
        log.warning("drift collection failed: %s", type(e).__name__)
    for repo in repos:
        try:
            metrics.set_drift(repo, watch.evaluate_drift(conn, profile, repo, now))
        except Exception as e:  # noqa: BLE001
            log.warning("drift check failed for %s: %s", repo, type(e).__name__)
        try:
            burst, today, thr = bursts.check(repo, now)
            metrics.set_burst(repo, today, thr, burst)
            if burst:
                log.info("burst: %s", burst.message())
        except Exception as e:  # noqa: BLE001
            log.warning("burst check failed for %s: %s", repo, type(e).__name__)


def main() -> int:
    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO)
    from triage.service import logs

    logs.setup("triage-monitor")
    url = os.environ["DATABASE_URL"]
    repos = human_repos(os.environ.get("WATCH_REPOS", ""), os.environ.get("GITHUB_WRITE_REPOS", ""))
    mapping = load_mapping()
    reader = GitHubReader(os.environ.get("GITHUB_TOKEN") or None)
    metrics = LiveQualityMetrics()
    watch_metrics = watch.WatchMetrics(metrics.registry)
    profile = watch.load_profile()
    burst_watcher = watch.BurstWatcher(reader)
    obs.serve(metrics.registry, int(os.environ.get("MONITOR_METRICS_PORT", "9103")))
    interval = float(os.environ.get("MONITOR_SECONDS", "600"))
    log.info(
        "scoring %s every %.0fs (maturity %d days)", repos, interval, truth.maturity_days(mapping)
    )
    while True:
        try:
            with psycopg.connect(url) as conn:
                store.ensure_schema(conn)
                now = datetime.now(UTC)
                n = score_new(conn, reader, mapping, repos, metrics, now)
                aggregate(conn, metrics, mapping, now)
                store.purge_older_than(conn)
                if n:
                    log.info("scored %d issues", n)
                watch_pass(conn, reader, repos, profile, burst_watcher, watch_metrics, now)
        except Exception as e:  # noqa: BLE001 (keep the loop alive; the heartbeat still beats)
            log.warning("pass failed: %s", type(e).__name__)
        heartbeat.beat()
        time.sleep(interval)


if __name__ == "__main__":
    raise SystemExit(main())
