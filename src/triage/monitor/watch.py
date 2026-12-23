"""Phase 8.3b and 8.4b: the live input-drift check and the live burst watch.

Drift: every newly triaged issue gets its ten monitored features stored (counts and labels, never
text); the trailing 14 days are compared with the committed reference profile once a pass; one
verdict is kept per UTC day and the number of consecutive flagged days is exported (`InputDrift`
fires at 3, rule V5).

Burst: M0 (decisions.md, results 8.4a) on the daily issue counts of each repository, the current UTC
day counted so far. When it fires, the details (counts, window, up to 5 issue links built from
repository and number) are exported for the `IssueBurst` alert (rule A4). No title or text.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from prometheus_client import CollectorRegistry, Gauge

from triage.monitor import anomaly, drift, store
from triage.service.github_read import GitHubReader

log = logging.getLogger("triage.monitor")

PROFILE_PATH = Path(__file__).resolve().parents[3] / "configs" / "drift_reference.json"
BURST_K = 2.0
HISTORY_DAYS = 60
MAX_LINKS = 5
WINDOW_DAYS = 14


# --- drift -------------------------------------------------------------------------------------


def stored_features(issue_title: str, issue_body: str, result: dict[str, Any]) -> dict[str, Any]:
    """The ten monitored values of one issue: counts from its text, labels and scores from the
    model's stored result."""
    f: dict[str, Any] = drift.features(issue_title, issue_body)
    label = str(result["type"]["label"])
    f["type_conf"] = float(result["type"]["scores"][label])
    f["area_conf"] = float(result["areas"][0]["score"])
    f["pred_type"] = label
    f["top_area"] = str(result["areas"][0]["label"])
    return f


def first_results_without_features(
    conn: store.Conn, repos: list[str], limit: int
) -> list[tuple[str, int, dict[str, Any]]]:
    rows = conn.execute(
        "SELECT repo, issue_number, result FROM ("
        "  SELECT DISTINCT ON (repo, issue_number) repo, issue_number, result, id "
        "  FROM triage_results WHERE repo = ANY(%s) ORDER BY repo, issue_number, id"
        ") f WHERE NOT EXISTS (SELECT 1 FROM drift_features d WHERE d.repo = f.repo "
        "AND d.issue_number = f.issue_number) ORDER BY id LIMIT %s",
        (repos, limit),
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def collect_features(
    conn: store.Conn, reader: GitHubReader, repos: list[str], limit: int = 40
) -> int:
    n = 0
    for repo, number, result in first_results_without_features(conn, repos, limit):
        try:
            issue = reader.get_issue(repo, number)
            if issue is None or issue.author_type == "Bot":
                continue
            created = datetime.fromisoformat(issue.created_at.replace("Z", "+00:00"))
            store.save_features(
                conn, repo, number, created, stored_features(issue.title, issue.body, result)
            )
            n += 1
        except Exception as e:  # noqa: BLE001 (one bad issue must not stop the pass)
            log.warning("drift features failed for %s#%d: %s", repo, number, type(e).__name__)
    return n


def load_profile(path: Path = PROFILE_PATH) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def evaluate_drift(
    conn: store.Conn, profile: dict[str, object], repo: str, now: datetime
) -> dict[str, object] | None:
    """The verdict for the trailing window, or None with fewer than `MIN_WINDOW` issues."""
    rows = store.feature_rows(conn, repo, now - timedelta(days=WINDOW_DAYS))
    if len(rows) < drift.MIN_WINDOW:
        return None
    r = drift.compare_profile(profile, pd.DataFrame(rows))
    verdict, share = bool(r["dataset_drift"]), float(r["share"])  # type: ignore[arg-type]
    store.save_day(conn, repo, now.date(), verdict, share, len(rows))
    r["consecutive_days"] = store.consecutive_drift_days(conn, repo, now.date())
    return r


# --- burst -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Burst:
    repo: str
    day: date
    observed: int
    expected: float
    links: tuple[str, ...]

    def message(self) -> str:
        return (
            f"{self.repo}: {self.observed} issues created so far on {self.day} (UTC), "
            f"about {self.expected:.1f} expected for a day. Latest: " + " ".join(self.links)
        )


def link(repo: str, number: int) -> str:
    return f"https://github.com/{repo}/issues/{number}"


def detect_burst(
    repo: str, day: date, series: np.ndarray, today_numbers: list[int], k: float = BURST_K
) -> Burst | None:
    """`series` ends with today's count so far; `today_numbers` are today's issues, newest first."""
    if len(series) <= anomaly.WARMUP or not anomaly.m0(series, k)[-1]:
        return None
    mu = float(anomaly.mean_sd(series, 28)[0][-1])
    links = tuple(link(repo, n) for n in today_numbers[:MAX_LINKS])
    return Burst(repo, day, int(series[-1]), mu, links)


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


class BurstWatcher:
    """Keeps the previous days' counts (fetched once per UTC day) and checks today on every pass."""

    def __init__(self, reader: GitHubReader) -> None:
        self.reader = reader
        self._past: dict[str, tuple[date, np.ndarray]] = {}

    def _past_counts(self, repo: str, today: date) -> np.ndarray:
        cached = self._past.get(repo)
        if cached and cached[0] == today:
            return cached[1]
        start = datetime.combine(today - timedelta(days=HISTORY_DAYS - 1), datetime.min.time(), UTC)
        end = datetime.combine(today, datetime.min.time(), UTC)
        issues = self.reader.issues_created_between(
            repo, start.strftime("%Y-%m-%dT%H:%M:%SZ"), end.strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        counts = np.zeros(HISTORY_DAYS - 1)
        for i in issues:  # only the dates are kept, never the text
            idx = (_parse(i.created_at).date() - start.date()).days
            if 0 <= idx < len(counts):
                counts[idx] += 1
        self._past[repo] = (today, counts)
        return counts

    def check(self, repo: str, now: datetime) -> tuple[Burst | None, float, float]:
        """(burst or None, today's count so far, today's alert threshold)."""
        today = now.date()
        past = self._past_counts(repo, today)
        start = datetime.combine(today, datetime.min.time(), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        end = (now + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        todays = self.reader.issues_created_between(repo, start, end)
        series = np.append(past, float(len(todays)))
        numbers = [i.number for i in todays]  # newest first
        mu, sd = anomaly.mean_sd(series, 28)
        thr = float(mu[-1] + BURST_K * max(float(sd[-1]), 1.0))
        return detect_burst(repo, today, series, numbers), float(len(todays)), thr


# --- metrics -----------------------------------------------------------------------------------


class WatchMetrics:
    def __init__(self, registry: CollectorRegistry) -> None:
        r = registry
        self.psi = Gauge(
            "triage_input_psi", "PSI of each monitored feature, trailing 14 days against the "
            "reference; absent below 100 issues", ["repo", "feature"], registry=r,
        )  # fmt: skip
        self.share = Gauge(
            "triage_input_drift_share", "Share of features at PSI of at least 0.2", ["repo"],
            registry=r,
        )  # fmt: skip
        self.window_issues = Gauge(
            "triage_input_window_issues", "Issues in the drift window", ["repo"], registry=r
        )
        self.days = Gauge(
            "triage_input_drift_days", "Consecutive UTC days whose verdict was dataset drift",
            ["repo"], registry=r,
        )  # fmt: skip
        self.today = Gauge(
            "triage_issues_today", "Issues created so far today (UTC)", ["repo"], registry=r
        )
        self.threshold = Gauge(
            "triage_issues_burst_threshold", "Count above which today counts as a burst (M0)",
            ["repo"], registry=r,
        )  # fmt: skip
        self.active = Gauge(
            "triage_burst_active", "1 while a burst is flagged", ["repo"], registry=r
        )
        self.detail = Gauge(
            "triage_burst_detail", "Active burst: labels observed, expected, issues (links)",
            ["repo", "observed", "expected", "issues"], registry=r,
        )  # fmt: skip
        self._detail_labels: dict[str, tuple[str, str, str, str]] = {}
        self._detail_day: dict[str, date] = {}

    def set_drift(self, repo: str, r: dict[str, object] | None) -> None:
        if r is None:
            self.window_issues.labels(repo).set(0)
            return
        for f, v in r["psi"].items():  # type: ignore[attr-defined]
            self.psi.labels(repo, f).set(v)
        self.share.labels(repo).set(float(r["share"]))  # type: ignore[arg-type]
        self.window_issues.labels(repo).set(float(r["n"]))  # type: ignore[arg-type]
        self.days.labels(repo).set(float(r["consecutive_days"]))  # type: ignore[arg-type]

    def set_burst(self, repo: str, today: float, thr: float, burst: Burst | None) -> None:
        self.today.labels(repo).set(today)
        self.threshold.labels(repo).set(thr)
        self.active.labels(repo).set(1.0 if burst else 0.0)
        old = self._detail_labels.get(repo)
        if burst is None:
            if old:
                self.detail.remove(*old)
                del self._detail_labels[repo]
            return
        new = (repo, str(burst.observed), f"{burst.expected:.1f}", " ".join(burst.links))
        if old and self._detail_day.get(repo) == burst.day:  # same day: keep the first labels
            return
        if old:
            self.detail.remove(*old)
        self.detail.labels(*new).set(1.0)
        self._detail_labels[repo] = new
        self._detail_day[repo] = burst.day
