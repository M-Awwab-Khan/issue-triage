"""Phase 8.3b and 8.4b: stored drift features, the daily verdict, the burst watch, its message."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import pytest
from dotenv import load_dotenv
from prometheus_client import CollectorRegistry, generate_latest

from triage.monitor import drift, store, watch
from triage.service.github_read import Issue

RESULT = {
    "type": {"label": "bug", "scores": {"bug": 0.9, "discussion": 0.05, "enhancement": 0.05}},
    "areas": [{"label": "topic:editor", "score": 0.61}, {"label": "topic:core", "score": 0.2}],
}
TITLE = "my secret crash title"


def test_stored_features_hold_counts_labels_and_scores_only():
    f = watch.stored_features(TITLE, "body text https://x.y/z", RESULT)
    assert set(f) == set(drift.FEATURES)
    assert f["type_conf"] == 0.9 and f["area_conf"] == 0.61
    assert f["top_area"] == "topic:editor"
    assert TITLE not in str(f) and "body text" not in str(f)


def test_burst_is_detected_with_links_and_the_message_has_no_text():
    rng = np.random.default_rng(0)
    series = np.append(rng.poisson(13, 59).astype(float), 60.0)
    numbers = [900 + i for i in range(10)]
    b = watch.detect_burst("o/r", date(2026, 12, 24), series, numbers)
    assert b is not None and b.observed == 60 and 8 < b.expected < 18
    assert len(b.links) == 5 and b.links[0] == "https://github.com/o/r/issues/900"
    msg = b.message()
    assert "60 issues" in msg and "https://github.com/o/r/issues/904" in msg
    assert watch.detect_burst("o/r", date(2026, 12, 24), series[:-1], numbers) is None


class _Reader:
    def __init__(self, today: int) -> None:
        self.today = today

    def issues_created_between(self, repo: str, start: str, end: str) -> list[Issue]:
        n = self.today if start.endswith("T00:00:00Z") and start[:10] == "2026-12-24" else 0
        if start[:10] != "2026-12-24":  # the history request: 13 issues a day for 59 days
            day0 = datetime.fromisoformat(start.replace("Z", "+00:00"))
            return [
                Issue(repo, 1000 + d * 20 + k, TITLE, TITLE, (day0 + timedelta(days=d)).isoformat()
                      .replace("+00:00", "Z"), "", "open")
                for d in range(59) for k in range(13)
            ]  # fmt: skip
        stamp = "2026-12-24T09:00:00Z"
        return [Issue(repo, 5000 + k, TITLE, TITLE, stamp, "", "open") for k in range(n)]


def test_watcher_end_to_end_with_a_fake_reader_and_no_text_in_metrics():
    now = datetime(2026, 12, 24, 10, 0, tzinfo=UTC)
    w = watch.BurstWatcher(_Reader(70))  # type: ignore[arg-type]
    burst, today, thr = w.check("o/r", now)
    assert burst is not None and today == 70 and thr < 70
    reg = CollectorRegistry()
    m = watch.WatchMetrics(reg)
    m.set_burst("o/r", today, thr, burst)
    text = generate_latest(reg).decode()
    assert 'triage_burst_active{repo="o/r"} 1.0' in text and "triage_burst_detail" in text
    assert TITLE not in text and "https://github.com/o/r/issues/5000" in text
    quiet, today, thr = watch.BurstWatcher(_Reader(12)).check("o/r", now)  # type: ignore[arg-type]
    assert quiet is None
    m.set_burst("o/r", today, thr, quiet)
    assert 'triage_burst_active{repo="o/r"} 0.0' in generate_latest(reg).decode()
    assert "triage_burst_detail{" not in generate_latest(reg).decode()  # cleared after the burst


def test_drift_gauges_cover_every_feature_and_stay_absent_without_a_verdict():
    reg = CollectorRegistry()
    m = watch.WatchMetrics(reg)
    m.set_drift("o/r", None)
    assert "triage_input_psi{" not in generate_latest(reg).decode()
    r = {"psi": dict.fromkeys(drift.FEATURES, 0.01), "share": 0.0, "n": 150, "consecutive_days": 2}
    m.set_drift("o/r", r)
    text = generate_latest(reg).decode()
    assert text.count("triage_input_psi{") == len(drift.FEATURES)
    assert 'triage_input_drift_days{repo="o/r"} 2.0' in text


@pytest.fixture
def conn() -> Iterator[Any]:
    load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    try:
        c = psycopg.connect(url, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    with c:
        store.ensure_schema(c)
        for t in ("drift_features", "drift_daily"):
            c.execute(f"DELETE FROM {t} WHERE repo = 'test/watch'")  # noqa: S608
        c.commit()
        yield c
        for t in ("drift_features", "drift_daily"):
            c.execute(f"DELETE FROM {t} WHERE repo = 'test/watch'")  # noqa: S608
        c.commit()


def test_consecutive_days_need_an_unbroken_run_ending_today(conn):
    today = date(2026, 12, 24)
    for back, drifted in ((4, True), (3, False), (2, True), (1, True), (0, True)):
        store.save_day(conn, "test/watch", today - timedelta(days=back), drifted, 0.3, 150)
    assert store.consecutive_drift_days(conn, "test/watch", today) == 3
    store.save_day(conn, "test/watch", today, False, 0.0, 150)
    assert store.consecutive_drift_days(conn, "test/watch", today) == 0


def test_evaluate_drift_needs_100_issues_and_flags_a_shifted_window(conn):
    rng = np.random.default_rng(0)
    cols = {f: rng.lognormal(3, 1, 3000) for f in drift.NUMERIC}
    cols["pred_type"] = rng.choice(["bug", "enhancement"], 3000)
    cols["top_area"] = rng.choice(["a", "b", "c", "d"], 3000)
    profile = drift.build_profile(pd.DataFrame(cols))
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    for i in range(150):
        f = {k: (float(v[i]) if k in drift.NUMERIC else str(v[i])) for k, v in cols.items()}
        f["body_chars"] *= 0.2  # the window's bodies are much shorter than the reference's
        store.save_features(conn, "test/watch", i, now - timedelta(hours=i), f)
    r = watch.evaluate_drift(conn, profile, "test/watch", now)
    assert r is not None and r["dataset_drift"] and "body_chars" in r["flagged"]  # type: ignore[operator]
    assert r["consecutive_days"] == 1
    conn.execute("DELETE FROM drift_features WHERE repo = 'test/watch' AND issue_number >= 60")
    conn.commit()
    assert watch.evaluate_drift(conn, profile, "test/watch", now) is None  # under 100 issues
