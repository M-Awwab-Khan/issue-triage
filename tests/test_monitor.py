"""Phase 8.2: live ground truth and live quality scores (rules L1 to L5).

Pure tests (truth, scoring, gauges) run anywhere; the scoring-job tests need Postgres and skip
without it, like the store tests.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import psycopg
import pytest
from dotenv import load_dotenv

from triage.data.clean import labels_at
from triage.data.mapping import load_mapping
from triage.eval.metrics import evaluate
from triage.eval.multilabel import evaluate_multilabel
from triage.monitor import live, store, truth
from triage.monitor.metrics import LiveQualityMetrics
from triage.monitor.scoring import (
    MIN_CLASS,
    MIN_ISSUES,
    ScoredIssue,
    pred_from_result,
    publishable_classes,
    score_area,
    score_type,
)
from triage.nn.encode import TYPES
from triage.service import obs
from triage.service import store as results_store
from triage.service.github_read import Issue

MAPPING = load_mapping()
AREAS = MAPPING.areas
CREATED = "2026-11-01T10:00:00Z"


def ev(kind: str, at: str, label: str, actor: dict[str, Any] | None) -> dict[str, Any]:
    return {"event": kind, "created_at": at, "label": {"name": label}, "actor": actor}


HUMAN = {"login": "maintainer", "type": "User"}
BOT = {"login": "github-actions[bot]", "type": "Bot"}


# ---- truth: the same function as the offline data, fed REST events ----------------------------


def test_truth_matches_the_offline_function_on_the_same_events() -> None:
    rest = [
        ev("labeled", "2026-11-01T10:05:00Z", "bug", HUMAN),
        ev("labeled", "2026-11-01T10:06:00Z", "topic:editor", HUMAN),
        ev("labeled", "2026-11-02T09:00:00Z", "topic:core", BOT),  # a bot: ignored
        ev("labeled", "2026-11-03T09:00:00Z", "topic:gui", None),  # deleted account: kept
        ev("unlabeled", "2026-11-03T10:00:00Z", "topic:editor", HUMAN),  # removed again
        ev("labeled", "2026-11-05T10:00:00Z", "topic:physics", HUMAN),  # after the 3-day cutoff
    ]
    t = truth.truth_for(CREATED, rest, MAPPING)
    assert t.type == "bug"
    assert t.areas == ("topic:gui",)
    assert t.n_deleted_actor == 1
    cutoff = datetime.fromisoformat(CREATED) + timedelta(days=MAPPING.ground_truth_days)
    offline, deleted = labels_at(truth.to_nodes(rest), cutoff, MAPPING)
    assert offline == {"bug", "topic:gui"} and deleted == 1


def test_two_type_labels_or_none_means_no_type_truth_and_no_area_is_not_a_negative() -> None:
    both = [
        ev("labeled", "2026-11-01T11:00:00Z", "bug", HUMAN),
        ev("labeled", "2026-11-01T11:01:00Z", "enhancement", HUMAN),
    ]
    assert truth.truth_for(CREATED, both, MAPPING).type is None
    none = truth.truth_for(CREATED, [], MAPPING)
    assert none.type is None and none.areas == ()


def test_events_that_are_not_label_changes_are_ignored() -> None:
    rest = [
        {"event": "closed", "created_at": "2026-11-01T11:00:00Z", "actor": HUMAN},
        {"event": "assigned", "created_at": "2026-11-01T11:00:00Z", "actor": HUMAN},
    ]
    assert truth.to_nodes(rest) == []


def test_maturity_is_the_label_cutoff_plus_a_day() -> None:
    assert truth.maturity_days(MAPPING) == MAPPING.ground_truth_days + 1


# ---- scoring: the same numbers as the offline functions (rule L1, by construction) -------------


def make_rows(n: int, seed: int = 0) -> list[ScoredIssue]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        true_a = tuple(sorted(rng.choice(AREAS[:6], size=int(rng.integers(1, 3)), replace=False)))
        pred_a = tuple(
            sorted({*(a for a in true_a if rng.random() < 0.7), AREAS[int(rng.integers(6))]})
        )
        ttype = TYPES[int(rng.integers(len(TYPES)))] if rng.random() < 0.9 else None
        ptype = ttype if (ttype and rng.random() < 0.7) else TYPES[int(rng.integers(len(TYPES)))]
        rows.append(
            ScoredIssue(
                "r/r",
                i,
                "live",
                "m1",
                datetime(2026, 11, 1, tzinfo=UTC),
                str(ptype),
                pred_a,
                pred_a[0],
                ttype,
                true_a,
            )  # fmt: skip
        )
    return rows


def test_area_score_equals_the_offline_function_on_the_same_arrays() -> None:
    rows = make_rows(120)
    got = score_area(rows, AREAS, n_boot=100, seed=3)
    assert got is not None
    index = {a: i for i, a in enumerate(AREAS)}
    y = np.zeros((len(rows), len(AREAS)), bool)
    p = np.zeros_like(y)
    top = np.zeros(len(rows), dtype=np.int64)
    for i, r in enumerate(rows):
        y[i, [index[a] for a in r.true_areas]] = True
        p[i, [index[a] for a in r.pred_areas]] = True
        top[i] = index[r.top_area]
    want = evaluate_multilabel(y, p, top, AREAS, n_boot=100, seed=3)
    assert got.macro_f1 == want.macro_f1
    assert got.micro_f1 == want.micro_f1 and got.p_at_1 == want.p_at_1
    assert (got.macro_low, got.macro_high) == (want.ci["macro_f1"].low, want.ci["macro_f1"].high)


def test_type_score_equals_the_offline_function_and_skips_issues_without_a_type_truth() -> None:
    rows = make_rows(150, seed=1)
    got = score_type(rows, n_boot=100, seed=2)
    assert got is not None
    use = [r for r in rows if r.true_type is not None]
    want = evaluate(
        [str(r.true_type) for r in use], [r.pred_type for r in use], TYPES, n_boot=100, seed=2
    )
    assert got.macro_f1 == want.macro_f1 and got.n == len(use) < len(rows)
    assert got.coverage == len(use) / len(rows)


def test_an_unlabelled_issue_is_left_out_of_the_area_score_not_counted_as_wrong() -> None:
    rows = make_rows(60)
    unlabelled = [
        ScoredIssue("r/r", 900 + i, "live", "m1", datetime(2026, 11, 1, tzinfo=UTC), "bug",
                    ("topic:editor",), "topic:editor", None, ())
        for i in range(20)
    ]  # fmt: skip
    base = score_area(rows, AREAS, n_boot=100)
    more = score_area(rows + unlabelled, AREAS, n_boot=100)
    assert base is not None and more is not None
    assert more.macro_f1 == base.macro_f1 and more.n == base.n
    assert more.coverage < 1.0


def test_publication_rules_overall_needs_30_and_a_class_needs_10_true_positives() -> None:
    small = score_area(make_rows(MIN_ISSUES - 1), AREAS, n_boot=100)
    rare = AREAS[10]  # make_rows only uses the first six areas
    rare_rows = [
        ScoredIssue(
            "r/r", 1000 + i, "live", "m1", datetime(2026, 11, 1, tzinfo=UTC), "bug",
            (rare,), rare, "bug", (rare,),
        )
        for i in range(MIN_CLASS - 1)
    ]  # fmt: skip
    big = score_area(make_rows(300) + rare_rows, AREAS, n_boot=100)
    assert small is not None and big is not None
    assert not small.published and big.published
    classes = publishable_classes(big)
    assert classes and all(big.per_class[c][1] >= MIN_CLASS for c in classes)
    assert rare in big.per_class and rare not in classes  # 9 true positives: withheld


def test_the_prediction_is_read_from_a_stored_result() -> None:
    result = {
        "type": {"label": "bug", "scores": {}},
        "areas": [{"label": "topic:editor", "score": 0.9}, {"label": "topic:gui", "score": 0.6}],
        "areas_suggested": ["topic:editor", "topic:gui"],
    }
    assert pred_from_result(result) == ("bug", ("topic:editor", "topic:gui"), "topic:editor")


# ---- gauges: a withheld value disappears; labels stay in the fixed set -------------------------


def test_gauges_replace_a_whole_window_and_drop_unpublishable_values() -> None:
    m = LiveQualityMetrics()
    big_a, big_t = (
        score_area(make_rows(300), AREAS, n_boot=100),
        score_type(make_rows(300), n_boot=100),
    )
    m.replace("replay", "30d", big_a, big_t)
    text = _expose(m)
    assert 'triage_live_macro_f1{source="replay",stat="value",target="area",window="30d"}' in text
    assert "triage_offline_macro_f1" in text
    assert 'triage_offline_window_macro_f1{stat="p2_5",target="area",window="30d"}' in text
    tiny = score_area(make_rows(5), AREAS, n_boot=100)
    m.replace("replay", "30d", tiny, None)
    text = _expose(m)
    assert "triage_live_macro_f1{" not in text  # too few issues: absent, not zero
    assert 'triage_live_scored_issues{source="replay",target="area",window="30d"}' in text
    keys = {k for fam in m.registry.collect() for s in fam.samples for k in s.labels}
    assert keys <= obs.SAFE_LABEL_KEYS


def _expose(m: LiveQualityMetrics) -> str:
    from prometheus_client import generate_latest

    return generate_latest(m.registry).decode()


def test_repositories_with_our_own_writer_are_never_scored() -> None:
    watch = "godotengine/godot,M-Awwab-Khan/triage-sandbox"
    assert live.human_repos(watch, "M-Awwab-Khan/triage-sandbox") == ["godotengine/godot"]
    assert live.human_repos(watch, "m-awwab-khan/TRIAGE-sandbox") == ["godotengine/godot"]


# ---- the scoring job against Postgres, with a fake GitHub --------------------------------------


class FakeReader:
    def __init__(self, issues: dict[int, Issue | None], events: dict[int, list[dict[str, Any]]]):
        self.issues, self.events, self.calls = issues, events, 0

    def get_issue(self, repo: str, number: int) -> Issue | None:
        self.calls += 1
        return self.issues[number]

    def issue_events(self, repo: str, number: int) -> list[dict[str, Any]]:
        return self.events.get(number, [])


def issue(number: int, created: datetime, author_type: str = "User") -> Issue:
    ts = created.strftime("%Y-%m-%dT%H:%M:%SZ")
    return Issue("test/live", number, "T", "B", ts, ts, "open", author_type)


RESULT = {
    "type": {"label": "bug", "scores": {}},
    "areas": [{"label": "topic:editor", "score": 0.9}],
    "areas_suggested": ["topic:editor"],
    "models": {"label_model": "model_fp32.onnx"},
}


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
        results_store.ensure_schema(c)
        store.ensure_schema(c)
        for t in ("triage_results", "live_scores"):
            c.execute(f"DELETE FROM {t} WHERE repo = 'test/live'")  # noqa: S608
        c.commit()
        yield c
        for t in ("triage_results", "live_scores"):
            c.execute(f"DELETE FROM {t} WHERE repo = 'test/live'")  # noqa: S608
        c.commit()


def put_result(conn: Any, number: int, age_days: float) -> None:
    results_store.save_result(conn, "test/live", number, f"stamp-{number}", RESULT)
    conn.execute(
        "UPDATE triage_results SET created_at = now() - make_interval(secs => %s) "
        "WHERE repo = 'test/live' AND issue_number = %s",
        (age_days * 86400, number),
    )
    conn.commit()


def test_the_job_scores_mature_issues_skips_bots_and_scores_each_issue_once(conn: Any) -> None:
    now = datetime.now(UTC)
    old = now - timedelta(days=6)
    for n in (1, 2, 3, 4):
        put_result(conn, n, age_days=6 if n != 4 else 1)  # issue 4 is too recent
    t1, t2 = ((old + timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ") for m in (5, 6))
    labels = [ev("labeled", t1, "bug", HUMAN), ev("labeled", t2, "topic:editor", HUMAN)]
    reader = FakeReader(
        {1: issue(1, old), 2: issue(2, old, "Bot"), 3: None, 4: issue(4, now)},
        {1: labels},
    )
    m = LiveQualityMetrics()
    n = live.score_new(conn, reader, MAPPING, ["test/live"], m, now)  # type: ignore[arg-type]
    assert n == 1
    rows = conn.execute(
        "SELECT issue_number, skipped, true_type, true_areas, pred_type, source, model_version "
        "FROM live_scores WHERE repo = 'test/live' ORDER BY issue_number"
    ).fetchall()
    assert [(r[0], r[1]) for r in rows] == [(1, None), (2, "bot"), (3, "gone")]
    assert rows[0][2] == "bug" and rows[0][3] == ["topic:editor"] and rows[0][5] == "live"
    assert rows[0][6] == "model_fp32.onnx"
    # a second pass does not fetch the finished issues again
    calls = reader.calls
    assert live.score_new(conn, reader, MAPPING, ["test/live"], m, now) == 0  # type: ignore[arg-type]
    assert reader.calls == calls
    assert all(r.number == 1 for r in store.window(conn, "live", old - timedelta(days=1), now))


def test_a_stored_score_row_holds_label_names_only(conn: Any) -> None:
    row = ScoredIssue(
        "test/live", 9, "replay", "m", datetime(2026, 11, 1, tzinfo=UTC), "bug",
        ("topic:editor",), "topic:editor", "bug", ("topic:editor",),
    )  # fmt: skip
    assert store.save(conn, row) is True
    assert store.save(conn, row) is False  # one row per issue, source and model
    cols = [
        r[0]
        for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'live_scores'"
        ).fetchall()
    ]
    assert not {"title", "body", "text", "author", "login"} & set(cols)
