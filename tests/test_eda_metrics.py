from pathlib import Path
from typing import Any

import pandas as pd

from triage.data.mapping import load_mapping
from triage.eda import metrics as m

MAPPING = load_mapping(Path("configs/label_mapping.yaml"))
USER = {"login": "alice", "__typename": "User"}
BOT = {"login": "ci[bot]", "__typename": "Bot"}


def ev(kind: str, label: str, ts: str, actor: dict[str, Any] | None = USER) -> dict[str, Any]:
    return {"__typename": kind, "createdAt": ts, "label": {"name": label}, "actor": actor}


def node(events: list[dict[str, Any]], number: int = 1) -> dict[str, Any]:
    return {
        "number": number,
        "createdAt": "2026-01-01T00:00:00+00:00",
        "timelineItems": {"nodes": events},
    }


def test_latency_is_hours_to_first_human_application() -> None:
    n = node(
        [
            ev("LabeledEvent", "bug", "2026-01-01T06:00:00Z"),
            ev("UnlabeledEvent", "bug", "2026-01-01T07:00:00Z"),
            ev("LabeledEvent", "bug", "2026-01-02T00:00:00Z"),  # re-added: first time still counts
            ev("LabeledEvent", "topic:core", "2026-01-01T12:00:00Z", BOT),  # bot: ignored
            ev("LabeledEvent", "not-in-mapping", "2026-01-01T01:00:00Z"),
        ]
    )
    lat, _ = m.scan_labels([n], MAPPING)
    assert (
        list(lat["label"]) == ["bug"]
        and lat.loc[0, "hours"] == 6.0
        and lat.loc[0, "kind"] == "type"
    )


def test_changes_compare_cutoff_state_with_final_state() -> None:
    n = node(
        [
            ev("LabeledEvent", "bug", "2026-01-01T01:00:00Z"),
            ev("LabeledEvent", "topic:editor", "2026-01-01T02:00:00Z"),
            # after the 3-day cutoff: type swapped, area untouched
            ev("UnlabeledEvent", "bug", "2026-01-10T00:00:00Z"),
            ev("LabeledEvent", "enhancement", "2026-01-10T00:00:00Z"),
        ]
    )
    _, chg = m.scan_labels([n], MAPPING)
    r = chg.iloc[0]
    assert r["type_changed_after_cutoff"] and not r["area_changed_after_cutoff"]
    assert r["n_types_ever"] == 2 and r["n_removed"] == 1


def test_late_first_label_counts_as_gained_after_cutoff() -> None:
    _, chg = m.scan_labels([node([ev("LabeledEvent", "bug", "2026-02-01T00:00:00Z")])], MAPPING)
    s = m.change_summary(chg)
    assert s["type_gained_after_cutoff"] == 1.0 and s["type_changed_after_cutoff"] == 1.0


def test_latency_summary_window_share() -> None:
    lat = pd.DataFrame({"kind": ["type"] * 4, "hours": [1.0, 10.0, 70.0, 200.0]})
    out = m.latency_summary(lat)
    assert out.loc["type", "n"] == 4 and out.loc["type", "within_3d"] == 0.75


def test_template_and_code_detection() -> None:
    body = "### Issue description\nx\n### System information\ny\n### Steps to reproduce\nz"
    assert m.template_used(body) and not m.template_used("just text")
    assert m.has_code_block("a\n```\ncode\n```") and not m.has_code_block("a ``` open only")


def test_prose_for_language_drops_code_urls_and_headings() -> None:
    body = "### Heading\nreal words here\n```\nprint(1)\n```\nsee https://x.y/z now"
    out = m.prose_for_language("Title", body)
    assert "print" not in out and "https" not in out and "Heading" not in out
    assert "real words here" in out and out.startswith("Title.")


def test_non_english_share_flags_confident_non_english() -> None:
    en = (
        "The editor crashes when I open a scene with many nodes and then try to save it again. " * 3
    )
    es = (
        "El editor se cierra de repente cuando abro una escena con muchos nodos "
        "e intento guardarla. " * 3
    )
    df = pd.DataFrame(
        {
            "created_at": pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True),
            "title": ["t1", "t2"],
            "body": [en, es],
        }
    )
    out = m.non_english_share(df, sample=2)
    assert sorted(out["non_english"].tolist()) == [False, True]


def test_daily_counts_fills_gaps_with_zero() -> None:
    df = pd.DataFrame(
        {"created_at": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-04"], utc=True)}
    )
    d = m.daily_counts(df)
    assert d.tolist() == [2, 0, 0, 1]


def test_weekday_share_sums_to_one() -> None:
    idx = pd.date_range("2026-01-01", periods=14, freq="D", tz="UTC")
    s = m.weekday_share(pd.Series(range(14), index=idx), "2026-01-01")
    assert abs(s.sum() - 1.0) < 1e-9 and len(s) == 7


def test_weekly_spikes_finds_the_burst_and_ignores_noise() -> None:
    idx = pd.date_range("2025-01-06", periods=7 * 60, freq="D", tz="UTC")
    vals = [10 + (i % 3) for i in range(len(idx))]
    for i in range(7 * 45, 7 * 46):  # one very busy week
        vals[i] = 60
    spikes = m.weekly_spikes(pd.Series(vals, index=idx))
    assert len(spikes) == 1 and spikes["week_issues"].iloc[0] > 300


def test_release_effect_ratio() -> None:
    idx = pd.date_range("2026-01-01", periods=60, freq="D", tz="UTC")
    vals = [10] * 60
    for i in range(40, 47):  # week after the release on day 40
        vals[i] = 30
    rel = pd.DataFrame({"tag": ["4.9-stable"], "published_at": [idx[40]]})
    out = m.release_effect(pd.Series(vals, index=idx), rel)
    assert out.loc[0, "ratio"] == 3.0 and out.loc[0, "issues_after"] == 210


def test_release_effect_skips_releases_without_enough_history() -> None:
    idx = pd.date_range("2026-01-01", periods=30, freq="D", tz="UTC")
    rel = pd.DataFrame({"tag": ["x"], "published_at": [idx[5]]})
    assert m.release_effect(pd.Series([1] * 30, index=idx), rel).empty


def dup_node(number: int, created: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    return {"number": number, "createdAt": created, "timelineItems": {"nodes": events}}


def closed_dup(original: int) -> dict[str, Any]:
    return {"__typename": "ClosedEvent", "duplicateOf": {"number": original}}


def marked(canonical: int, duplicate: int) -> dict[str, Any]:
    return {
        "__typename": "MarkedAsDuplicateEvent",
        "canonical": {"number": canonical},
        "duplicate": {"number": duplicate},
    }


def test_pairs_come_from_both_sides_and_merge_when_they_agree() -> None:
    nodes = [
        dup_node(1, "2026-01-01T00:00:00+00:00", [marked(1, 2), marked(1, 3)]),  # original side
        dup_node(2, "2026-01-11T00:00:00+00:00", [closed_dup(1)]),  # same pair, duplicate side
        dup_node(3, "2026-01-21T00:00:00+00:00", []),
        dup_node(4, "2026-01-31T00:00:00+00:00", [closed_dup(99)]),  # original 99 not in dataset
    ]
    pairs, created = m.duplicate_pairs(nodes)
    got = {(r.duplicate, r.original): (r.closed_side, r.marked_side) for r in pairs.itertuples()}
    assert got == {(2, 1): (True, True), (3, 1): (False, True), (4, 99): (True, False)}
    s = m.pair_stats(pairs, created)
    assert s["pairs_union"] == 3 and s["closed_side"] == 2 and s["marked_side"] == 2
    assert s["both_sides"] == 1 and s["both_issues_in_dataset"] == 2
    assert s["named_original_older"] == 2 and s["gap_days_median_when_original_older"] == 15.0
    assert s["distinct_originals"] == 1 and s["max_duplicates_per_original"] == 2
    assert s["by_duplicate_year"] == {2026: 2}


def test_pair_stats_counts_originals_newer_than_their_duplicate() -> None:
    nodes = [
        dup_node(1, "2026-02-01T00:00:00+00:00", [closed_dup(2)]),  # duplicate older than original
        dup_node(2, "2026-03-01T00:00:00+00:00", []),
    ]
    pairs, created = m.duplicate_pairs(nodes)
    s = m.pair_stats(pairs, created)
    assert s["named_original_newer"] == 1 and s["named_original_older"] == 0


def test_no_pairs_gives_empty_stats() -> None:
    pairs, created = m.duplicate_pairs([dup_node(1, "2026-01-01T00:00:00+00:00", [])])
    s = m.pair_stats(pairs, created)
    assert s["pairs_union"] == 0 and s["max_duplicates_per_original"] == 0
