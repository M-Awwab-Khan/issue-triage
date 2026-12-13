from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.errors
import pytest

from triage.data.clean import (
    DELETED,
    author_hash,
    build_frame,
    clean_issue,
    labels_at,
)
from triage.data.mapping import LabelMapping, load_mapping
from triage.data.schemas import load_processed, validate

SCHEMA_ERRORS = (pandera.errors.SchemaError, pandera.errors.SchemaErrors)
MAPPING = load_mapping(Path("configs/label_mapping.yaml"))
SALT = "test-salt"
AS_OF = datetime(2026, 12, 13, tzinfo=UTC)
USER = {"login": "alice", "__typename": "User"}


def ev(kind: str, label: str, ts: str, actor: dict[str, Any] | None = USER) -> dict[str, Any]:
    return {"__typename": kind, "createdAt": ts, "label": {"name": label}, "actor": actor}


def add(label: str, ts: str, actor: dict[str, Any] | None = USER) -> dict[str, Any]:
    return ev("LabeledEvent", label, ts, actor)


def remove(label: str, ts: str, actor: dict[str, Any] | None = USER) -> dict[str, Any]:
    return ev("UnlabeledEvent", label, ts, actor)


def issue(events: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    node = {
        "number": 1,
        "title": "t",
        "body": "b",
        "createdAt": "2026-01-01T00:00:00+00:00",
        "authorAssociation": "NONE",
        "author": {"login": "Bob", "__typename": "User"},
        "state": "CLOSED",
        "stateReason": "COMPLETED",
        "timelineItems": {"nodes": events},
    }
    node.update(over)
    return node


def row(events: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    r = clean_issue(issue(events, **over), MAPPING, SALT, AS_OF)
    assert r is not None
    return r


def test_mapping_loads_expected_targets() -> None:
    assert MAPPING.ground_truth_days == 3
    assert MAPPING.types == ["bug", "enhancement", "discussion", "documentation"]
    assert len(MAPPING.areas) == 28
    assert not {"topic:visualscript", "topic:codestyle", "topic:tests"} & set(MAPPING.areas)


def test_labels_are_read_as_of_the_cutoff_not_later() -> None:
    cutoff = datetime(2026, 1, 4, tzinfo=UTC)
    events = [
        add("bug", "2026-01-01T05:00:00Z"),
        add("topic:editor", "2026-01-05T00:00:00Z"),  # after the 3-day window
    ]
    labels, _ = labels_at(events, cutoff, MAPPING)
    assert labels == {"bug"}


def test_remove_then_readd_replays_in_time_order() -> None:
    events = [
        remove("bug", "2026-01-02T00:00:00Z"),
        add("bug", "2026-01-01T00:00:00Z"),  # out of order in the list on purpose
        add("enhancement", "2026-01-01T01:00:00Z"),
        remove("enhancement", "2026-01-03T00:00:00Z"),
    ]
    labels, _ = labels_at(events, datetime(2026, 1, 4, tzinfo=UTC), MAPPING)
    assert labels == set()


def test_bot_applied_labels_are_not_counted() -> None:
    bot = {"login": "triage[bot]", "__typename": "Bot"}
    events = [add("bug", "2026-01-01T00:00:00Z", bot), add("topic:core", "2026-01-01T00:00:00Z")]
    labels, _ = labels_at(events, datetime(2026, 1, 4, tzinfo=UTC), MAPPING)
    assert labels == {"topic:core"}


def test_loose_bot_name_is_not_a_bot() -> None:
    human = {"login": "benbot", "__typename": "User"}
    labels, _ = labels_at(
        [add("bug", "2026-01-01T00:00:00Z", human)], datetime(2026, 1, 4, tzinfo=UTC), MAPPING
    )
    assert labels == {"bug"}


def test_deleted_actor_label_is_kept_and_counted() -> None:
    labels, n = labels_at(
        [add("bug", "2026-01-01T00:00:00Z", None)], datetime(2026, 1, 4, tzinfo=UTC), MAPPING
    )
    assert labels == {"bug"} and n == 1


def test_renames_map_old_to_current() -> None:
    m = LabelMapping(**{**MAPPING.model_dump(), "renames": {"old-name": "bug"}})
    labels, _ = labels_at(
        [add("old-name", "2026-01-01T00:00:00Z")], datetime(2026, 1, 4, tzinfo=UTC), m
    )
    assert labels == {"bug"}


def test_type_single_none_and_conflict() -> None:
    one = row([add("bug", "2026-01-01T00:00:00Z")])
    assert one["type"] == "bug" and not one["type_conflict"]
    none = row([add("topic:core", "2026-01-01T00:00:00Z")])
    assert none["type"] is None and none["type_labels"] == []
    both = row([add("bug", "2026-01-01T00:00:00Z"), add("enhancement", "2026-01-01T00:00:00Z")])
    assert (
        both["type"] is None
        and both["type_conflict"]
        and both["type_labels"] == ["bug", "enhancement"]
    )


def test_flags_and_areas_follow_the_mapping() -> None:
    r = row(
        [
            add("bug", "2026-01-01T00:00:00Z"),
            add("regression", "2026-01-01T00:00:00Z"),
            add("topic:editor", "2026-01-01T00:00:00Z"),
            add("topic:visualscript", "2026-01-01T00:00:00Z"),  # not in the mapping: dropped
        ]
    )
    assert r["flag_regression"] and not r["flag_crash"]
    assert r["areas"] == ["topic:editor"]


def test_labels_settled_only_after_the_window() -> None:
    recent = clean_issue(issue([], createdAt="2026-12-12T00:00:00+00:00"), MAPPING, SALT, AS_OF)
    assert recent is not None and recent["labels_settled"] is False
    assert row([])["labels_settled"] is True


def test_author_hash_is_keyed_stable_case_insensitive_and_hides_the_login() -> None:
    h = author_hash("Bob", SALT)
    assert h == author_hash("bob", SALT) and len(h) == 16 and "bob" not in h
    assert h != author_hash("Bob", "other-salt")
    assert author_hash(None, SALT) == DELETED


def test_bot_authored_issue_is_dropped_but_loose_name_is_kept() -> None:
    bot = issue([], author={"login": "dependabot[bot]", "__typename": "Bot"})
    assert clean_issue(bot, MAPPING, SALT, AS_OF) is None
    kept = issue([], author={"login": "benbot", "__typename": "User"})
    assert clean_issue(kept, MAPPING, SALT, AS_OF) is not None


def test_deleted_author_and_closed_as_duplicate_outcome() -> None:
    closed = {
        "__typename": "ClosedEvent",
        "createdAt": "2026-02-01T00:00:00Z",
        "stateReason": "DUPLICATE",
        "duplicateOf": {"number": 42},
    }
    r = row([closed], author=None, stateReason="DUPLICATE")
    assert r["author_hash"] == DELETED
    assert r["outcome_closed_as_duplicate"] and r["outcome_duplicate_of"] == 42
    assert r["outcome_n_duplicates_marked"] == 0


def test_marked_as_duplicate_event_on_own_timeline_means_canonical_not_duplicate() -> None:
    """GitHub puts the event on the ORIGINAL issue (canonical == this issue). It must not make
    this issue count as closed-as-duplicate (that bug inflated the count from 829 to 2,202)."""
    marked = {
        "__typename": "MarkedAsDuplicateEvent",
        "createdAt": "2026-02-01T00:00:00Z",
        "canonical": {"number": 1},  # node() uses number=1
        "duplicate": {"number": 77},
    }
    r = row([marked], stateReason="COMPLETED")
    assert not r["outcome_closed_as_duplicate"] and r["outcome_duplicate_of"] is None
    assert r["outcome_n_duplicates_marked"] == 1


def test_duplicate_reason_without_refetched_field_has_no_original() -> None:
    """Nodes fetched before the duplicate fields existed: closed as duplicate, original unknown."""
    r = row(
        [{"__typename": "ClosedEvent", "createdAt": "2026-02-01T00:00:00Z"}],
        stateReason="DUPLICATE",
    )
    assert r["outcome_closed_as_duplicate"] and r["outcome_duplicate_of"] is None


def frame(nodes: list[dict[str, Any]]) -> pd.DataFrame:
    df, _ = build_frame(nodes, MAPPING, SALT, AS_OF)
    return df


def test_build_frame_passes_schema_and_never_contains_the_login() -> None:
    nodes = [issue([add("bug", "2026-01-01T00:00:00Z")], number=1), issue([], number=2)]
    df = frame(nodes)
    validate(df, MAPPING)
    assert (
        "Bob" not in df.to_csv()
        and "bob" not in df.drop(columns=["title", "body"]).to_csv().lower()
    )


def test_report_counts() -> None:
    nodes = [
        issue([], number=1),
        issue([], number=2, author={"login": "x[bot]", "__typename": "Bot"}),
        issue([], number=3, author=None),
    ]
    _, report = build_frame(nodes, MAPPING, SALT, AS_OF)
    assert report["raw_issues"] == 3 and report["dropped_bot_authored"] == 1
    assert report["kept"] == 2 and report["deleted_author"] == 1


def test_schema_rejects_unknown_column_bad_area_and_type_mismatch() -> None:
    good = frame([issue([add("bug", "2026-01-01T00:00:00Z")])])
    with pytest.raises(SCHEMA_ERRORS):
        validate(good.assign(login="bob"), MAPPING)  # raw username must not sneak in
    bad_area = good.copy()
    bad_area["areas"] = [["topic:visualscript"]]
    with pytest.raises(SCHEMA_ERRORS):
        validate(bad_area, MAPPING)
    mismatch = good.copy()
    mismatch["type"] = None  # one type label stands but type is null
    with pytest.raises(SCHEMA_ERRORS):
        validate(mismatch, MAPPING)
    dup_ids = pd.concat([good, good], ignore_index=True)
    with pytest.raises(SCHEMA_ERRORS):
        validate(dup_ids, MAPPING)


def test_parquet_round_trip_validates_on_load(tmp_path: Path) -> None:
    df = frame(
        [issue([add("bug", "2026-01-01T00:00:00Z"), add("topic:core", "2026-01-01T00:00:00Z")])]
    )
    path = tmp_path / "issues.parquet"
    validate(df, MAPPING).to_parquet(path, index=False)
    loaded = load_processed(path, MAPPING)
    assert loaded.loc[0, "areas"] == ["topic:core"] and loaded.loc[0, "type"] == "bug"
