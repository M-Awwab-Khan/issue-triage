"""Cleaned layer: raw Postgres issues -> one validated row per issue.

Rules (see docs/PLAN.md Phase 0 and docs/decisions.md):
- Labels are reconstructed from the timeline as they stood `ground_truth_days` after creation,
  keeping only labels whose adding actor is not a bot. Events with a deleted (null) actor are
  kept and counted, because a deleted account is not evidence of automation.
- Model inputs are only what existed at creation: title, body, author association. Everything
  derived from later events is in the type/areas/flag columns (targets) or `outcome_*` columns.
- Usernames are replaced by a keyed hash (HASH_SALT). Bot-authored issues are dropped.
- Limitation: `body` is the current body (it may include edits after creation), and @mentions
  inside text are not scrubbed (that would corrupt godot's @export-style annotations). The
  dataset is private and never published.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from dotenv import load_dotenv

from triage.data.mapping import LabelMapping, load_mapping
from triage.data.schemas import validate
from triage.ingest.export_raw import read_payloads
from triage.ingest.label_actors import is_bot

DELETED = "deleted"


def author_hash(login: str | None, salt: str) -> str:
    """Keyed, stable pseudonym for a username (16 hex chars); 'deleted' for removed accounts."""
    if not login:
        return DELETED
    return hmac.new(salt.encode(), login.lower().encode(), hashlib.sha256).hexdigest()[:16]


def actor_is_bot(actor: dict[str, Any] | None, mapping: LabelMapping) -> bool:
    if not actor:
        return False
    login = actor.get("login") or ""
    return login in mapping.bot_logins or is_bot(login, actor.get("__typename") or "")


def labels_at(
    events: Iterable[dict[str, Any]], cutoff: datetime, mapping: LabelMapping
) -> tuple[set[str], int]:
    """Human-applied labels standing at `cutoff`, and how many came from a deleted (null) actor.

    Replays label add/remove events in time order. A label added by a bot is not counted.
    """
    state: dict[str, dict[str, Any] | None] = {}
    relevant = [e for e in events if e["__typename"] in ("LabeledEvent", "UnlabeledEvent")]
    for e in sorted(relevant, key=lambda e: e["createdAt"]):  # stable for equal timestamps
        if datetime.fromisoformat(e["createdAt"]) > cutoff:
            break
        name = mapping.canonical(e["label"]["name"])
        if e["__typename"] == "LabeledEvent":
            state[name] = e.get("actor")
        else:
            state.pop(name, None)
    human = {n: a for n, a in state.items() if not actor_is_bot(a, mapping)}
    return set(human), sum(1 for a in human.values() if a is None)


def clean_issue(
    node: dict[str, Any], mapping: LabelMapping, salt: str, as_of: datetime
) -> dict[str, Any] | None:
    """One cleaned row, or None if the issue is dropped (bot-authored)."""
    author = node.get("author")
    if author and (
        author["login"] in mapping.bot_logins or is_bot(author["login"], author["__typename"])
    ):
        return None
    created = datetime.fromisoformat(node["createdAt"])
    cutoff = created + timedelta(days=mapping.ground_truth_days)
    events = node["timelineItems"]["nodes"]
    labels, n_deleted_actor = labels_at(events, cutoff, mapping)
    types = [t for t in mapping.types if t in labels]
    closed_as_duplicate = node["stateReason"] == "DUPLICATE"
    # The issue this one was closed as a duplicate of (ClosedEvent.duplicateOf). Only present in
    # nodes fetched after the duplicate fields were added to the sync query.
    duplicate_of = None
    if closed_as_duplicate:
        for e in reversed(events):
            if e["__typename"] == "ClosedEvent" and e.get("duplicateOf"):
                duplicate_of = e["duplicateOf"]["number"]
                break
    # A MarkedAsDuplicateEvent on THIS issue's timeline means another issue was marked as a
    # duplicate of it (canonical == this issue). It does not mean this issue is a duplicate.
    n_marked = sum(
        1
        for e in events
        if e["__typename"] == "MarkedAsDuplicateEvent"
        and (e.get("canonical") or {}).get("number") == node["number"]
    )
    return {
        "issue_number": node["number"],
        "created_at": created,
        "cutoff_at": cutoff,
        "labels_settled": cutoff <= as_of,
        "title": node["title"] or "",
        "body": node["body"] or "",
        "author_association": node["authorAssociation"],
        "author_hash": author_hash(author["login"] if author else None, salt),
        "type": types[0] if len(types) == 1 else None,
        "type_conflict": len(types) > 1,
        "type_labels": types,
        "areas": [a for a in mapping.areas if a in labels],
        **{f"flag_{f}": f in labels for f in mapping.flags},
        "n_deleted_actor_labels": n_deleted_actor,
        "outcome_state": node["state"],
        "outcome_state_reason": node["stateReason"],
        "outcome_closed_as_duplicate": closed_as_duplicate,
        "outcome_duplicate_of": duplicate_of,
        "outcome_n_duplicates_marked": n_marked,
    }


def build_frame(
    nodes: Iterable[dict[str, Any]], mapping: LabelMapping, salt: str, as_of: datetime
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dropped_bot = total = 0
    for node in nodes:
        total += 1
        row = clean_issue(node, mapping, salt, as_of)
        if row is None:
            dropped_bot += 1
        else:
            rows.append(row)
    df = pd.DataFrame(rows)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df["cutoff_at"] = pd.to_datetime(df["cutoff_at"], utc=True)
    report: dict[str, Any] = {
        "mapping_version": mapping.version,
        "raw_issues": total,
        "dropped_bot_authored": dropped_bot,
        "kept": len(df),
        "labels_settled": int(df["labels_settled"].sum()),
        "deleted_author": int((df["author_hash"] == DELETED).sum()),
        "with_deleted_actor_label": int((df["n_deleted_actor_labels"] > 0).sum()),
        "type_counts": dict(Counter(df["type"].fillna("none"))),
        "type_conflicts": int(df["type_conflict"].sum()),
        "any_area": int((df["areas"].map(len) > 0).sum()),
        "outcome_closed_as_duplicate": int(df["outcome_closed_as_duplicate"].sum()),
        "duplicate_of_resolved": int(df["outcome_duplicate_of"].notna().sum()),
        "canonical_of_marked_duplicates": int((df["outcome_n_duplicates_marked"] > 0).sum()),
    }
    return df, report


def stream_nodes(conn: psycopg.Connection[Any], repo: str) -> Iterable[dict[str, Any]]:
    with conn.cursor(name="clean_issues") as cur:
        cur.itersize = 2000
        cur.execute("SELECT payload FROM raw_issues WHERE repo = %s ORDER BY number", (repo,))
        for (payload,) in cur:
            yield payload


def stream_raw_parquet(path: Path) -> Iterable[dict[str, Any]]:
    """Issue nodes from the DVC-tracked raw export (the pipeline's input)."""
    for payload in read_payloads(path):
        yield json.loads(payload)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the cleaned issues Parquet from raw")
    parser.add_argument("--raw", type=Path, default=Path("data/raw/issues.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/issues.parquet"))
    parser.add_argument("--report", type=Path, default=Path("data/processed/report.json"))
    parser.add_argument("--mapping", type=Path, default=Path("configs/label_mapping.yaml"))
    args = parser.parse_args()
    load_dotenv()
    salt = os.environ["HASH_SALT"]
    mapping = load_mapping(args.mapping)
    df, report = build_frame(stream_raw_parquet(args.raw), mapping, salt, datetime.now(UTC))
    df = validate(df, mapping)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    report["parquet_sha256"] = file_sha256(args.out)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
