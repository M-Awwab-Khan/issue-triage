import hashlib
import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
import pyarrow.parquet as pq
import pytest
from dotenv import load_dotenv

from triage.data.clean import build_frame, stream_raw_parquet
from triage.data.mapping import load_mapping
from triage.ingest import sync
from triage.ingest.export_raw import SCHEMA, export_raw, read_payloads, rows_to_table

MAPPING = load_mapping(Path("configs/label_mapping.yaml"))
T = datetime(2026, 1, 1, tzinfo=UTC)


def node(number: int) -> dict[str, Any]:
    return {
        "id": f"I_{number}",
        "number": number,
        "title": f"t{number}",
        "body": "b",
        "createdAt": "2026-01-01T00:00:00+00:00",
        "updatedAt": "2026-01-02T00:00:00+00:00",
        "authorAssociation": "NONE",
        "author": {"login": "bob", "__typename": "User"},
        "state": "OPEN",
        "stateReason": None,
        "timelineItems": {
            "nodes": [
                {
                    "__typename": "LabeledEvent",
                    "createdAt": "2026-01-01T01:00:00Z",
                    "actor": {"login": "alice", "__typename": "User"},
                    "label": {"name": "bug"},
                }
            ]
        },
    }


def write(path: Path, nodes: list[dict[str, Any]]) -> None:
    rows = [("o/r", n["number"], T, T, json.dumps(n)) for n in nodes]
    with pq.ParquetWriter(path, SCHEMA, compression="zstd") as w:
        w.write_table(rows_to_table(rows))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_same_rows_give_identical_bytes(tmp_path: Path) -> None:
    """DVC hashes the file, so an unchanged dataset must serialize identically."""
    write(tmp_path / "a.parquet", [node(1), node(2)])
    write(tmp_path / "b.parquet", [node(1), node(2)])
    assert sha(tmp_path / "a.parquet") == sha(tmp_path / "b.parquet")


def test_payloads_round_trip_in_order(tmp_path: Path) -> None:
    write(tmp_path / "raw.parquet", [node(1), node(2), node(3)])
    assert [json.loads(p)["number"] for p in read_payloads(tmp_path / "raw.parquet", batch=2)] == [
        1,
        2,
        3,
    ]


def test_cleaning_from_parquet_equals_cleaning_from_memory(tmp_path: Path) -> None:
    nodes = [node(1), node(2)]
    write(tmp_path / "raw.parquet", nodes)
    as_of = datetime(2026, 12, 13, tzinfo=UTC)
    from_file, rep_file = build_frame(
        stream_raw_parquet(tmp_path / "raw.parquet"), MAPPING, "s", as_of
    )
    from_mem, rep_mem = build_frame(nodes, MAPPING, "s", as_of)
    assert from_file.equals(from_mem) and rep_file == rep_mem


def test_empty_export_has_the_schema(tmp_path: Path) -> None:
    with pq.ParquetWriter(tmp_path / "e.parquet", SCHEMA) as w:
        w.write_table(rows_to_table([]))
    assert pq.read_table(tmp_path / "e.parquet").schema.equals(SCHEMA)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[Any]]:
    load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    try:
        c = psycopg.connect(url, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable")
    with c:
        sync.ensure_schema(c)
        c.execute("DELETE FROM raw_issues WHERE repo = 'test/export'")
        c.commit()
        yield c
        c.rollback()
        c.execute("DELETE FROM raw_issues WHERE repo = 'test/export'")
        c.commit()


@pytest.mark.integration
def test_export_from_postgres_is_ordered_and_repeatable(
    conn: psycopg.Connection[Any], tmp_path: Path
) -> None:
    for n in (3, 1, 2):
        conn.execute(sync.UPSERT, sync.to_row("test/export", node(n)))
    conn.commit()
    assert export_raw(conn, "test/export", tmp_path / "a.parquet", batch=2) == 3
    nums = [json.loads(p)["number"] for p in read_payloads(tmp_path / "a.parquet")]
    assert nums == [1, 2, 3]
    # re-upserting changes fetched_at only; the export must not change
    for n in (1, 2, 3):
        conn.execute(sync.UPSERT, sync.to_row("test/export", node(n)))
    conn.commit()
    export_raw(conn, "test/export", tmp_path / "b.parquet", batch=2)
    assert sha(tmp_path / "a.parquet") == sha(tmp_path / "b.parquet")
