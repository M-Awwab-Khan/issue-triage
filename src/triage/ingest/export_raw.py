"""Export the raw Postgres layer to one Parquet file that DVC can version.

Streams in batches (low memory). Output is deterministic for unchanged data: rows ordered by
issue number, `fetched_at` excluded (it changes on every upsert), payload serialized by Postgres.
Private data (usernames, bodies): the file stays out of git and is tracked by DVC only.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv

SCHEMA = pa.schema(
    [
        ("repo", pa.string()),
        ("number", pa.int64()),
        ("created_at", pa.timestamp("us", tz="UTC")),
        ("updated_at", pa.timestamp("us", tz="UTC")),
        ("payload", pa.string()),  # the full GraphQL node as JSON text
    ]
)


def rows_to_table(rows: list[tuple[Any, ...]]) -> pa.Table:
    cols: list[Any] = list(zip(*rows, strict=True)) if rows else [[] for _ in SCHEMA]
    return pa.Table.from_arrays(
        [pa.array(c, type=f.type) for c, f in zip(cols, SCHEMA, strict=True)], schema=SCHEMA
    )


def export_raw(conn: psycopg.Connection[Any], repo: str, out: Path, batch: int = 5000) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with pq.ParquetWriter(out, SCHEMA, compression="zstd") as writer:
        with conn.cursor(name="export_raw") as cur:
            cur.itersize = batch
            cur.execute(
                "SELECT repo, number, created_at, updated_at, payload::text FROM raw_issues "
                "WHERE repo = %s ORDER BY number",
                (repo,),
            )
            while chunk := cur.fetchmany(batch):
                writer.write_table(rows_to_table(chunk))
                n += len(chunk)
    return n


def read_payloads(path: Path, batch: int = 2000) -> Iterator[str]:
    """Yield each issue's JSON payload text from an exported file, in batches."""
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch, columns=["payload"]):
        yield from b.column("payload").to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export raw issues from Postgres to Parquet")
    parser.add_argument("--repo", default="godotengine/godot")
    parser.add_argument("--out", type=Path, default=Path("data/raw/issues.parquet"))
    args = parser.parse_args()
    load_dotenv()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        n = export_raw(conn, args.repo, args.out)
    print(f"exported {n} issues to {args.out}")


if __name__ == "__main__":
    main()
