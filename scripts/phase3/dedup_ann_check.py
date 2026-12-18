"""Phase 3.2 step 3: does approximate search in pgvector (HNSW) match exact search?

Usage: python scripts/phase3/dedup_ann_check.py minilm [--keep]

Offline evaluation uses EXACT search (brute-force dot products). The service will use pgvector with
an HNSW index, which is approximate: it may skip a true neighbour to be fast. This script measures
how much that costs, on the 700 test queries, with the as-of rule applied INSIDE the database
(`WHERE row_id < query_row`: candidates are strictly earlier issues).

The as-of filter is the interesting part. HNSW first finds nearby vectors across the whole table,
then the filter removes later issues, so a plain query can return fewer than k rows. pgvector 0.8
has "iterative scan" that keeps searching until enough rows pass the filter. Three settings are
compared: default (ef_search=40), larger ef_search=200, and iterative scan with ef_search=100.

Vectors go in a scratch table (`dedup_check_<model>`) that is dropped at the end unless --keep.
Connects with DATABASE_URL from the environment/.env; the value is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv

from triage.dedup import evaluate as ev
from triage.dedup.pairs import build_queries, split_queries

VALIDATION_START = pd.Timestamp("2024-01-01", tz="UTC")
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
OUT = Path("data/interim/dedup")
K = 50
SETTINGS = {
    "default (ef_search=40)": ["SET hnsw.ef_search = 40", "SET hnsw.iterative_scan = off"],
    "ef_search=200": ["SET hnsw.ef_search = 200", "SET hnsw.iterative_scan = off"],
    "iterative scan (ef_search=100)": [
        "SET hnsw.ef_search = 100",
        "SET hnsw.iterative_scan = relaxed_order",
        "SET hnsw.max_scan_tuples = 100000",
    ],
}


def load_vectors(conn: psycopg.Connection, table: str, vec: np.ndarray) -> None:
    dim = vec.shape[1]
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(f"DROP TABLE IF EXISTS {table}")
        cur.execute(f"CREATE TABLE {table} (row_id int PRIMARY KEY, emb vector({dim}))")
        with cur.copy(f"COPY {table} (row_id, emb) FROM STDIN") as cp:
            for i, v in enumerate(vec):
                cp.write_row((i, "[" + ",".join(f"{x:.6f}" for x in v) + "]"))
        t0 = time.time()
        cur.execute(
            f"CREATE INDEX ON {table} USING hnsw (emb vector_cosine_ops) "
            "WITH (m = 16, ef_construction = 64)"
        )
        print(f"hnsw index built in {time.time() - t0:.0f}s", flush=True)
    conn.commit()


def exact_top(vec: np.ndarray, q_rows: np.ndarray) -> list[np.ndarray]:
    """Exact top-K row ids among rows strictly before each query row (dot product, vectors unit)."""
    out = []
    for p in q_rows:
        s = vec[:p] @ vec[p]
        k = min(K, p)
        top = np.argpartition(-s, k - 1)[:k]
        out.append(top[np.argsort(-s[top], kind="stable")])
    return out


def rank_in(lists: list[np.ndarray], relevant: list[np.ndarray]) -> np.ndarray:
    """Position (1-based) of the best relevant row in a top-K list; K+1 when absent."""
    ranks = np.full(len(lists), K + 1, dtype=np.int64)
    for i, (lst, rel) in enumerate(zip(lists, relevant, strict=True)):
        hit = np.flatnonzero(np.isin(lst, rel))
        if len(hit):
            ranks[i] = hit[0] + 1
    return ranks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    load_dotenv()

    issues = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at"]
    )
    issues["created_at"] = pd.to_datetime(issues["created_at"], utc=True)
    issues = issues.sort_values(["created_at", "issue_number"], ignore_index=True)
    row_of = {int(n): i for i, n in enumerate(issues["issue_number"])}
    created = dict(zip(issues["issue_number"], issues["created_at"], strict=True))
    queries = build_queries(pd.read_parquet(OUT / "pairs.parquet"), created)
    test = split_queries(queries, VALIDATION_START, TEST_START)["test"]
    q_rows = np.array([row_of[int(n)] for n in queries.number[test]])
    rel = [np.array([row_of[int(x)] for x in queries.relevant[i]]) for i in test]
    weeks = pd.to_datetime(pd.Series(queries.created[test])).dt.strftime("%G-W%V").to_numpy()

    z = np.load(OUT / f"emb_{a.model}.npz")
    vec = z["vectors"].astype(np.float32)
    if not re.fullmatch(r"[a-z0-9-]+", a.model):
        raise SystemExit("model name must be lowercase letters, digits and dashes")
    table = f"dedup_check_{a.model.replace('-', '_')}"  # internal name, validated above
    exact = exact_top(vec, q_rows)
    exact_ranks = rank_in(exact, rel)
    report = {"exact": ev.evaluate(exact_ranks, weeks, 1000, 42)}
    print("exact  ", {k: round(v[0], 3) for k, v in report["exact"].items()})

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        load_vectors(conn, table, vec)
        # sanity: Postgres without the index agrees with numpy on the first 20 queries
        with conn.cursor() as cur:
            cur.execute("SET enable_indexscan = off")
            same = 0
            for j in range(20):
                p = int(q_rows[j])
                v = "[" + ",".join(f"{x:.6f}" for x in vec[p]) + "]"
                cur.execute(
                    f"SELECT row_id FROM {table} WHERE row_id < %s ORDER BY emb <=> %s::vector "  # noqa: S608
                    "LIMIT 10",
                    (p, v),
                )
                same += int({r[0] for r in cur.fetchall()} == set(exact[j][:10].tolist()))
            cur.execute("RESET enable_indexscan")
        print(f"sequential scan in Postgres equals numpy top-10 for {same}/20 queries", flush=True)

        for name, sets in SETTINGS.items():
            lists, lat = [], []
            with conn.cursor() as cur:
                for s in sets:
                    cur.execute(s)
                for p in q_rows:
                    v = "[" + ",".join(f"{x:.6f}" for x in vec[int(p)]) + "]"
                    t0 = time.perf_counter()
                    cur.execute(
                        f"SELECT row_id FROM {table} WHERE row_id < %s "  # noqa: S608
                        f"ORDER BY emb <=> %s::vector LIMIT {K}",
                        (int(p), v),
                    )
                    got = np.array([r[0] for r in cur.fetchall()], dtype=np.int64)
                    lat.append((time.perf_counter() - t0) * 1000)
                    lists.append(got)
            ranks = rank_in(lists, rel)
            overlap10 = float(
                np.mean(
                    [
                        len(set(g[:10]) & set(e[:10])) / max(1, len(e[:10]))
                        for g, e in zip(lists, exact, strict=True)
                    ]
                )
            )
            returned = float(np.mean([len(g) for g in lists]))
            m = ev.evaluate(ranks, weeks, 1000, 42)
            d = ev.paired_difference(ranks, exact_ranks, weeks, 1000, 42)
            report[name] = {
                "metrics": m,
                "minus_exact": d,
                "top10_overlap_with_exact": overlap10,
                "mean_rows_returned": returned,
                "latency_ms_p50": float(np.percentile(lat, 50)),
                "latency_ms_p95": float(np.percentile(lat, 95)),
            }
            print(
                f"{name:34s} overlap@10 {overlap10:.3f} | rows {returned:.1f}/{K} | "
                f"recall@10 {m['recall@10'][0]:.3f} (exact {report['exact']['recall@10'][0]:.3f}) | "
                f"mrr {m['mrr'][0]:.3f} | p50 {np.percentile(lat, 50):.1f} ms "
                f"p95 {np.percentile(lat, 95):.1f} ms",
                flush=True,
            )
        if not a.keep:
            with conn.cursor() as cur:
                cur.execute(f"DROP TABLE {table}")
            conn.commit()
    (OUT / f"ann_{a.model}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
