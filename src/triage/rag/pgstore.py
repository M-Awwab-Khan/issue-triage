"""Phase 4.3b: the docs chunks in Postgres (full-text search + pgvector), in schema `rag`.

Full-text search uses a stored `tsvector` (English stemming) with a GIN index; vector search uses a
`vector(384)` column with an HNSW cosine index. Both return ranked chunk ids, so they can be scored
and fused exactly like the offline methods in `retrieve.py`.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import psycopg


def schema_sql(dim: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS rag;
DROP TABLE IF EXISTS rag.chunks;
CREATE TABLE rag.chunks (
    id         serial PRIMARY KEY,
    chunk_id   text UNIQUE NOT NULL,
    path       text NOT NULL,
    kind       text NOT NULL,
    url        text NOT NULL,
    body       text NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED,
    embedding  vector({dim})
);
"""


INDEXES = """
CREATE INDEX chunks_tsv_gin ON rag.chunks USING gin (tsv);
CREATE INDEX chunks_emb_hnsw ON rag.chunks USING hnsw (embedding vector_cosine_ops);
"""
WORD = re.compile(r"[A-Za-z0-9_]{3,}")


def or_query(question: str) -> str:
    """A `websearch_to_tsquery` string that matches ANY question word: 'a or b or c'.

    Only letters, digits and underscores survive, so a question cannot inject query operators."""
    words = list(dict.fromkeys(w.lower() for w in WORD.findall(question)))
    return " or ".join(words)


def load(conn: psycopg.Connection[Any], chunks: list[dict[str, Any]], vecs: np.ndarray) -> None:
    """(Re)create rag.chunks and fill it; indexes are built after the load (much faster)."""
    conn.execute(schema_sql(int(vecs.shape[1])))
    with (
        conn.cursor() as cur,
        cur.copy("COPY rag.chunks (chunk_id, path, kind, url, body, embedding) FROM STDIN") as cp,
    ):
        for c, v in zip(chunks, vecs, strict=True):
            vec = "[" + ",".join(f"{x:.6f}" for x in v) + "]"
            cp.write_row((c["chunk_id"], c["path"], c["kind"], c["url"], c["text"], vec))
    conn.execute(INDEXES)
    conn.execute("ANALYZE rag.chunks")
    conn.commit()


def fts_search(
    conn: psycopg.Connection[Any], question: str, n: int = 100, rank: str = "ts_rank_cd"
) -> list[str]:
    if rank not in ("ts_rank", "ts_rank_cd"):  # a fixed allowlist: the name goes into the SQL
        raise ValueError(rank)
    q = or_query(question)
    if not q:
        return []
    rows = conn.execute(
        f"""SELECT chunk_id FROM rag.chunks, websearch_to_tsquery('english', %s) AS q
            WHERE tsv @@ q ORDER BY {rank}(tsv, q) DESC, id LIMIT %s""",  # noqa: S608 (rank is allowlisted)
        (q, n),
    ).fetchall()
    return [r[0] for r in rows]


def vec_search(
    conn: psycopg.Connection[Any], vec: np.ndarray, n: int = 100, exact: bool = False
) -> list[str]:
    """Nearest chunks by cosine distance. `exact` turns the HNSW index off (a full scan)."""
    literal = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
    with conn.transaction():
        if exact:
            conn.execute("SET LOCAL enable_indexscan = off")
            conn.execute("SET LOCAL enable_bitmapscan = off")
        else:  # an HNSW scan returns at most ef_search rows (default 40), whatever the LIMIT
            conn.execute(f"SET LOCAL hnsw.ef_search = {max(40, 2 * int(n))}")
        rows = conn.execute(
            "SELECT chunk_id FROM rag.chunks ORDER BY embedding <=> %s::vector, id LIMIT %s",
            (literal, n),
        ).fetchall()
    return [r[0] for r in rows]


def ranks_from_lists(lists: list[list[str]], sources: list[str], miss: int = 10**6) -> np.ndarray:
    """Per question: 1-based position of the source chunk in its ranked list, or `miss`."""
    out = []
    for ids, src in zip(lists, sources, strict=True):
        out.append(ids.index(src) + 1 if src in ids else miss)
    return np.array(out, dtype=np.int64)


def page_ranks_from_lists(
    lists: list[list[str]], sources: list[str], miss: int = 10**6
) -> np.ndarray:
    """Like `ranks_from_lists` but any chunk of the source page counts (chunk ids start with the
    page path)."""
    out = []
    for ids, src in zip(lists, sources, strict=True):
        page = src.split("::")[0]
        pos = next((i + 1 for i, c in enumerate(ids) if c.split("::")[0] == page), miss)
        out.append(pos)
    return np.array(out, dtype=np.int64)


def rrf_lists(lists: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion of ranked id lists (an id missing from a list adds nothing)."""
    score: dict[str, float] = {}
    for ids in lists:
        for r, cid in enumerate(ids, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + r)
    return sorted(score, key=lambda c: (-score[c], c))
