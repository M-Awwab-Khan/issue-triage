"""Phase 4.4b: build the closed-issue documents and embed them locally (bge-base).

Usage: python scripts/phase4/build_issue_index.py

Writes data/interim/rag/issue_docs.jsonl (private: scrubbed issue text, times, linked pages) and
issue_emb_bge-base.npz. Nothing leaves the machine. Design: decisions.md, "Phase 4.4b".
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from triage.dedup.embed import MODELS, embed
from triage.rag import issue_source as src
from triage.threads.scrub import pseudonyms, scrub

RAG = Path("data/interim/rag")
MAINTAINER = ["MEMBER", "OWNER", "COLLABORATOR"]
MIN_REPLY = 100


def main() -> None:
    issues = pd.read_parquet("data/processed/issues.parquet").set_index("issue_number")
    comments = pd.read_parquet("data/raw/comments.parquet")
    comments["created_at"] = pd.to_datetime(comments.created_at, utc=True)
    corpus = [json.loads(x) for x in (RAG / "corpus.jsonl").read_text("utf-8").splitlines()]
    paths = {c["path"] for c in corpus}
    by_name: dict[str, set[str]] = collections.defaultdict(set)
    for p in paths:
        by_name[os.path.basename(p)].add(p)

    closed = issues[
        (issues.outcome_state == "CLOSED") & (issues.outcome_state_reason == "COMPLETED")
    ]
    maint = comments[
        comments.author_association.isin(MAINTAINER)
        & ~comments.is_minimized
        & comments.issue_number.isin(closed.index)
    ].sort_values(["issue_number", "position"])
    rows = []
    for number, g in maint.groupby("issue_number"):
        if not (g.body.str.len() >= MIN_REPLY).any():
            continue
        row = issues.loc[number]
        thread = comments[comments.issue_number == number]
        names = pseudonyms(thread.author_login.tolist())
        replies = [scrub(b, names) for b in g.body]
        text = scrub(src.build_text(row.title, row.body or "", replies), names)
        linked = src.resolve_links("\n".join(g.body), paths, by_name)
        rows.append(
            {
                "issue_number": int(number),
                "created_at": row.created_at.isoformat(),
                "last_reply_at": g.created_at.max().isoformat(),
                "text": text,
                "pages": sorted(linked),
            }
        )
    out = RAG / "issue_docs.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"{len(rows)} issue documents; {sum(bool(r['pages']) for r in rows)} link a corpus page")
    print("md5", hashlib.md5(out.read_bytes()).hexdigest())  # noqa: S324
    vecs = embed([r["text"] for r in rows], MODELS["bge-base"], max_len=512)
    np.savez(RAG / "issue_emb_bge-base.npz", vectors=vecs)
    print("embedded", vecs.shape)


if __name__ == "__main__":
    main()
