"""Phase 4.4a: build the real-issue question set (design: decisions.md, "Phase 4.4a").

Usage: python scripts/phase4/make_questions_issues.py

Reads data/processed/issues.parquet, data/raw/comments.parquet and data/interim/rag/corpus.jsonl.
Keeps closed-as-completed issues where a maintainer (MEMBER, OWNER, COLLABORATOR; comment not
hidden) linked a docs page that exists in the corpus (exact path, or a UNIQUE file name when the
docs were reorganised), drops issues whose own text links the docs, scrubs the text, and splits by
creation time (55% earliest = dev, rest = heldout). Writes data/interim/rag/questions_issues.jsonl
(private, gitignored). No retrieval is run here.
"""

from __future__ import annotations

import collections
import json
import os
import re
from pathlib import Path

import pandas as pd

from triage.threads.scrub import scrub

RAG = Path("data/interim/rag")
LINK = re.compile(r"docs\.godotengine\.org/en/[\w.]+/([\w/\-]+)\.html")
MAINTAINER = ["MEMBER", "OWNER", "COLLABORATOR"]
BODY_CHARS = 2000
DEV_SHARE = 0.55


def main() -> None:
    issues = pd.read_parquet("data/processed/issues.parquet").set_index("issue_number")
    comments = pd.read_parquet("data/raw/comments.parquet")
    corpus = [json.loads(x) for x in (RAG / "corpus.jsonl").read_text("utf-8").splitlines()]
    paths = {c["path"] for c in corpus}
    by_name: dict[str, set[str]] = collections.defaultdict(set)
    for p in paths:
        by_name[os.path.basename(p)].add(p)

    closed = issues[
        (issues.outcome_state == "CLOSED") & (issues.outcome_state_reason == "COMPLETED")
    ]
    m = comments[
        comments.author_association.isin(MAINTAINER)
        & ~comments.is_minimized
        & comments.issue_number.isin(closed.index)
        & comments.body.str.contains("docs.godotengine.org", na=False)
    ]
    pages: dict[int, set[str]] = collections.defaultdict(set)
    exact = unique_name = 0
    for number, body in zip(m.issue_number, m.body, strict=True):
        for link in set(LINK.findall(body)):
            rst = link + ".rst"
            if rst in paths:
                pages[number].add(rst)
                exact += 1
            elif len(by_name[os.path.basename(rst)]) == 1:
                pages[number].update(by_name[os.path.basename(rst)])
                unique_name += 1
    print(
        f"issues with a resolvable maintainer docs link: {len(pages)} "
        f"(exact {exact}, unique file name {unique_name})"
    )

    rows = []
    self_link = 0
    for number, pg in pages.items():
        row = issues.loc[number]
        text = f"{row.title}\n\n{(row.body or '')[:BODY_CHARS]}"
        if "docs.godotengine.org" in text:
            self_link += 1
            continue
        rows.append(
            {
                "issue_number": int(number),
                "created_at": row.created_at.isoformat(),
                "question": scrub(text.strip(), {}),
                "pages": sorted(pg),
            }
        )
    rows.sort(key=lambda r: r["created_at"])
    cut = round(len(rows) * DEV_SHARE)
    for i, r in enumerate(rows):
        r["split"] = "dev" if i < cut else "heldout"
    print(f"dropped (issue text itself links the docs): {self_link}")
    print(f"questions: {len(rows)}  dev {cut}  heldout {len(rows) - cut}")
    print(
        f"cut date: dev up to {rows[cut - 1]['created_at'][:10]}, "
        f"heldout from {rows[cut]['created_at'][:10]}"
    )
    print(f"questions with more than one expected page: {sum(len(r['pages']) > 1 for r in rows)}")
    out = RAG / "questions_issues.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    import hashlib

    print("md5", hashlib.md5(out.read_bytes()).hexdigest())  # noqa: S324


if __name__ == "__main__":
    main()
