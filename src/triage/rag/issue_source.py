"""Closed issues as a second retrieval source (Phase 4.4b; design in decisions.md).

Pure functions, no I/O:
  - `build_text`: one document per resolved issue (title, body, maintainer replies), length-capped;
  - `resolve_links`: docs pages linked in a text, mapped to corpus pages;
  - `eligible`: which issues a question may use (time rule: no leakage from the future);
  - `page_scores`: chunk scores -> page scores (best chunk of the page);
  - `issue_votes` and `fuse_pages`: top issues vote for the docs pages their replies link, and the
    two page rankings are fused with reciprocal rank fusion.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence

import numpy as np

from triage.rag import retrieve as rt

BODY_CHARS = 1000
COMMENT_CHARS = 600
TOTAL_COMMENT_CHARS = 1500
LINK = re.compile(r"docs\.godotengine\.org/en/[\w.]+/([\w/\-]+)\.html")


def build_text(title: str, body: str, replies: Sequence[str]) -> str:
    """Title, the start of the body, then the replies in the order given, each cut, all capped."""
    parts: list[str] = []
    used = 0
    for r in replies:
        r = r.strip()[:COMMENT_CHARS]
        if not r or used >= TOTAL_COMMENT_CHARS:
            continue
        r = r[: TOTAL_COMMENT_CHARS - used]
        parts.append(r)
        used += len(r)
    reply_text = "\n\n".join(f"Maintainer reply: {p}" for p in parts)
    return f"{title}\n\n{(body or '')[:BODY_CHARS]}\n\n{reply_text}".strip()


def resolve_links(text: str, paths: set[str], by_name: dict[str, set[str]]) -> set[str]:
    """Corpus pages linked in `text`: exact path, else a file name that is unique in the corpus."""
    out: set[str] = set()
    for link in set(LINK.findall(text)):
        rst = link + ".rst"
        if rst in paths:
            out.add(rst)
        elif len(by_name.get(os.path.basename(rst), ())) == 1:
            out |= by_name[os.path.basename(rst)]
    return out


def eligible(
    q_time: np.ndarray,
    q_number: np.ndarray,
    created: np.ndarray,
    last_reply: np.ndarray,
    number: np.ndarray,
) -> np.ndarray:
    """Boolean (questions, issues): a different issue, created and last answered before the
    question was created. Times are comparable numpy datetime64 or numbers."""
    before = (created[None, :] < q_time[:, None]) & (last_reply[None, :] < q_time[:, None])
    ok: np.ndarray = before & (number[None, :] != q_number[:, None])
    return ok


def page_scores(chunk_scores: np.ndarray, chunk_page: np.ndarray, n_pages: int) -> np.ndarray:
    """(questions, chunks) -> (questions, pages): each page scores as its best chunk."""
    out = np.full((chunk_scores.shape[0], n_pages), -np.inf, dtype=np.float64)
    for p in range(n_pages):
        cols = np.flatnonzero(chunk_page == p)
        if cols.size:
            out[:, p] = chunk_scores[:, cols].max(axis=1)
    return out


def issue_votes(
    issue_scores: np.ndarray,
    issue_pages: Sequence[Sequence[int]],
    n_pages: int,
    top: int = 10,
    k: int = 60,
    min_score: float = -np.inf,
) -> np.ndarray:
    """(questions, pages): for the `top` best issues of each question (ineligible issues must
    already be -inf; scores must exceed `min_score`), every linked page receives 1/(k + rank of
    its best issue). Pages no top issue links get 0."""
    votes = np.zeros((issue_scores.shape[0], n_pages))
    order = np.argsort(-issue_scores, axis=1, kind="stable")[:, :top]
    for q in range(issue_scores.shape[0]):
        for rank, i in enumerate(order[q], start=1):
            s = issue_scores[q, i]
            if not np.isfinite(s) or s <= min_score:
                continue
            for p in issue_pages[i]:
                votes[q, p] = max(votes[q, p], 1.0 / (k + rank))
    return votes


def fuse_pages(docs_page_scores: np.ndarray, votes: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion of the docs page ranking with the issue votes."""
    fused: np.ndarray = 1.0 / (k + rt.rank_positions(docs_page_scores)) + votes
    return fused
