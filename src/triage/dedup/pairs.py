"""Duplicate pairs and queries for the duplicate-detection task (Phase 3).

Where the pairs come from. GitHub records a duplicate on both issues, differently: the duplicate
carries `ClosedEvent.duplicateOf` (only when it was closed with reason "duplicate"), and the
original carries `MarkedAsDuplicateEvent` (`duplicate` is the duplicate, `canonical` the
original). The union of both sides is used (decisions.md, 2026-12-13). The label does not say
which issue is newer, so each pair is ordered by creation time: the later issue is the QUERY and
the earlier one the TARGET.

What counts as a hit. Duplicates are transitive: if B is a duplicate of A and C a duplicate of A,
then C and B describe the same problem. The primary definition therefore gives a query every
EARLIER member of its connected component as a relevant target (`relevance="component"`).
`relevance="direct"` keeps only the pairs that were recorded, as a sensitivity check.

As-of rules (no leakage). A query may only be matched against issues created strictly before it,
in (created_at, number) order; the issue itself is never a candidate. The pair label is an outcome
of the issue, never an input.

Caveat that no code can remove: only duplicates a maintainer marked are known. A retrieved issue
that is a real but unmarked duplicate counts as a miss, so recall is a lower bound.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def extract_links(number: int, payload: dict[str, Any]) -> list[tuple[int, int, str]]:
    """(duplicate, original, source) triples found on one issue's timeline.

    `source` is "closed" (this issue was closed as a duplicate of another) or "marked" (another
    issue was marked as a duplicate of this one, or of a third issue, as the event records it).
    """
    t = payload.get("timelineItems")
    nodes = t["nodes"] if isinstance(t, dict) else (t or [])
    out: list[tuple[int, int, str]] = []
    for n in nodes:
        kind = n.get("__typename")
        if kind == "ClosedEvent" and n.get("duplicateOf"):
            other = n["duplicateOf"].get("number")
            if other is not None:
                out.append((number, int(other), "closed"))
        elif kind == "MarkedAsDuplicateEvent":
            dup = (n.get("duplicate") or {}).get("number")
            canon = (n.get("canonical") or {}).get("number")
            if dup is not None and canon is not None:
                out.append((int(dup), int(canon), "marked"))
    return out


def build_pairs(rows: Iterable[tuple[int, str]], created: dict[int, pd.Timestamp]) -> pd.DataFrame:
    """One row per unordered pair of issues that are both in the dataset.

    `rows` is (issue number, raw payload JSON). Columns: query, target (the later and the earlier
    issue), query_created, target_created, source ("closed", "marked" or "both").
    """
    seen: dict[frozenset[int], set[str]] = {}
    for number, payload in rows:
        for dup, orig, source in extract_links(number, json.loads(payload)):
            if dup == orig or dup not in created or orig not in created:
                continue
            seen.setdefault(frozenset((dup, orig)), set()).add(source)
    records = []
    for pair, sources in seen.items():
        a, b = sorted(pair, key=lambda n: (created[n], n))
        records.append(
            {
                "query": b,
                "target": a,
                "query_created": created[b],
                "target_created": created[a],
                "source": "both" if len(sources) == 2 else next(iter(sources)),
            }
        )
    cols = ["query", "target", "query_created", "target_created", "source"]
    return pd.DataFrame(records, columns=cols).sort_values(
        ["query_created", "query"], ignore_index=True
    )


def components(pairs: pd.DataFrame) -> dict[int, int]:
    """Issue number -> component id (union-find over the pairs)."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for q, t in zip(pairs["query"], pairs["target"], strict=True):
        parent[find(int(q))] = find(int(t))
    return {n: find(n) for n in list(parent)}


@dataclass(frozen=True)
class Queries:
    """Issues to search for, each with the set of earlier issues that count as a hit."""

    number: np.ndarray  # issue numbers of the queries
    created: np.ndarray  # creation time of each query
    relevant: list[np.ndarray]  # for each query, issue numbers that are relevant

    def __len__(self) -> int:
        return len(self.number)


def build_queries(
    pairs: pd.DataFrame, created: dict[int, pd.Timestamp], relevance: str = "component"
) -> Queries:
    """One query per issue that is the later member of at least one pair."""
    if relevance not in ("component", "direct"):
        raise ValueError("relevance must be 'component' or 'direct'")
    order = {n: (c, n) for n, c in created.items()}
    comp = components(pairs)
    members: dict[int, list[int]] = {}
    for n, c in comp.items():
        members.setdefault(c, []).append(n)
    direct: dict[int, set[int]] = {}
    for q, t in zip(pairs["query"], pairs["target"], strict=True):
        direct.setdefault(int(q), set()).add(int(t))
    nums, times, rels = [], [], []
    for q in sorted(direct, key=lambda n: order[n]):
        if relevance == "direct":
            rel = direct[q]
        else:
            rel = {m for m in members[comp[q]] if m != q and order[m] < order[q]}
        if rel:
            nums.append(q)
            times.append(created[q])
            rels.append(np.array(sorted(rel), dtype=np.int64))
    return Queries(np.array(nums, dtype=np.int64), np.array(times), rels)


def split_queries(
    q: Queries, validation_start: pd.Timestamp, test_start: pd.Timestamp
) -> dict[str, np.ndarray]:
    """Row indices of the queries in each period (by the query's creation time)."""
    t = pd.to_datetime(pd.Series(q.created))
    return {
        "train": np.flatnonzero((t < validation_start).to_numpy()),
        "validation": np.flatnonzero(((t >= validation_start) & (t < test_start)).to_numpy()),
        "test": np.flatnonzero((t >= test_start).to_numpy()),
    }
