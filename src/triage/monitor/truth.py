"""Phase 8.2: the ground truth of a live issue, defined exactly as the offline data defines it.

Offline (`triage.data.clean`), the target of an issue is the set of labels that a HUMAN had applied
by `created_at + ground_truth_days` (3 days), replayed from the issue's label events; labels
added by bots are ignored, labels from a deleted account are kept. Using anything else live (for
example "the labels now") would make a live score and an offline score two different measurements,
so this module feeds GitHub's REST events into the very same `labels_at` function.

An issue with no mapped area label has no area truth (it is NOT a negative for every area), and an
issue with zero or several type labels has no type truth; both are left out of that score.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from triage.data.clean import labels_at
from triage.data.mapping import LabelMapping

_KINDS = {"labeled": "LabeledEvent", "unlabeled": "UnlabeledEvent"}


@dataclass(frozen=True)
class Truth:
    type: str | None
    areas: tuple[str, ...]
    n_deleted_actor: int


def to_nodes(rest_events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """GitHub REST issue events -> the GraphQL-shaped label events `labels_at` reads."""
    out: list[dict[str, Any]] = []
    for e in rest_events:
        kind = _KINDS.get(str(e.get("event")))
        if kind is None or not e.get("label"):
            continue
        actor = e.get("actor")
        out.append(
            {
                "__typename": kind,
                "createdAt": e["created_at"],
                "label": {"name": e["label"]["name"]},
                "actor": (
                    None
                    if not actor
                    else {
                        "login": actor.get("login") or "",
                        "__typename": actor.get("type") or "User",
                    }
                ),
            }
        )
    return out


def maturity_days(mapping: LabelMapping, slack_days: int = 1) -> int:
    """An issue is scored this many days after creation: the label cutoff plus a day of slack for
    polling delay and API lag (decisions.md, Phase 8 design, amendment 8.2)."""
    return mapping.ground_truth_days + slack_days


def truth_for(
    created_at: str, rest_events: Iterable[dict[str, Any]], mapping: LabelMapping
) -> Truth:
    cutoff = datetime.fromisoformat(created_at) + timedelta(days=mapping.ground_truth_days)
    labels, n_deleted = labels_at(to_nodes(rest_events), cutoff, mapping)
    types = [t for t in mapping.types if t in labels]
    return Truth(
        type=types[0] if len(types) == 1 else None,
        areas=tuple(a for a in mapping.areas if a in labels),
        n_deleted_actor=n_deleted,
    )
