"""Phase 0: count duplicate pairs from both sides of GitHub's duplicate marking (aggregates only)."""

from collections import Counter
from datetime import datetime
from pathlib import Path

from triage.data.clean import stream_raw_parquet

closed_side: set[tuple[int, int]] = set()  # (duplicate, original) from ClosedEvent.duplicateOf
marked_side: set[tuple[int, int]] = set()  # (duplicate, canonical) from MarkedAsDuplicateEvent
created: dict[int, datetime] = {}
no_dup_field = 0
for n in stream_raw_parquet(Path("data/raw/issues.parquet")):
    num = n["number"]
    created[num] = datetime.fromisoformat(n["createdAt"])
    for e in n["timelineItems"]["nodes"]:
        if e["__typename"] == "ClosedEvent" and e.get("duplicateOf"):
            closed_side.add((num, e["duplicateOf"]["number"]))
        if e["__typename"] == "MarkedAsDuplicateEvent":
            d = (e.get("duplicate") or {}).get("number")
            c = (e.get("canonical") or {}).get("number")
            if d and c:
                marked_side.add((d, c))
            else:
                no_dup_field += 1
union = closed_side | marked_side
print(
    "closed-side pairs",
    len(closed_side),
    "| marked-side pairs",
    len(marked_side),
    "| marked events missing a number",
    no_dup_field,
)
print("overlap", len(closed_side & marked_side), "| union", len(union))
in_ds = [(d, c) for d, c in union if d in created and c in created]
older = [(d, c) for d, c in in_ds if created[c] < created[d]]
print(
    "union with both issues in dataset",
    len(in_ds),
    "| original older",
    len(older),
    "| distinct originals",
    len({c for _, c in in_ds}),
)
print(
    "by duplicate's creation year:",
    dict(sorted(Counter(created[d].year for d, _ in in_ds).items())),
)
