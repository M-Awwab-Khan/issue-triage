"""Phase 0: sanity checks on the cleaned layer (aggregates only).

1. Replay check: labels reconstructed from the timeline at +infinity vs the issue's current labels.
2. Per-year coverage of the cleaned targets, loaded through the validating loader.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from triage.data.clean import labels_at, stream_nodes
from triage.data.mapping import load_mapping
from triage.data.schemas import load_processed

load_dotenv()
m = load_mapping()
target = set(m.types) | set(m.flags) | set(m.areas)
far = datetime(9999, 1, 1, tzinfo=UTC)
n = exact = 0
miss = {"in_replay_not_current": 0, "in_current_not_replay": 0}
with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    for node in stream_nodes(conn, m.repo):
        n += 1
        replay, _ = labels_at(node["timelineItems"]["nodes"], far, m)
        current = {x["name"] for x in node["labels"]["nodes"]} & target
        replay &= target
        exact += replay == current
        miss["in_replay_not_current"] += bool(replay - current)
        miss["in_current_not_replay"] += bool(current - replay)
print(f"replay vs current labels (type/flag/area only): exact {exact}/{n} = {exact / n:.2%}", miss)

df = load_processed(Path("data/processed/issues.parquet"), m)
df["year"] = df["created_at"].dt.year
g = df.groupby("year")
out = g.agg(
    n=("issue_number", "size"),
    single_type=("type", lambda s: s.notna().mean()),
    conflict=("type_conflict", "mean"),
    any_area=("areas", lambda s: (s.map(len) > 0).mean()),
    bug=("type", lambda s: (s == "bug").mean()),
)
print(out.round(3).to_string())
