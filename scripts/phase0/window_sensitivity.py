"""Phase 0: how does type/area coverage depend on the ground-truth window N? (aggregates only)

For issues created 2024-01-01 or later, share with exactly one type label / any area label when
labels are read N days after creation, for several N.
"""

import os
from datetime import UTC, datetime, timedelta

import psycopg
from dotenv import load_dotenv

from triage.data.clean import labels_at, stream_nodes
from triage.data.mapping import load_mapping

load_dotenv()
m = load_mapping()
windows = [0.25, 1, 2, 3, 7, 14, 30, 100000]
now = datetime.now(UTC)
stats = {w: [0, 0, 0, 0] for w in windows}  # eligible, single type, conflict, any area
with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    for node in stream_nodes(conn, m.repo):
        created = datetime.fromisoformat(node["createdAt"])
        if created < datetime(2024, 1, 1, tzinfo=UTC) or created > now - timedelta(days=45):
            continue  # only issues old enough that even N=30 is settled
        for w in windows:
            labels, _ = labels_at(node["timelineItems"]["nodes"], created + timedelta(days=w), m)
            types = [t for t in m.types if t in labels]
            s = stats[w]
            s[0] += 1
            s[1] += len(types) == 1
            s[2] += len(types) > 1
            s[3] += any(a in labels for a in m.areas)
print("N(days)  eligible  single_type  conflict  any_area")
for w, (n, st, c, a) in stats.items():
    print(f"{w:>7}  {n:8d}  {st / n:10.1%}  {c / n:8.1%}  {a / n:8.1%}")
