"""Rule S3 (decisions.md, 2026-12-24): time the similar-issue search on the server.

Reads 100 seeded Godot issues (created 2026-10-01 to 2026-12-13) from GitHub into memory (read-only,
the issue text is never stored or printed), then times embedding plus search for the new path
(`SimilarIssues`) and for the old one (`Real.duplicates`: bge-base over the 4.4b index) on the same
issues. The first call of each path loads its model and is reported apart. Prints milliseconds only.

On the server, from ~/triage/deploy (the monitor service has the token, the files and the cache):

    docker compose --env-file .env run --rm --no-deps -T monitor python - < scripts/phase6/similar_latency.py
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np

from triage.dedup.serve import SimilarIssues
from triage.mcp_server.backends import Real
from triage.service.github_read import GitHubReader

N, SEED = 100, 42


def stats(ms: list[float]) -> dict[str, float]:
    a = np.array(ms)
    return {
        "p50": round(float(np.percentile(a, 50)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "max": round(float(a.max()), 1),
    }


def main() -> None:
    reader = GitHubReader(os.environ.get("GITHUB_TOKEN") or None)
    issues = reader.issues_created_between(
        "godotengine/godot", "2026-10-01T00:00:00Z", "2026-12-14T00:00:00Z"
    )
    picked = random.Random(SEED).sample(issues, N)  # noqa: S311 (a seeded sample, not security)
    new = SimilarIssues(Path("data/interim/dedup"))
    old = Real()

    def run(fn, args):  # type: ignore[no-untyped-def]
        t = time.perf_counter()
        fn(*args)
        return (time.perf_counter() - t) * 1000

    out: dict[str, object] = {"issues_available": len(issues), "n": N}
    for name, fn, mk in (
        ("new_minilm_ft", new, lambda i: (i.title, i.body[:6000], i.number)),
        ("old_bge_base", old.duplicates, lambda i: (f"{i.title}\n{i.body}"[:2000],)),
    ):
        first = run(fn, mk(picked[0]))
        rest = [run(fn, mk(i)) for i in picked[1:]]
        out[name] = {"first_call_ms": round(first, 1), **stats(rest)}
    print(json.dumps(out, indent=2))


main()
