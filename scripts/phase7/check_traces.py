"""Phase 7.3 / rules O1 and O2: read traces back from Tempo and check them.

Standard library only, so it runs on the server (`python3 check_traces.py ...`) against Tempo's
query port on 127.0.0.1:3200. For each trace that contains a `worker.job` span in the last
--since seconds it reports which required spans are present, the services that took part, and
whether the canary string (if given) appears anywhere in the trace. It prints numbers and span
names only, never attribute values other than the issue number.

    python3 check_traces.py --since 900 --canary CANARY-xyz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from typing import Any

# one of the two entry spans, plus all of these (rule O1)
ENTRY = ("webhook.receive", "poller.enqueue")
REQUIRED = (
    "queue.wait",
    "worker.job",
    "ingest.fetch",
    "triage.classify",
    "triage.extract",
    "dup.search",
    "github.write",
)


def get(base: str, path: str) -> Any:
    with urllib.request.urlopen(base + path, timeout=20) as r:  # noqa: S310 (fixed local URL)
        return json.loads(r.read())


def attr(span: dict[str, Any], key: str) -> Any:
    for a in span.get("attributes", []):
        if a["key"] == key:
            v = a["value"]
            return next(iter(v.values()))
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tempo", default="http://127.0.0.1:3200")
    ap.add_argument("--since", type=int, default=900, help="look back this many seconds")
    ap.add_argument("--canary", default="")
    ap.add_argument("--repo", default="", help="only traces whose worker.job has this issue.repo")
    args = ap.parse_args()

    now = int(time.time())
    q = urllib.parse.quote('{ name = "worker.job" }')
    found = get(args.tempo, f"/api/search?q={q}&start={now - args.since}&end={now + 60}&limit=200")
    rows: list[dict[str, Any]] = []
    for t in found.get("traces", []):
        tid = t["traceID"]
        raw = get(args.tempo, f"/api/traces/{tid}")
        text = json.dumps(raw)
        spans: list[dict[str, Any]] = []
        services: set[str] = set()
        for b in raw.get("batches", []):
            svc = next(
                (
                    a["value"].get("stringValue")
                    for a in b.get("resource", {}).get("attributes", [])
                    if a["key"] == "service.name"
                ),
                "?",
            )
            services.add(str(svc))
            for ss in b.get("scopeSpans", []):
                spans += ss.get("spans", [])
        names = {s["name"] for s in spans}
        job = next((s for s in spans if s["name"] == "worker.job"), None)
        repo = attr(job, "issue.repo") if job else None
        if args.repo and repo != args.repo:
            continue
        missing = [n for n in REQUIRED if n not in names]
        if not any(e in names for e in ENTRY):
            missing.append("webhook.receive|poller.enqueue")
        rows.append(
            {
                "trace": tid[:8],
                "issue": attr(job, "issue.number") if job else None,
                "entry": next((e for e in ENTRY if e in names), None),
                "spans": len(spans),
                "services": sorted(services),
                "missing": missing,
                "canary_found": bool(args.canary) and args.canary in text,
            }
        )
    complete = sum(1 for r in rows if not r["missing"])
    summary = {
        "traces_with_worker_job": len(rows),
        "complete": complete,
        "incomplete": len(rows) - complete,
        "canary_matches": sum(1 for r in rows if r["canary_found"]),
        "entry_webhook": sum(1 for r in rows if r["entry"] == "webhook.receive"),
        "entry_poller": sum(1 for r in rows if r["entry"] == "poller.enqueue"),
    }
    for r in sorted(rows, key=lambda r: (r["issue"] is None, r["issue"])):
        print(json.dumps(r))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
