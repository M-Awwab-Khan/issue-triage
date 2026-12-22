"""Phase 7 / rule O9: print one trace from Tempo as an indented tree with timings.

Standard library only (runs on the server). Shows span names, start offset, duration, the service,
and only a fixed list of safe attributes (ids, counts, versions, tokens, computed cost): never any
other attribute value, so the output holds no issue text even if a span had some.

    python3 trace_tree.py --span webhook.receive          # newest trace containing that span
    python3 trace_tree.py --span llm.generate --since 3600
    python3 trace_tree.py --trace-id <32 hex>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from typing import Any

SAFE = {
    "issue.number",
    "issue.repo",
    "job.source",
    "job.outcome",
    "job.queued",
    "job.deliveries",
    "model.version",
    "prompt.version",
    "llm.provider",
    "llm.model",
    "llm.purpose",
    "llm.tokens.input",
    "llm.tokens.output",
    "llm.cost_usd",
    "llm.cost_basis",
    "llm.finish_reason",
    "rag.chunks",
    "rag.top_score",
    "github.labels",
    "github.comment",
    "http.method",
    "http.status_code",
    "http.route",
    "error.type",
}


def get(base: str, path: str) -> Any:
    with urllib.request.urlopen(base + path, timeout=20) as r:  # noqa: S310 (fixed local URL)
        return json.loads(r.read())


def val(v: dict[str, Any]) -> Any:
    return next(iter(v.values()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tempo", default="http://127.0.0.1:3200")
    ap.add_argument("--span", default="webhook.receive")
    ap.add_argument("--since", type=int, default=3600)
    ap.add_argument("--trace-id", default="")
    ap.add_argument("--skip", type=int, default=0, help="0 = newest matching trace")
    a = ap.parse_args()
    tid = a.trace_id
    if not tid:
        now = int(time.time())
        q = urllib.parse.quote(f'{{ name = "{a.span}" }}')
        found = get(a.tempo, f"/api/search?q={q}&start={now - a.since}&end={now + 60}&limit=50")
        traces = sorted(
            found.get("traces", []), key=lambda t: int(t["startTimeUnixNano"]), reverse=True
        )
        if len(traces) <= a.skip:
            print("no trace found", file=sys.stderr)
            return 1
        tid = traces[a.skip]["traceID"]
    raw = get(a.tempo, f"/api/traces/{tid}")
    spans: list[dict[str, Any]] = []
    for b in raw["batches"]:
        svc = next(
            (
                val(x["value"])
                for x in b.get("resource", {}).get("attributes", [])
                if x["key"] == "service.name"
            ),
            "?",
        )
        for ss in b["scopeSpans"]:
            for s in ss["spans"]:
                s["_svc"] = svc
                spans.append(s)
    by_parent: dict[str, list[dict[str, Any]]] = {}
    ids = {s["spanId"] for s in spans}
    for s in spans:
        p = s.get("parentSpanId", "")
        by_parent.setdefault(p if p in ids else "", []).append(s)
    t0 = min(int(s["startTimeUnixNano"]) for s in spans)
    print(
        f"trace {tid}  spans={len(spans)}  total={(max(int(s['endTimeUnixNano']) for s in spans) - t0) / 1e6:.0f} ms"
    )

    def show(s: dict[str, Any], depth: int) -> None:
        start = (int(s["startTimeUnixNano"]) - t0) / 1e6
        dur = (int(s["endTimeUnixNano"]) - int(s["startTimeUnixNano"])) / 1e6
        attrs = {x["key"]: val(x["value"]) for x in s.get("attributes", []) if x["key"] in SAFE}
        extra = "  " + " ".join(f"{k}={v}" for k, v in attrs.items()) if attrs else ""
        print(
            f"{'  ' * depth}{s['name']:<{34 - 2 * depth}} +{start:8.1f} ms  {dur:8.1f} ms  [{s['_svc']}]{extra}"
        )
        for c in sorted(by_parent.get(s["spanId"], []), key=lambda x: int(x["startTimeUnixNano"])):
            show(c, depth + 1)

    for root in sorted(by_parent.get("", []), key=lambda x: int(x["startTimeUnixNano"])):
        show(root, 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
