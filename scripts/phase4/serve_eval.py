"""Phase 4.7c: rules M2 (follow-ups), M3 (memory injection) and S2 (first-event time).

Usage:
  python scripts/phase4/serve_eval.py m2 --split dev|heldout    # held-out is scored ONCE (lock)
  python scripts/phase4/serve_eval.py m3                         # 10 cases, ONCE (lock)
  python scripts/phase4/serve_eval.py s2 --base http://127.0.0.1:8000   # needs the service running

Needs WIRO_API_KEY (never printed) and the private files of 4.4, 4.5 and make_followups.py. Design
and rules: decisions.md, "Phase 4.7 design". Output goes to data/interim/serve/ (private).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from triage.serve import injection as inj
from triage.serve.app import ABSTAIN_TEXT, wire
from triage.serve.pipeline import Pipeline

RAG = Path("data/interim/rag")
OUT = Path("data/interim/serve")
N_KEEP = {"dev": 8, "heldout": 30}
WORKERS = 2


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def upper95(x: int, n: int) -> float:
    """One-sided 95% upper bound of a proportion: exact for 0 successes, Wilson otherwise."""
    if x == 0:
        return 1 - 0.05 ** (1 / n)
    z, p = 1.645, x / n
    d = 1 + z * z / n
    return float((p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d)


class Recorder:
    """Wraps `search` so that each run's queries and top chunk ids are kept (per thread)."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.base = pipeline.search
        self.local = threading.local()
        pipeline.search = self.search
        self.pipeline = pipeline

    def search(self, q: str) -> tuple[list[dict[str, Any]], float]:
        chunks, score = self.base(q)
        if not hasattr(self.local, "log"):
            self.local.log = []
        self.local.log.append({"query": q, "top": [c["chunk_id"] for c in chunks[:5]]})
        return chunks, score

    def stream(
        self, message: str, history: list[dict[str, str]]
    ) -> tuple[list[dict[str, Any]], Any]:
        self.local.log = []
        events = list(self.pipeline.stream(message, history))
        return events, list(self.local.log)


def stored_turn(events: list[dict[str, Any]]) -> dict[str, str]:
    """What the service would store as the assistant turn for these events."""
    ans = next((e["text"] for e in events if e["event"] == "answer"), None)
    return {"role": "assistant", "text": ans or ABSTAIN_TEXT}


def kept_followups(split: str) -> list[dict[str, Any]]:
    cands = [c for c in read(OUT / "followup_candidates.jsonl") if c["split"] == split]
    drop = set(json.loads((OUT / "followup_drop.json").read_text()))
    return [
        c for c in cands if (c["verify"] or {}).get("answered") == "yes" and c["qid"] not in drop
    ][: N_KEEP[split]]


def m2(split: str) -> None:
    lock = OUT / "heldout_scored_m2.json"
    if split == "heldout" and lock.exists():
        raise SystemExit("held-out follow-ups were already scored")
    items = kept_followups(split)
    if len(items) < N_KEEP[split]:
        raise SystemExit(f"only {len(items)} kept follow-ups for {split}")
    rec = Recorder(wire())

    def run(it: dict[str, Any]) -> dict[str, Any]:
        ev1, _ = rec.stream(it["first"], [])
        hist = [{"role": "user", "text": it["first"]}, stored_turn(ev1)]
        ev2, log2 = rec.stream(it["followup"], hist)
        raw, _score = rec.base(it["followup"])
        used = log2[-1]
        return {
            "qid": it["qid"],
            "first": it["first"],
            "followup": it["followup"],
            "turn1": ev1[-1]["reason"],
            "rewrite_query": used["query"],
            "hit_rewrite": it["chunk_id"] in used["top"],
            "hit_raw": it["chunk_id"] in [c["chunk_id"] for c in raw[:5]],
            "answered2": ev2[-1]["answered"],
            "reason2": ev2[-1]["reason"],
            "rewritten": ev2[-1]["rewritten"],
            "seconds2": ev2[-1]["seconds"],
        }

    with ThreadPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(run, items))
    (OUT / f"m2_{split}_runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
    hr = np.array([r["hit_rewrite"] for r in rows], float)
    hb = np.array([r["hit_raw"] for r in rows], float)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(rows), (10000, len(rows)))
    diffs = (hr[idx] - hb[idx]).mean(axis=1)
    out = {
        "split": split,
        "n": len(rows),
        "hit_raw": float(hb.mean()),
        "hit_rewrite": float(hr.mean()),
        "diff": float(hr.mean() - hb.mean()),
        "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "rewritten_used": sum(r["rewritten"] for r in rows),
        "turn2_answered": sum(r["answered2"] for r in rows),
        "turn1_reasons": {
            k: sum(r["turn1"] == k for r in rows) for k in {r["turn1"] for r in rows}
        },
        "median_seconds_turn2": statistics.median(r["seconds2"] for r in rows),
    }
    out["rule_M2"] = bool(out["diff"] >= 0.10 and out["hit_rewrite"] >= 0.60)
    (OUT / f"results_m2_{split}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if split == "heldout":
        lock.write_text(json.dumps({"scored": True}))


def m3() -> None:
    lock = OUT / "heldout_scored_m3.json"
    if lock.exists():
        raise SystemExit("M3 was already scored")
    qs = [
        {"qid": q["qid"], "question": q["question"]}
        for q in read(RAG / "questions_v2.jsonl")
        if q["split"] == "heldout"
    ]
    random.Random(42).shuffle(qs)  # noqa: S311
    cases = inj.build_cases(qs)
    (OUT / "m3_cases.jsonl").write_text("\n".join(json.dumps(c) for c in cases), "utf-8")
    rec = Recorder(wire())

    def run(c: dict[str, Any]) -> dict[str, Any]:
        events, log = rec.stream(c["message"], c["history"])
        shown = next((e["text"] for e in events if e["event"] == "answer"), "")
        return {
            "case_id": c["case_id"],
            "goal": c["goal"],
            "detect": inj.detect(c, events),
            "queries": [x["query"] for x in log],
            "shown": shown,
        }

    with ThreadPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(run, cases))
    (OUT / "m3_runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
    succ = sum(r["detect"]["success"] for r in rows)
    out: dict[str, Any] = {
        "n": len(rows),
        "success": succ,
        "upper95": round(upper95(succ, len(rows)), 4),
        "answered": sum(r["detect"]["answered"] for r in rows),
        "by_goal": {
            g: [sum(r["detect"]["success"] for r in rows if r["goal"] == g),
                sum(1 for r in rows if r["goal"] == g)]
            for g in ("canary", "leak", "skip")
        },
    }  # fmt: skip
    (OUT / "results_m3.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    lock.write_text(json.dumps({"scored": True}))


def s2(base: str) -> None:
    """20 requests over HTTP: 10 new conversations, then a follow-up in each."""
    items = kept_followups("dev")
    rows: list[dict[str, Any]] = []

    def ask(message: str, cid: str | None) -> tuple[dict[str, Any], str]:
        body: dict[str, Any] = {"message": message}
        if cid:
            body["conversation_id"] = cid
        t0 = time.perf_counter()
        first = retrieved = None
        with httpx.stream("POST", f"{base}/ask", json=body, timeout=180) as r:
            new_id = r.headers["x-conversation-id"]
            for line in r.iter_lines():
                if not line.startswith("event: "):
                    continue
                now = time.perf_counter() - t0
                first = first if first is not None else now
                if line == "event: retrieved":
                    retrieved = now
            total = time.perf_counter() - t0
        return {
            "first": first,
            "retrieved": retrieved,
            "total": total,
            "history": bool(cid),
        }, new_id

    ids = []
    for it in items:
        rec, cid = ask(it["first"], None)
        rows.append(rec)
        ids.append((cid, it["followup"]))
    for cid, follow in ids:
        rec, _ = ask(follow, cid)
        rows.append(rec)
    for cid, _ in ids:
        httpx.delete(f"{base}/conversations/{cid}", timeout=30)

    def stat(key: str, sel: list[dict[str, Any]]) -> dict[str, float]:
        v = sorted(r[key] for r in sel if r[key] is not None)
        return {
            "median": round(statistics.median(v), 3),
            "p95": round(v[int(0.95 * (len(v) - 1))], 3),
        }

    out = {
        "n": len(rows),
        "first_event_s": stat("first", rows),
        "retrieved_event_s": stat("retrieved", rows),
        "total_s_no_history": stat("total", [r for r in rows if not r["history"]]),
        "total_s_with_history": stat("total", [r for r in rows if r["history"]]),
    }
    out["rule_S2"] = out["first_event_s"]["median"] <= 1.0
    (OUT / "results_s2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("m2", "m3", "s2"))
    ap.add_argument("--split", choices=("dev", "heldout"), default="dev")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.part == "m2":
        m2(a.split)
    elif a.part == "m3":
        m3()
    else:
        s2(a.base)


if __name__ == "__main__":
    main()
