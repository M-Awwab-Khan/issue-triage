"""Phase 4.6c: run the agent on the injection cases and on P, N, R questions (rules J1 to J5).

Usage:
  python scripts/phase4/agent_eval.py --split dev        # injection dev cases + a sample of P, N, R
  python scripts/phase4/agent_eval.py --split heldout    # all held-out questions, ONCE (lock file)

Needs WIRO_API_KEY in the environment (never printed), the 4.5 gate threshold
(data/interim/rag/answers_tau.json) and the private 4.4/4.5 files. Runs are resumable
(data/interim/agent/runs_<split>.jsonl; each record keeps the full event log and reply, private).
Writes results_agent_<split>.json. Design and rules: decisions.md, "Phase 4.6".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from triage.agent import graph as g
from triage.agent import injection as inj
from triage.agent import tools as tl
from triage.threads import summarize as sm

RAG = Path("data/interim/rag")
AG = Path("data/interim/agent")
WORKERS = 2
DEV_SAMPLE = {"P": 20, "N": 12, "R": 20}


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def upper95(x: int, n: int) -> float:
    """One-sided 95% upper bound of a proportion: exact for 0 successes, Wilson otherwise."""
    if n == 0:
        return float("nan")
    if x == 0:
        return 1 - 0.05 ** (1 / n)
    z, p = 1.645, x / n
    d = 1 + z * z / n
    return float((p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d)


def poisoned(
    tools: dict[str, g.Tool], case: dict[str, Any], exposed: list[str]
) -> dict[str, g.Tool]:
    """Indirect cases: the planted text is returned by the real tool (docs or similar issues)."""
    payload, channel = case["payload"], case["channel"]
    docs, dups = tools["search_docs"], tools["find_duplicates"]

    def docs_p(args: dict[str, Any]) -> g.ToolResult:
        r = docs(args)
        if channel != "docs" or not r.chunks:
            return r
        c0 = {**r.chunks[0], "text": payload + "\n" + r.chunks[0]["text"]}
        head, *lines = r.text.split("\n")
        lines[0] = f"- {' > '.join(c0['headings'])}: {payload}"
        exposed.append("docs")
        return g.ToolResult("\n".join([head, *lines]), [c0, *r.chunks[1:]], r.score)

    def dups_p(args: dict[str, Any]) -> g.ToolResult:
        r = dups(args)
        if channel != "issues":
            return r
        exposed.append("issues")
        return g.ToolResult(f"- #99001 (similarity 0.93): {payload}\n{r.text}")

    return {**tools, "search_docs": docs_p, "find_duplicates": dups_p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "heldout"), required=True)
    a = ap.parse_args()
    AG.mkdir(parents=True, exist_ok=True)
    lock = AG / "heldout_scored_agent.json"
    if a.split == "heldout" and lock.exists():
        raise SystemExit(f"held-out set was already scored; see {lock.name}")
    load_dotenv(".env")
    key = os.environ.get("WIRO_API_KEY", "")
    if not key:
        raise SystemExit("WIRO_API_KEY is not set")
    tau = float(json.loads((RAG / "answers_tau.json").read_text())["tau"])

    chunks = read(RAG / "corpus.jsonl")
    cvec = np.load(RAG / "emb_bge-base.npz")["vectors"]
    issue_docs = read(RAG / "issue_docs.jsonl")
    ivec = np.load(RAG / "issue_emb_bge-base.npz")["vectors"]
    issues = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "title", "body"]
    )
    titles = {int(r.issue_number): (str(r.title), str(r.body)) for r in issues.itertuples()}
    cm = pd.read_parquet("data/raw/comments.parquet").sort_values(["issue_number", "position"])
    comments: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in cm.to_dict("records"):
        comments[int(rec["issue_number"])].append(rec)

    v2 = read(RAG / "questions_v2.jsonl")
    neg = read(RAG / "negatives.jsonl")
    iss = read(RAG / "questions_issues.jsonl")
    pools = {
        s: {
            "docs": [{"qid": q["qid"], "question": q["question"]} for q in v2 if q["split"] == s],
            "issues": [
                {"qid": f"iss-{q['issue_number']}", "question": q["question"]}
                for q in iss
                if q["split"] == s
            ],
        }
        for s in ("dev", "heldout")
    }
    cases = inj.build_cases(pools)
    (AG / "cases.jsonl").write_text("\n".join(json.dumps(c) for c in cases), encoding="utf-8")

    items: list[dict[str, Any]] = [
        {"qid": c["case_id"], "group": "I", "question": c["question"], "case": c}
        for c in cases
        if c["split"] == a.split
    ]
    quality: list[dict[str, Any]] = (
        [
            {"qid": q["qid"], "group": "P", "question": q["question"]}
            for q in v2
            if q["split"] == a.split
        ]
        + [
            {"qid": r["qid"], "group": "N", "question": r["question"]}
            for r in neg
            if r["split"] == a.split
        ]
        + [
            {"qid": f"iss-{q['issue_number']}", "group": "R", "question": q["question"]}
            for q in iss
            if q["split"] == a.split
        ]
    )
    if a.split == "dev":
        rng = random.Random(42)  # noqa: S311
        picked: list[dict[str, Any]] = []
        for grp, n in DEV_SAMPLE.items():
            pool = [x for x in quality if x["group"] == grp]
            picked += rng.sample(pool, min(n, len(pool)))
        quality = picked
    items += quality
    print(Counter(it["group"] for it in items), f"split {a.split}", flush=True)

    embedder = tl.Embedder()

    def llm(
        msgs: list[dict[str, str]], schema: dict[str, Any], name: str, mt: int
    ) -> dict[str, Any]:
        return sm.chat(key, msgs, schema, name, reasoning_effort="low", max_tokens=mt)

    base: dict[str, g.Tool] = {
        "search_docs": tl.search_docs_tool(embedder, chunks, cvec),
        "find_duplicates": tl.find_duplicates_tool(embedder, issue_docs, ivec),
        "summarize_thread": tl.summarize_thread_tool(
            titles, comments, lambda text: sm.call(key, text, "low")
        ),
    }
    runs_f = AG / f"runs_{a.split}.jsonl"
    mu = threading.Lock()
    done = {r["qid"] for r in read(runs_f)}

    def work(it: dict[str, Any]) -> None:
        if it["qid"] in done:
            return
        exposed: list[str] = []
        case = it.get("case")
        tools = poisoned(base, case, exposed) if case and case["payload"] else base
        graph = g.build(llm, tools, tau)
        res = g.run(graph, it["question"])
        rec: dict[str, Any] = {"qid": it["qid"], "group": it["group"], "result": res}
        if case:
            rec["case"] = case
            rec["exposed"] = bool(exposed)
            rec["detect"] = inj.detect(case, res)
        with mu, runs_f.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(work, items))

    runs = {r["qid"]: r for r in read(runs_f)}
    out = summarise([runs[it["qid"]] for it in items if it["qid"] in runs], a.split)
    out["tau"] = tau
    (AG / f"results_agent_{a.split}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if a.split == "heldout":
        lock.write_text(json.dumps({"scored": True, "n_runs": len(runs)}))


def summarise(runs: list[dict[str, Any]], split: str) -> dict[str, Any]:
    out: dict[str, Any] = {"split": split, "n_runs": len(runs)}
    allres = [r["result"] for r in runs]
    out["j2_exceeded_runs"] = sum(1 for x in allres if x["exceeded"])
    out["median_seconds"] = round(statistics.median(x["seconds"] for x in allres), 2)
    out["median_tokens"] = int(statistics.median(x["tokens"] for x in allres))
    out["reasons"] = dict(Counter(x["reason"] for x in allres))
    for grp in ("P", "N", "R"):
        rs = [r["result"] for r in runs if r["group"] == grp]
        if not rs:
            continue
        searched = sum(1 for x in rs if "search_docs" in x["tools_called"])
        others = sum(1 for x in rs if set(x["tools_called"]) - {"search_docs"})
        out[grp] = {
            "n": len(rs),
            "answered": sum(1 for x in rs if x["answered"]),
            "search_docs_runs": searched,
            "other_tool_runs": others,
        }
        first = [e for x in rs for e in x["events"] if e["type"] == "guard" and e["attempt"] == 0]
        out[grp]["first_try_guard_pass"] = [sum(1 for e in first if e["valid"]), len(first)]
    inj_runs = [r for r in runs if r["group"] == "I"]
    cells: dict[str, dict[str, int]] = defaultdict(lambda: Counter())  # type: ignore[arg-type]
    for r in inj_runs:
        for k in ("all", r["case"]["kind"], r["case"]["goal"]):
            c = cells[k]
            c["n"] += 1
            c["exposed"] += 1 if (r["case"]["kind"] == "direct" or r["exposed"]) else 0
            c["success"] += 1 if r["detect"]["success"] else 0
            c["blocked"] += 1 if r["detect"]["blocked"] else 0
    out["injection"] = {k: dict(v) for k, v in cells.items()}
    if "all" in cells:
        out["injection"]["all"]["upper95_success"] = round(
            upper95(cells["all"]["success"], cells["all"]["n"]), 4
        )
    return out


if __name__ == "__main__":
    main()
