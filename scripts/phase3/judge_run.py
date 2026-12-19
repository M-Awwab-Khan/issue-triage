"""Phase 3.11: judge the stored summaries (rubric, 3 runs each) and check every claim.

Usage: python scripts/phase3/judge_run.py [--dry]

Reads data/interim/summaries/summaries.jsonl (the 100 normal threads). Rubric targets:
  model - the model summary of its own thread (100)
  lead  - the no-model lead baseline of its own thread (100)
  neg   - negative control: the model summary of thread i shown with the thread of another issue j
          (50 pairs, a derangement of a random subset, seed 42); faithfulness must come out low
Each target is judged 3 times (the gateway ignores temperature and seed, so runs differ). The claim
check judges each finding of each model summary against only the comments it cites, once.
Everything is stored in data/interim/judge/ (private) and the run resumes where it stopped.
Three requests run at a time (four hit the gateway's rate limit, HTTP 429). The key is read from WIRO_API_KEY and never printed.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from triage.threads import judge as jd
from triage.threads import summarize as sm

SRC = Path("data/interim/summaries/summaries.jsonl")
OUT = Path("data/interim/judge")
RUNS = 3
WORKERS = 3
SEED = 42
N_NEG = 50


def load() -> dict[int, dict[str, Any]]:
    rows = [json.loads(line) for line in SRC.read_text("utf-8").splitlines()]
    out = {}
    for r in rows:
        if r["kind"] != "normal":
            continue
        d = sm.parse((r["reply"] or {}).get("content"))
        if d is not None:
            out[r["issue"]] = {"thread": r["thread"], "lead": r["lead"], "summary": d}
    return out


def negative_pairs(issues: list[int]) -> list[tuple[int, int]]:
    """(summary of i, thread of j) with j != i, for 50 random issues."""
    rng = np.random.default_rng(SEED)
    pick = [int(x) for x in rng.choice(sorted(issues), size=N_NEG, replace=False)]
    other = pick[1:] + pick[:1]  # a rotation: nobody is paired with their own thread
    return list(zip(pick, other, strict=True))


def append(path: Path, lock: threading.Lock, rec: dict[str, Any]) -> None:
    with lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def done_keys(path: Path, fields: tuple[str, ...]) -> set[tuple[Any, ...]]:
    """Keys of records that hold a usable verdict (failed or truncated replies are redone)."""
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text("utf-8").splitlines():
        r = json.loads(line)
        rep = r["reply"]
        content = rep.get("content")
        usable = (
            rep.get("no_valid_citation")
            or (jd.parse_rubric(content) if "run" in r else jd.parse_claim(content))
        ) and "error" not in rep
        if usable:
            out.add(tuple(r[f] for f in fields))
    return out


def main() -> None:
    dry = "--dry" in sys.argv
    load_dotenv()
    key = os.environ.get("WIRO_API_KEY", "")
    if not dry and not key:
        raise SystemExit("WIRO_API_KEY is not set")
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    pairs = negative_pairs(list(data))
    tasks: list[tuple[str, int, int, str, str]] = []  # target, issue, run, thread, summary text
    for n, v in data.items():
        for run in range(RUNS):
            tasks.append(("model", n, run, v["thread"], jd.render_summary(v["summary"])))
            tasks.append(("lead", n, run, v["thread"], v["lead"]))
    for i, j in pairs:
        for run in range(RUNS):
            tasks.append(("neg", i, run, data[j]["thread"], jd.render_summary(data[i]["summary"])))
    key_path = Path("data/interim/ratings/key.json")
    if key_path.exists():  # the 10 negative controls the owner rates: judge exactly those pairs
        for it in json.loads(key_path.read_text("utf-8")):
            if it["kind"] == "neg":
                i, j = it["summary_of"], it["issue"]
                for run in range(RUNS):
                    text = jd.render_summary(data[i]["summary"])
                    tasks.append(("neg_sheet", i, run, data[j]["thread"], text))
    claims = []
    for n, v in data.items():
        by_num = jd.comments_by_number(v["thread"])
        for k, f in enumerate(v["summary"]["findings"]):
            cites = [c for c in f["comments"] if c in by_num]
            claims.append((n, k, f["claim"], "\n".join(by_num[c] for c in sorted(set(cites)))))
    print(f"{len(tasks)} rubric calls, {len(claims)} claim calls")
    if dry:
        return
    rub_path, clm_path = OUT / "rubric.jsonl", OUT / "claims.jsonl"
    done_r = done_keys(rub_path, ("target", "issue", "run"))
    done_c = done_keys(clm_path, ("issue", "k"))
    lock = threading.Lock()

    def do_rubric(t: tuple[str, int, int, str, str]) -> None:
        target, n, run, thread, text = t
        if (target, n, run) in done_r:
            return
        rep = jd.rubric(key, thread, text)
        append(rub_path, lock, {"target": target, "issue": n, "run": run, "reply": rep})

    def do_claim(c: tuple[int, int, str, str]) -> None:
        n, k, claim, cited = c
        if (n, k) in done_c:
            return
        if not cited:  # every cited number was invalid, nothing to check against
            rep: dict[str, Any] = {"content": None, "no_valid_citation": True}
        else:
            rep = jd.claim_check(key, claim, cited)
        append(clm_path, lock, {"issue": n, "k": k, "reply": rep})

    with ThreadPoolExecutor(WORKERS) as ex:
        for i, _ in enumerate(ex.map(do_rubric, tasks), 1):
            if i % 50 == 0:
                print(f"rubric {i}/{len(tasks)}", flush=True)
        for i, _ in enumerate(ex.map(do_claim, claims), 1):
            if i % 100 == 0:
                print(f"claims {i}/{len(claims)}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
