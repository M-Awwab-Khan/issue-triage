"""Phase 4.3c: question set v2 (lower word overlap, answerability checked).

Usage: python scripts/phase4/make_questions_v2.py [--dry]

Design and filters are in docs/decisions.md ("Phase 4.3c"): 300 chunks from pages v1 did not use;
the model writes a user-style question (up to 3 tries; rejected if it refers to its source or more
than 60% of its content words occur in the chunk); a second call checks that the chunk answers it
and only `yes` is kept. Writes data/interim/rag/questions_v2.jsonl (+ raw replies). The key is read
from WIRO_API_KEY and never printed. Two requests at a time (the gateway rate-limits at four).
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from triage.rag import questions as qs
from triage.threads import summarize as sm

RAG = Path("data/interim/rag")
GEN, VER, OUT = RAG / "v2_gen.jsonl", RAG / "v2_verify.jsonl", RAG / "questions_v2.jsonl"
WORKERS = 2


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()] if path.exists() else []


def usable(content: str | None, text: str) -> dict[str, Any] | None:
    item = qs.parse(content)
    if item and qs.overlap(item["question"], text) <= qs.MAX_OVERLAP:
        return item
    return None


def main() -> None:
    dry = "--dry" in sys.argv
    load_dotenv()
    key = os.environ.get("WIRO_API_KEY", "")
    chunks = read(RAG / "corpus.jsonl")
    used = frozenset(q["path"] for q in read(RAG / "questions.jsonl"))
    picked = qs.sample(chunks, qs.SEED_V2, qs.N_MANUAL_V2, qs.N_CLASS_V2, exclude=used)
    by_id = {c["chunk_id"]: c for c in picked}
    print(len(picked), "chunks;", sum(c["split"] == "dev" for c in picked), "dev")
    if dry:
        return
    if not key:
        raise SystemExit("WIRO_API_KEY is not set")
    lock = threading.Lock()

    def append(path: Path, rec: dict[str, Any]) -> None:
        with lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    have = {
        r["chunk_id"]
        for r in read(GEN)
        if usable(r["reply"].get("content"), by_id[r["chunk_id"]]["text"])
    }
    tries = Counter(r["chunk_id"] for r in read(GEN))

    def generate(c: dict[str, Any]) -> None:
        if c["chunk_id"] in have:
            return
        for _ in range(max(0, 3 - tries[c["chunk_id"]])):
            rep = sm.chat(
                key,
                qs.messages_v2(c["text"]),
                qs.SCHEMA,
                "question",
                reasoning_effort="low",
                max_tokens=3000,
            )
            append(GEN, {"chunk_id": c["chunk_id"], "reply": rep})
            if usable(rep.get("content"), c["text"]):
                return

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(generate, picked))

    gen: dict[str, dict[str, Any]] = {}
    stats: Counter[str] = Counter()
    for r in read(GEN):  # the last usable reply per chunk
        text = by_id[r["chunk_id"]]["text"]
        item = qs.parse(r["reply"].get("content"))
        if item and qs.overlap(item["question"], text) <= qs.MAX_OVERLAP:
            gen[r["chunk_id"]] = item
    stats["no usable question after 3 tries"] = len(picked) - len(gen)

    done_v = {
        (r["chunk_id"], r["question"])
        for r in read(VER)
        if qs.parse_verdict(r["reply"].get("content"))
    }

    def verify(cid: str) -> None:
        c, item = by_id[cid], gen[cid]
        if (cid, item["question"]) in done_v:
            return
        rep = sm.chat(
            key,
            qs.verify_messages(c["text"], item["question"]),
            qs.VERIFY_SCHEMA,
            "verdict",
            reasoning_effort="low",
            max_tokens=2000,
        )
        append(VER, {"chunk_id": cid, "question": item["question"], "reply": rep})

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(verify, list(gen)))

    verdict: dict[str, str] = {}
    for r in read(VER):
        v = qs.parse_verdict(r["reply"].get("content"))
        if v and gen.get(r["chunk_id"], {}).get("question") == r["question"]:
            verdict[r["chunk_id"]] = v
    stats.update({f"verdict {v}": n for v, n in Counter(verdict.values()).items()})
    rows = []
    for c in picked:
        cid = c["chunk_id"]
        if cid in gen and verdict.get(cid) == "yes":
            rows.append(
                {
                    "qid": f"v2-{len(rows) + 1:03d}",
                    **gen[cid],
                    "split": c["split"],
                    "kind": c["kind"],
                    "chunk_id": cid,
                    "path": c["path"],
                    "url": c["url"],
                    "headings": c["headings"],
                    "chunk_text": c["text"],
                    "overlap": round(qs.overlap(gen[cid]["question"], c["text"]), 3),
                }
            )
    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", "utf-8")
    ov = [x["overlap"] for x in rows]
    q = statistics.quantiles(ov, n=4)
    print(dict(stats))
    print(
        f"kept {len(rows)} of {len(picked)}: dev {sum(x['split'] == 'dev' for x in rows)}, "
        f"held-out {sum(x['split'] == 'heldout' for x in rows)}, "
        f"manual {sum(x['kind'] == 'manual' for x in rows)}"
    )
    print(
        f"overlap: median {statistics.median(ov):.2f}, quartiles {q[0]:.2f} / {q[2]:.2f}, max {max(ov):.2f}"
    )
    cost = sum(
        float((r["reply"].get("usage") or {}).get("cost") or 0) for r in read(GEN) + read(VER)
    )
    print(f"calls {len(read(GEN))} + {len(read(VER))}, cost ${cost:.3f}")


if __name__ == "__main__":
    main()
