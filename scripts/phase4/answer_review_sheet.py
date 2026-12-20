"""Phase 4.5: a review sheet of 20 held-out answers for the owner to rate (private HTML).

Usage: python scripts/phase4/answer_review_sheet.py

Takes 10 answerable (P) and 10 real-issue (R) held-out questions that the system ANSWERED (same
gate and fail-closed rule as answer_eval.py), seed 42, and writes data/interim/rag/review_answers.html
with the question, the answer, and the numbered sources, plus empty rating boxes (faithfulness and
usefulness, 1 to 5). Private: R questions contain scrubbed issue text. Run after the held-out run.
"""

from __future__ import annotations

import html
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from triage.rag import answer as ans
from triage.rag import retrieve as rt

RAG = Path("data/interim/rag")


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def last_parsed(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in read(path):
        p = ans.parse(r["reply"].get("content"))
        if p:
            out[r["qid"]] = p
    return out


def main() -> None:
    tau = float(json.loads((RAG / "answers_tau.json").read_text())["tau"])
    chunks = read(RAG / "corpus.jsonl")
    cvec = np.load(RAG / "emb_bge-base.npz")["vectors"]
    first, second = (
        last_parsed(RAG / "answers_heldout.jsonl"),
        last_parsed(RAG / "answers_retry_heldout.jsonl"),
    )
    pool: dict[str, list[dict[str, Any]]] = {"P": [], "R": []}
    v2 = read(RAG / "questions_v2.jsonl")
    qv2 = np.load(RAG / "q2_bge-base.npz")["prefixed"]
    iss = read(RAG / "questions_issues.jsonl")
    qiss = np.load(RAG / "qi_bge-base.npz")["prefixed"]
    cand = [
        ("P", q["qid"], q["question"], qv2[i]) for i, q in enumerate(v2) if q["split"] == "heldout"
    ]
    cand += [
        ("R", f"iss-{q['issue_number']}", q["question"], qiss[i])
        for i, q in enumerate(iss)
        if q["split"] == "heldout"
    ]
    for g, qid, question, vec in cand:
        sc = rt.dense_scores(vec[None, :], cvec)[0]
        top = [int(j) for j in np.argsort(-sc)[: ans.K]]
        a1 = first.get(qid)
        if not a1 or sc[top[0]] < tau or not a1["answerable"]:
            continue
        final = a1["answer"] if ans.check(a1["answer"])["valid"] else None
        if final is None:
            a2 = second.get(qid)
            if a2 and a2["answerable"] and ans.check(a2["answer"])["valid"]:
                final = a2["answer"]
        if final:
            pool[g].append({"qid": qid, "question": question, "answer": final, "top": top})
    rng = random.Random(42)  # noqa: S311
    pick = [x for g in ("P", "R") for x in rng.sample(pool[g], min(10, len(pool[g])))]
    rng.shuffle(pick)
    parts = [
        "<meta charset='utf-8'><title>Answer review</title><style>body{font-family:sans-serif;"
        "max-width:900px;margin:2em auto}.c{border:1px solid #888;margin:1.5em 0;padding:1em}"
        "pre{white-space:pre-wrap}.s{color:#444;font-size:.85em}</style>",
        "<h1>Rate each answer (1 to 5)</h1><p>Faithfulness: does every sentence follow from the "
        "numbered sources it cites? Usefulness: does it answer the question? Write your ratings "
        "next to each item number and send them back. Private file; delete when done.</p>",
    ]
    for n, x in enumerate(pick, start=1):
        src = "".join(
            f"<details><summary class='s'>[{i}] {html.escape(' > '.join(chunks[j]['headings']))}"
            f"</summary><pre class='s'>{html.escape(chunks[j]['text'][: ans.MAX_SOURCE_CHARS])}</pre>"
            f"</details>"
            for i, j in enumerate(x["top"], start=1)
        )
        parts.append(
            f"<div class='c'><h3>Item {n}</h3><b>Question</b><pre>{html.escape(x['question'][:1500])}"
            f"</pre><b>Answer</b><pre>{html.escape(x['answer'])}</pre>{src}"
            f"<p>Faithfulness (1-5): ____ &nbsp; Usefulness (1-5): ____</p></div>"
        )
    out = RAG / "review_answers.html"
    out.write_text("\n".join(parts), encoding="utf-8")
    key = RAG / "review_answers_key.json"
    key.write_text(json.dumps([{"item": n, "qid": x["qid"]} for n, x in enumerate(pick, start=1)]))
    print(f"wrote {out} ({len(pick)} items; pools P {len(pool['P'])}, R {len(pool['R'])})")


if __name__ == "__main__":
    main()
