"""Phase 4.2: generate the RAG question set from data/interim/rag/corpus.jsonl.

Usage: python scripts/phase4/make_questions.py [--dry]

Samples 100 chunks (src/triage/rag/questions.py), asks the model for one question per chunk, and
writes data/interim/rag/questions.jsonl plus a review sheet data/interim/rag/review.html for the
owner. The key is read from WIRO_API_KEY and never printed. Two requests run at a time (the gateway
returns HTTP 429 at four). Reruns skip chunks that already have a usable reply.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from triage.rag import questions as qs
from triage.threads import summarize as sm

RAG = Path("data/interim/rag")
RAW = RAG / "question_replies.jsonl"
OUT = RAG / "questions.jsonl"
WORKERS = 2


def main() -> None:
    dry = "--dry" in sys.argv
    load_dotenv()
    key = os.environ.get("WIRO_API_KEY", "")
    corpus_path = RAG / "corpus.jsonl"
    chunks = [json.loads(x) for x in corpus_path.read_text("utf-8").splitlines()]
    print("corpus md5", hashlib.md5(corpus_path.read_bytes()).hexdigest())  # noqa: S324
    picked = qs.sample(chunks)
    print(len(picked), "chunks;", sum(c["split"] == "dev" for c in picked), "dev")
    if dry:
        return
    if not key:
        raise SystemExit("WIRO_API_KEY is not set")
    done: dict[str, dict[str, Any]] = {}
    if RAW.exists():
        for line in RAW.read_text("utf-8").splitlines():
            r = json.loads(line)
            if qs.parse((r["reply"] or {}).get("content")):
                done[r["chunk_id"]] = r
    lock = threading.Lock()

    def one(c: dict[str, Any]) -> None:
        if c["chunk_id"] in done:
            return
        for _ in range(3):  # a reply that refers to its source is redone, up to 3 tries
            rep = sm.chat(
                key,
                qs.messages(c["text"]),
                qs.SCHEMA,
                "question",
                reasoning_effort="low",
                max_tokens=3000,
            )
            with lock, RAW.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"chunk_id": c["chunk_id"], "reply": rep}) + "\n")
            if qs.parse((rep or {}).get("content")):
                return

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, picked))

    replies: dict[str, dict[str, Any]] = {}
    for line in RAW.read_text("utf-8").splitlines():
        r = json.loads(line)
        if qs.parse((r["reply"] or {}).get("content")):
            replies[r["chunk_id"]] = r
    rows = []
    for c in picked:
        r = replies.get(c["chunk_id"])
        item = qs.parse(r["reply"]["content"]) if r else None
        if item:
            rows.append(
                {
                    "qid": f"q{len(rows) + 1:03d}",
                    **item,
                    "split": c["split"],
                    "kind": c["kind"],
                    "chunk_id": c["chunk_id"],
                    "path": c["path"],
                    "url": c["url"],
                    "headings": c["headings"],
                    "chunk_text": c["text"],
                }
            )
    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", "utf-8")
    kept = len(rows)
    print(f"kept {kept} of {len(picked)}; dev {sum(x['split'] == 'dev' for x in rows)}")
    cost = sum(
        float(((json.loads(x)["reply"] or {}).get("usage") or {}).get("cost") or 0)
        for x in RAW.read_text("utf-8").splitlines()
    )
    print(f"cost ${cost:.4f}")
    review(rows)


def review(rows: list[dict[str, Any]]) -> None:
    """A local HTML sheet with a sample of 30 questions for the owner (kinds mixed, seed 7)."""
    import random

    rng = random.Random(7)  # noqa: S311
    sample = rng.sample(rows, min(30, len(rows)))
    cards = []
    for k, x in enumerate(sample, 1):
        radios = "".join(
            f'<label><input type="radio" name="v{k}" value="{v}" onchange="save()">{v}</label>'
            for v in ("good", "ambiguous", "bad")
        )
        cards.append(
            f"<section><h2>{k}. {html.escape(x['question'])}</h2>"
            f"<p><b>Expected section:</b> {html.escape(' > '.join(x['headings']))} "
            f"<small>({html.escape(x['path'])})</small></p>"
            f"<details><summary>Show the source text</summary><pre>{html.escape(x['chunk_text'])}</pre></details>"
            f"<p><b>Reference answer:</b> {html.escape(x['reference_answer'])}</p>{radios}"
            f'<p>Note: <input id="n{k}" size="60" onchange="save()"></p></section>'
            f'<script>ids[{k}]="{x["qid"]}"</script>'
        )
    page = f"""<!doctype html><meta charset="utf-8"><title>Question review</title>
<style>body{{font:15px system-ui;max-width:900px;margin:2rem auto;padding:0 1rem}}
pre{{white-space:pre-wrap;background:#f4f4f4;padding:.7rem;max-height:300px;overflow:auto}}
section{{border-top:3px solid #888;margin-top:1.5rem}}label{{margin-right:1rem}}</style>
<h1>Review {len(sample)} questions</h1>
<p><b>good</b>: a real user could ask it and the source text answers it. <b>ambiguous</b>: unclear, or
other docs could answer it equally well, or only partly answered by the source. <b>bad</b>: not
answerable from the source, unnatural, or the reference answer is wrong. Saved in this browser.
<button onclick="exp()">Download review.csv</button></p>
<script>const ids={{}};</script>
{"".join(cards)}
<script>
const N={len(sample)};
function save(){{const d={{}};for(let k=1;k<=N;k++){{const e=document.querySelector('input[name="v'+k+'"]:checked');
d[k]=[e?e.value:'',document.getElementById('n'+k).value]}}try{{localStorage.setItem('rev',JSON.stringify(d))}}catch(e){{}}}}
try{{const d=JSON.parse(localStorage.getItem('rev')||'{{}}');for(const k in d){{
for(const e of document.querySelectorAll('input[name="v'+k+'"]'))if(e.value===d[k][0])e.checked=true;
document.getElementById('n'+k).value=d[k][1]}}}}catch(e){{}}
function exp(){{let s='qid,verdict,note\\n';for(let k=1;k<=N;k++){{const e=document.querySelector('input[name="v'+k+'"]:checked');
s+=ids[k]+','+(e?e.value:'')+',"'+document.getElementById('n'+k).value.replace(/"/g,"'")+'"\\n'}}
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{{type:'text/csv'}}));a.download='review.csv';a.click()}}
</script>"""
    (RAG / "review.html").write_text(page, encoding="utf-8")
    print("review sheet:", RAG / "review.html")


if __name__ == "__main__":
    main()
