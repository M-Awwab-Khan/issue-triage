"""Phase 3.11: build the 50-item rating sheet for the project owner (blind to the judge).

Usage: python scripts/phase3/rating_sheet.py

Writes data/interim/ratings/rating_sheet.html (a local file, private: it contains scrubbed thread
text; open it in a browser, it makes no network requests) and key.json (item -> issue and kind,
do not look before rating). Items, in random order with the kind hidden: 30 model summaries of
their own thread, 10 lead baselines, 10 negative controls (a model summary shown with another
thread). All 50 threads are different. The same three criteria and scale as the judge are shown.
Ratings are saved in the browser as you go and exported as ratings.csv with the button at the end.
"""

from __future__ import annotations

import html
import json
import random
from pathlib import Path

from triage.threads import judge as jd
from triage.threads import summarize as sm

SRC = Path("data/interim/summaries/summaries.jsonl")
OUT = Path("data/interim/ratings")
SEED = 7
RUBRIC = """
<p><b>faithfulness</b>: 5 = every statement is supported by the thread; 3 = some statements are
unsupported or exaggerated; 1 = it describes something the thread does not say or contradicts it.
Check the status and next step against the last comments.</p>
<p><b>coverage</b>: 5 = problem, main findings and current outcome; 3 = misses an important finding
or the outcome; 1 = misses the point of the thread.</p>
<p><b>concision</b>: 5 = no filler, repetition or irrelevant detail; 3 = noticeably wordy or some
irrelevant detail; 1 = mostly padding, or far too long or too short to be useful.</p>
"""


def main() -> None:
    rows = [json.loads(line) for line in SRC.read_text("utf-8").splitlines()]
    data = {}
    for r in rows:
        if r["kind"] != "normal":
            continue
        d = sm.parse((r["reply"] or {}).get("content"))
        if d is not None:
            data[r["issue"]] = {"thread": r["thread"], "lead": r["lead"], "summary": d}
    rng = random.Random(SEED)  # noqa: S311 (sampling, not security)
    ids = sorted(data)
    rng.shuffle(ids)
    # 10 negative controls: summary of i with the thread of j (a rotation, so j != i)
    neg_i, neg_j = ids[:10], ids[1:10] + ids[:1]
    rest = ids[10:]
    items: list[dict[str, object]] = []
    for i, j in zip(neg_i, neg_j, strict=True):
        items.append(
            {
                "kind": "neg",
                "issue": j,
                "summary_of": i,
                "thread": data[j]["thread"],
                "summary": jd.render_summary(data[i]["summary"]),
            }
        )
    for n in rest[:30]:
        items.append(
            {
                "kind": "model",
                "issue": n,
                "summary_of": n,
                "thread": data[n]["thread"],
                "summary": jd.render_summary(data[n]["summary"]),
            }
        )
    for n in rest[30:40]:
        items.append(
            {
                "kind": "lead",
                "issue": n,
                "summary_of": n,
                "thread": data[n]["thread"],
                "summary": data[n]["lead"],
            }
        )
    rng.shuffle(items)
    OUT.mkdir(parents=True, exist_ok=True)
    key = [
        {"item": k + 1, **{a: x[a] for a in ("kind", "issue", "summary_of")}}
        for k, x in enumerate(items)
    ]
    (OUT / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    cards = []
    for k, x in enumerate(items, 1):
        radios = "".join(
            f'<div class="row"><span>{c}</span>'
            + "".join(
                f'<label><input type="radio" name="{c}{k}" value="{v}" onchange="save()">{v}</label>'
                for v in range(1, 6)
            )
            + "</div>"
            for c in jd.CRITERIA
        )
        cards.append(
            f'<section id="i{k}"><h2>Item {k} of {len(items)}</h2>'
            f"<details><summary>Thread (click to open)</summary><pre>{html.escape(str(x['thread']))}</pre></details>"
            f"<h3>Summary</h3><pre class='sum'>{html.escape(str(x['summary']))}</pre>{radios}</section>"
        )
    page = f"""<!doctype html><meta charset="utf-8"><title>Rating sheet</title>
<style>body{{font:15px system-ui;max-width:900px;margin:2rem auto;padding:0 1rem}}
pre{{white-space:pre-wrap;background:#f4f4f4;padding:.7rem;max-height:420px;overflow:auto}}
.sum{{background:#eef6ff;max-height:none}}section{{border-top:3px solid #888;margin-top:2rem}}
.row{{margin:.3rem 0}}.row span{{display:inline-block;width:110px}}label{{margin-right:1rem}}
#bar{{position:sticky;top:0;background:#fff;padding:.4rem;border-bottom:1px solid #ccc}}</style>
<div id="bar">Rated: <span id="n">0</span>/{len(items)} items fully · <button onclick="exp()">Download ratings.csv</button></div>
<h1>Rate {len(items)} summaries</h1>
<p>Read the thread, then rate the summary on three criteria (1 to 5). Do not use anything but the
thread. Some summaries are bad on purpose. Your answers stay in this browser until you download the CSV.</p>
{RUBRIC}{"".join(cards)}
<script>
const N={len(items)},C={json.dumps(list(jd.CRITERIA))};
function val(c,k){{const e=document.querySelector('input[name="'+c+k+'"]:checked');return e?+e.value:''}}
function save(){{const d={{}};let full=0;for(let k=1;k<=N;k++){{let ok=true;for(const c of C){{d[c+k]=val(c,k);if(d[c+k]==='')ok=false}}if(ok)full++}}
try{{localStorage.setItem('ratings',JSON.stringify(d))}}catch(e){{}}document.getElementById('n').textContent=full}}
try{{const d=JSON.parse(localStorage.getItem('ratings')||'{{}}');for(const k in d){{if(d[k]!=='')for(const e of document.querySelectorAll('input[name="'+k+'"]'))if(+e.value===d[k])e.checked=true}}save()}}catch(e){{}}
function exp(){{let s='item,'+C.join(',')+'\\n';for(let k=1;k<=N;k++)s+=k+','+C.map(c=>val(c,k)).join(',')+'\\n';
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{{type:'text/csv'}}));a.download='ratings.csv';a.click()}}
</script>"""
    (OUT / "rating_sheet.html").write_text(page, encoding="utf-8")
    kinds = [x["kind"] for x in items]
    print({k: kinds.count(k) for k in set(kinds)}, "->", OUT / "rating_sheet.html")


if __name__ == "__main__":
    main()
