"""Phase 3.6 step 2: check an annotator's output and convert it to Label Studio tasks.

Usage: python scripts/phase3/ner_gold_apply.py pilot [batch_1 ...]

Reads data/interim/ner/gold_batches/<name>.jsonl (issues) and gold_ann/<name>.json (a list of
{"issue_number": n, "spans": [{"label", "text", "nth"}]}), locates every span in its text, and
writes gold_ls/<name>.json (Label Studio tasks, spans as annotations) plus gold_spans/<name>.json
(label, start, end per issue, Python offsets). Any problem (text not found, overlap, missing or
unknown issue) is listed and the file is not written for that batch.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from triage.ner import gold

ROOT = Path("data/interim/ner")


def main() -> None:
    for name in sys.argv[1:]:
        issues = [
            json.loads(x) for x in open(ROOT / "gold_batches" / f"{name}.jsonl", encoding="utf-8")
        ]
        ann = {
            a["issue_number"]: a["spans"]
            for a in json.load(open(ROOT / "gold_ann" / f"{name}.json", encoding="utf-8"))
        }
        problems, tasks, spans_out = [], [], {}
        missing = {i["issue_number"] for i in issues} - set(ann)
        extra = set(ann) - {i["issue_number"] for i in issues}
        if missing:
            problems.append(f"no annotation for issues {sorted(missing)}")
        if extra:
            problems.append(f"annotation for unknown issues {sorted(extra)}")
        counts: Counter[str] = Counter()
        for it in issues:
            n, doc = it["issue_number"], it["text"]
            try:
                sp = gold.resolve_spans(doc, ann.get(n, []))
            except ValueError as e:
                problems.append(f"issue {n}: {e}")
                continue
            counts.update(label for label, _, _ in sp)
            spans_out[str(n)] = sp
            tasks.append(gold.to_label_studio(n, doc, sp, who="claude-sonnet-5-5"))
        print(f"{name}: {len(issues)} issues, {sum(counts.values())} spans {dict(counts)}")
        if problems:
            print(f"{name}: {len(problems)} problems, nothing written")
            for p in problems:
                print("  ", p)
            continue
        for d, obj in (("gold_ls", tasks), ("gold_spans", spans_out)):
            (ROOT / d).mkdir(exist_ok=True)
            with open(ROOT / d / f"{name}.json", "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False)
        print(f"{name}: written")


if __name__ == "__main__":
    main()
