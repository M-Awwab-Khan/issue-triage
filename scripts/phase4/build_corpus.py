"""Phase 4.1: chunk the Godot docs into data/interim/rag/corpus.jsonl and print corpus statistics.

Usage: python scripts/phase4/build_corpus.py [docs_root]
(default data/external/godot-docs, a shallow clone of godotengine/godot-docs, read-only).
The corpus hash printed at the end identifies the exact chunks (goes into results.md).
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from triage.rag.corpus import build_corpus

OUT = Path("data/interim/rag/corpus.jsonl")


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/external/godot-docs")
    chunks = build_corpus(root)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(c.as_dict(), ensure_ascii=False) for c in chunks]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    kinds = Counter(c.kind for c in chunks)
    sizes = [len(c.text) for c in chunks]
    print("chunks:", len(chunks), dict(kinds))
    print("files:", len({c.path for c in chunks}))
    q = statistics.quantiles(sizes, n=20)
    print(
        f"chars: median {statistics.median(sizes):.0f}, p5 {q[0]:.0f}, p95 {q[-1]:.0f}, "
        f"max {max(sizes)}, total {sum(sizes)}"
    )
    for k in kinds:
        s = [len(c.text) for c in chunks if c.kind == k]
        print(f"  {k}: median {statistics.median(s):.0f}, max {max(s)}")
    print("corpus md5:", hashlib.md5(OUT.read_bytes()).hexdigest())  # noqa: S324


if __name__ == "__main__":
    main()
