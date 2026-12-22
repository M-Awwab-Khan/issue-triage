"""Check that every number written into the showcase pages comes from the project record.

The project rule (AGENTS.md): no number goes anywhere unless it is in docs/results.md.
This script extracts decimal numbers (0.670, 4.63, -0.012) and thousands-separated
integers (9,034) from the showcase page sources and data files, and reports any that
does not appear in docs/results.md, docs/decisions.md, docs/PLAN.md, the model card,
or the generated aggregate JSON (rounded to 1-3 decimals, or as a percentage).

Run from the repository root:  uv run python scripts/showcase/check_numbers.py
Exit code 1 if any number is unmatched; numbers that are definitions rather than
results (formula constants, illustrative examples) go in ALLOW with a reason.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "showcase" / "src"
RECORD = [
    ROOT / "docs" / "results.md",
    ROOT / "docs" / "decisions.md",
    ROOT / "docs" / "PLAN.md",
    ROOT / "docs" / "phase2-scope.md",
    ROOT / "docs" / "model-cards" / "issue-triage-modernbert.md",
    ROOT / "docs" / "ner_annotation_guide.md",
    ROOT / "docs" / "mcp.md",
    ROOT / "docs" / "deploy.md",
    ROOT / "docs" / "oracle-server.md",
    ROOT / "docs" / "test-repo-setup.md",
    ROOT / "AGENTS.md",
]
GENERATED = SITE / "data" / "generated"

# Numbers that are not results: constants of a definition or illustration.
ALLOW = {
    "0.5",  # decision threshold / formula constant
    "1.0",  # formula constant (gradient clip, scale)
    "0.0",
    "4.3",  # made-up version string in the illustrative issue (TriageHero)
    "24.04",  # example OS version string (Ubuntu 24.04) in the NER entity table
    "2.0",
    "1.5",  # BM25 k1 typical value in a formula explanation
    "0.75",  # BM25 b typical value in a formula explanation
}

NUM = re.compile(r"(?<![\w.#/])[-+−]?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+)(?![\d])")
STRIP = [
    re.compile(r"^import .*$", re.M),  # MDX imports
    re.compile(r"<CodeExcerpt[^>]*/>", re.S),  # excerpts are read from the repo itself
    re.compile(r"\b[0-9a-f]{7,64}\b"),  # hashes and run IDs
    re.compile(r"#[0-9a-fA-F]{3,8}\b"),  # colours
    re.compile(r"\d{4}-\d{2}(-\d{2})?"),  # dates
]


def corpus() -> tuple[str, set[str]]:
    text = "\n".join(p.read_text(encoding="utf-8") for p in RECORD if p.exists())
    text = text.replace("−", "-")
    nums: set[str] = set()
    for path in GENERATED.glob("*.json"):
        collect(json.loads(path.read_text(encoding="utf-8")), nums)
    return text, nums


def collect(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            collect(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        v = float(obj)
        for d in (1, 2, 3):
            out.add(f"{v:.{d}f}")
            out.add(f"{v * 100:.{d}f}")
        out.add(f"{int(round(v)):,}")


def site_files() -> list[Path]:
    files = list((SITE / "pages").rglob("*.mdx")) + list((SITE / "pages").rglob("*.astro"))
    files += [p for p in (SITE / "data").glob("*.ts")]
    files += list((SITE / "components" / "diagrams").glob("*.astro"))
    return sorted(files)


def numbers_in(text: str) -> list[str]:
    # drop <style> and <script> blocks (CSS / layout numbers)
    text = re.sub(r"<style[\s\S]*?</style>", "", text)
    text = re.sub(r"<script[\s\S]*?</script>", "", text)
    for rx in STRIP:
        text = rx.sub(" ", text)
    return [m.group(1) for m in NUM.finditer(text)]


def main() -> int:
    record, generated = corpus()
    unmatched: dict[str, list[str]] = {}
    total = 0
    for path in site_files():
        diagram = "diagrams" in path.parts
        for n in numbers_in(path.read_text(encoding="utf-8")):
            if diagram and ("," in n or float(n) >= 1000):
                continue  # SVG geometry and time-axis coordinates, not results
            total += 1
            plain = n.replace(",", "")
            if n in ALLOW or n in record or plain in record or n in generated or plain in generated:
                continue
            unmatched.setdefault(n, []).append(path.relative_to(ROOT).as_posix())
    print(f"checked {total} numbers in {len(site_files())} files; unmatched: {len(unmatched)}")
    for n, where in sorted(unmatched.items()):
        print(f"  {n:>10}  {', '.join(sorted(set(where)))}")
    return 1 if unmatched else 0


if __name__ == "__main__":
    sys.exit(main())
