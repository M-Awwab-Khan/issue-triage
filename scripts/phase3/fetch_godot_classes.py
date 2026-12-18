"""Phase 3.5: the public list of Godot class names, from the engine's own documentation files.

Usage: python scripts/phase3/fetch_godot_classes.py

Reads (GET only, never writes) the file tree of godotengine/godot at two pinned release tags and
keeps the names of the class reference files (`doc/classes/<Name>.xml` and the `doc_classes`
folders of modules and platforms). Two tags because the issues span Godot 1 to 4: the latest 4.x
release and the last 3.x release (3.6, which still has classes such as Spatial and
KinematicBody2D that were renamed in 4). Writes configs/ner/godot_classes.txt with the tags and
commit SHAs in the header, so the list can be regenerated and audited. Public data, committed (configs/, not data/).
Uses the authenticated `gh` CLI (token from the environment, never printed).
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import date
from pathlib import Path

REPO = "godotengine/godot"
TAGS = ["4.8-stable", "3.6-stable"]
PATTERN = re.compile(
    r"^(?:doc/classes|(?:modules|platform)/[^/]+/doc_classes)/([A-Za-z0-9_]+)\.xml$"
)


def gh(path: str) -> dict:
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True)  # noqa: S603, S607
    return json.loads(out.stdout)


def main() -> None:
    names: dict[str, set[str]] = {}
    header = [
        f"# Godot class names from the class reference of {REPO}",
        f"# fetched {date.today()}",
    ]
    for tag in TAGS:
        ref = gh(f"repos/{REPO}/git/ref/tags/{tag}")["object"]
        if ref["type"] == "tag":  # annotated tag: resolve to the commit
            ref = gh(f"repos/{REPO}/git/tags/{ref['sha']}")["object"]
        commit = ref["sha"]
        tree = gh(f"repos/{REPO}/git/trees/{commit}?recursive=1")
        if tree.get("truncated"):
            raise SystemExit(f"{tag}: the file tree was truncated, the list would be incomplete")
        found = {m.group(1) for e in tree["tree"] if (m := PATTERN.match(e["path"]))}
        for n in found:
            names.setdefault(n, set()).add(tag)
        header.append(f"# {tag} = commit {commit}: {len(found)} classes")
    out = Path("configs/ner/godot_classes.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join([*header, *sorted(names)]) + "\n", encoding="utf-8")
    print("\n".join(header[2:]), f"\nunion: {len(names)} classes -> {out}")


if __name__ == "__main__":
    main()
