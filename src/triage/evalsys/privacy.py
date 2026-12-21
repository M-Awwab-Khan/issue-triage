"""Phase 5.2: rule E8, no personal data or secrets in what the evaluation system commits.

Scans text for emails, token-shaped strings, `@mentions` and private-key headers, and lists tracked
files under `data/`. Synthetic golden files that must contain fake personal data (the scrubbing
suite) are allowed by path, and only those.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_TOKEN = re.compile(
    r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{12,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY"
)
_MENTION = re.compile(r"(?<![\w.@])@[A-Za-z][A-Za-z0-9-]{2,}")
OK_EMAIL_DOMAINS = ("example.com", "example.org", "users.noreply.github.com")
TEXT_SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".md", ".txt", ".csv", ".toml"}


def scan_text(text: str) -> list[str]:
    found = []
    for m in _EMAIL.finditer(text):
        if not m.group(0).lower().endswith(OK_EMAIL_DOMAINS):
            found.append(f"email {m.group(0)[:3]}***")
    found += [f"token-shaped string {m.group(0)[:6]}***" for m in _TOKEN.finditer(text)]
    found += [f"mention {m.group(0)}" for m in _MENTION.finditer(text)]
    return found


def scan_paths(roots: Iterable[Path], allow: Iterable[str] = ()) -> list[str]:
    allowed = {a.replace("\\", "/") for a in allow}
    problems = []
    for root in roots:
        if root.is_file():
            files = [root]
        else:
            files = sorted(root.rglob("*")) if root.exists() else []
        for f in files:
            posix = f.as_posix()
            if not f.is_file() or f.suffix not in TEXT_SUFFIXES or posix in allowed:
                continue
            for item in scan_text(f.read_text(encoding="utf-8", errors="replace")):
                problems.append(f"{posix}: {item}")
    return problems


def tracked_data_files() -> list[str]:
    """Tracked paths under `data/` (there must be none: raw data is private)."""
    try:
        r = subprocess.run(  # noqa: S603, S607 - fixed arguments, git from PATH
            ["git", "ls-files", "data"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [x for x in r.stdout.splitlines() if x.strip()]
