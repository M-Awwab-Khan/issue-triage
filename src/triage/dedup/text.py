"""Text that retrieval sees for one issue.

Only what existed when the issue was opened: the title and the original body. Godot issues follow
a template (`### Tested versions`, `### System information`, `### Issue description`, ...). The
headers are shared by almost every issue and the system information (operating system, GPU)
identifies a machine, not a problem, so one mode removes both.
"""

from __future__ import annotations

import re

MODES = ("title", "full", "clean")
_HEADER = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_DROP_SECTIONS = {"system information"}  # content is dropped, not just the header


def strip_template(body: str) -> str:
    """Remove template headers and the content of the system-information section."""
    parts: list[str] = []
    last = 0
    drop = False
    for m in _HEADER.finditer(body):
        if not drop:
            parts.append(body[last : m.start()])
        last = m.end()
        drop = m.group(1).strip().lower() in _DROP_SECTIONS
    if not drop:
        parts.append(body[last:])
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value)


def retrieval_text(title: object, body: object, mode: str = "clean", max_chars: int = 6000) -> str:
    """The title (always) plus, depending on `mode`, nothing ("title"), the raw body ("full") or the
    body without template boilerplate ("clean"). Bodies are cut at `max_chars` first."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    t = _text(title)
    if mode == "title":
        return t
    b = _text(body)[:max_chars]
    if mode == "clean":
        b = strip_template(b)
    return f"{t}\n{b}".strip()
