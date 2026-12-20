"""Phase 4.1: turn the Godot documentation (RST files) into citable chunks.

Each chunk is one heading section (long ones are split at paragraph breaks) and carries what a
citation needs: the file, the heading path, a URL on docs.godotengine.org and the text. The text is
public documentation, not issue text, but it is still treated as data by the agent (4.5).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BASE_URL = "https://docs.godotengine.org/en/latest/"
MAX_CHARS = 1800  # about 450 tokens: small enough for one claim, big enough to keep context
MIN_CHARS = 120  # shorter sections (a heading and one line) are merged into the next one
UNDERLINE = re.compile(r"^([=\-~^\"'`#*+<>_.:])\1{2,}\s*$")
LABEL = re.compile(r"^\.\. _([^:]+):\s*$")
SKIP_TOP = {"img", "_static", "_templates", "_extensions", "_tools", "_styleguides"}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    path: str  # relative to the docs root, forward slashes
    kind: str  # "manual" or "class" (the class reference is generated from the engine source)
    headings: list[str]
    url: str
    text: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def slug(title: str) -> str:
    """Sphinx anchor for a heading: lower case, runs of non-alphanumerics become '-'."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def split_sections(rst: str) -> list[tuple[list[str], str]]:
    """Split RST text into (heading path, body) sections.

    A heading is a text line followed by an underline of one repeated punctuation character that is
    at least as long as the text (an optional matching overline is skipped). The nesting level of a
    style is the order in which the styles first appear in the file, as in docutils.
    """
    lines = rst.splitlines()
    styles: list[str] = []
    path: list[str] = []
    out: list[tuple[list[str], list[str]]] = [([], [])]
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        m = UNDERLINE.match(nxt)
        is_heading = bool(
            line.strip()
            and not UNDERLINE.match(line)
            and not line.startswith((" ", ".."))
            and m
            and len(nxt.rstrip()) >= len(line.rstrip())
        )
        if is_heading and m:
            style = m.group(1)
            if style not in styles:
                styles.append(style)
            level = styles.index(style)
            path = [*path[:level], line.strip()]
            out.append((list(path), []))
            i += 2
            continue
        out[-1][1].append(line)
        i += 1
    return [(p, "\n".join(b).strip()) for p, b in out]


def clean(body: str) -> str:
    """Drop what is useless as retrieval text: labels, images, figures, toctrees, role markup."""
    keep: list[str] = []
    skip_indent = -1
    for line in body.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if skip_indent >= 0:
            if stripped and indent <= skip_indent:
                skip_indent = -1
            else:
                continue
        if (
            LABEL.match(stripped)
            or stripped.startswith(".. rst-class::")
            or UNDERLINE.match(stripped)  # a bare "----" rule between class members
        ):
            continue
        if re.match(r"\.\. (figure|image|toctree|only|youtube|raw|include|table)::", stripped):
            skip_indent = indent
            continue
        keep.append(line)
    text = "\n".join(keep)
    text = re.sub(r":ref:`([^`<]*)<[^`>]*>`", r"\1", text)  # :ref:`Text<label>` -> Text
    text = re.sub(r":[a-z]+:`~?([^`<]*?)(?:\s*<[^`>]*>)?`", r"\1", text)  # other roles
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pack(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Split at paragraph breaks into pieces of at most `limit` characters. A paragraph longer
    than `limit` (a code block) is split at line breaks; a single line is never cut."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        if len(para) <= limit:
            units.append(para)
            continue
        cur = ""
        for line in para.split("\n"):
            if cur and len(cur) + len(line) + 1 > limit:
                units.append(cur)
                cur = line
            else:
                cur = f"{cur}\n{line}" if cur else line
        if cur:
            units.append(cur)
    pieces: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + len(u) + 2 > limit:
            pieces.append(cur)
            cur = u
        else:
            cur = f"{cur}\n\n{u}" if cur else u
    if cur:
        pieces.append(cur)
    return pieces


def chunk_file(root: Path, file: Path) -> list[Chunk]:
    rel = file.relative_to(root).as_posix()
    kind = "class" if rel.startswith("classes/") else "manual"
    sections = split_sections(file.read_text(encoding="utf-8"))
    page = BASE_URL + rel.removesuffix(".rst") + ".html"
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    carry = ""  # a short section waiting to be merged into the next one
    for headings, body in sections:
        text = clean(body)
        if not headings and not text:
            continue
        title = " > ".join(headings)
        if carry:
            text = f"{carry}\n\n{text}".strip()
            carry = ""
        if len(text) < MIN_CHARS and not (kind == "class" and not headings):
            carry = f"{headings[-1]}\n{text}".strip() if headings else text
            continue
        anchor = f"#{slug(headings[-1])}" if len(headings) > 1 else ""
        for k, piece in enumerate(pack(text)):
            cid = f"{rel}::{slug(title) or 'top'}::{k}"
            seen[cid] = seen.get(cid, 0) + 1
            if seen[cid] > 1:  # the same heading twice on one page: keep ids unique for citations
                cid = f"{cid}~{seen[cid]}"
            body_text = f"{title}\n\n{piece}" if title else piece
            chunks.append(Chunk(cid, rel, kind, headings, page + anchor, body_text))
    if carry and chunks:  # trailing short section: attach to the last chunk of the page
        last = chunks[-1]
        chunks[-1] = Chunk(
            last.chunk_id, last.path, last.kind, last.headings, last.url, f"{last.text}\n\n{carry}"
        )
    return chunks


def build_corpus(root: Path) -> list[Chunk]:
    out: list[Chunk] = []
    for file in sorted(root.rglob("*.rst")):
        if file.relative_to(root).parts[0] in SKIP_TOP:
            continue
        out.extend(chunk_file(root, file))
    return out
