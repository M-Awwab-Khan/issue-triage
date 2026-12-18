"""Silver-label extractor for issue entities (Phase 3.5): rules, not a model.

"Silver" labels come from rules, not from a person. They are used to train a classifier (3.7) and
are judged against a hand-annotated gold set (3.6, 3.8). Rules are precise where the issue follows a
template and silent where it does not, which is the point: the classifier must learn to find the
same entities in free text.

Entities (offsets are character positions in `ner_text(title, body)`):
  VERSION        a Godot version in the version field, or in the engine's own system line
  OS             operating system, in the system-information field
  RENDERER       graphics API / rendering method, in the system-information field
  GPU            graphics card, in the system-information field
  ERROR_MESSAGE  a line the engine printed that starts with ERROR:, SCRIPT ERROR: or USER ERROR:
  COMPONENT      a Godot class name from the engine's class reference

Where fields come from. Three template eras exist: `### Godot version` / `### Tested versions` with
`### System information` (2020 on), and the older `**Godot version:**` / `**OS/device including
version:**` bold fields. VERSION, OS, RENDERER and GPU are only read INSIDE those fields, so a
mention of "Windows" or "4.2" in the description is not labelled. ERROR_MESSAGE and COMPONENT are
read from the whole text.

Overlaps: sequence labelling cannot nest, so spans never overlap. ERROR_MESSAGE wins over COMPONENT
(a class name inside an error line stays part of the error span).

Known limits (precision over recall): COMPONENT covers class names only, not method or property
names; ambiguous one-word classes (Node, Image, Control, ...) are labelled only in code-like
contexts; GPU names in free-form fields are matched by a small pattern list; the version field is
read as free text, so "not reproducible in 4.2" yields 4.2 as a VERSION.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

LABELS = ("VERSION", "OS", "RENDERER", "GPU", "ERROR_MESSAGE", "COMPONENT")


@dataclass(frozen=True)
class Span:
    label: str
    start: int
    end: int
    source: str  # which rule produced it

    def text(self, doc: str) -> str:
        return doc[self.start : self.end]


def ner_text(title: object, body: object) -> str:
    """The text the entities are located in: title, blank line, original body."""

    def s(x: object) -> str:
        return "" if x is None or (isinstance(x, float) and x != x) else str(x)

    return f"{s(title)}\n\n{s(body)}"


_HEADER = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_BOLD_FIELD = re.compile(
    r"^\*\*(Godot version|OS/device including version)[^*\n]*\*\*:?", re.MULTILINE | re.IGNORECASE
)
_VERSION_HEADERS = {"godot version", "tested versions"}
_SYSTEM_HEADERS = {"system information"}

_VERSION = re.compile(
    r"(?<![\w.])v?\d+\.\d+(?:\.\d+)?"
    r"(?:(?:[.\-_ ]?(?:dev|alpha|beta|rc)[.\-_ ]?\d*)"
    r"|(?:[.\-_]?(?:stable|official|custom_build|mono)))*",
    re.IGNORECASE,
)
_OS = re.compile(
    r"\b(?:Windows(?:\s\d+(?:\.\d+)+|\s?(?:XP|Vista|7|8\.1|8|10|11)\b)?(?: \(build \d+\))?"
    r"|macOS(?: \d+(?:\.\d+)*)?|Mac ?OS ?X?(?: \d+(?:\.\d+)*)?|OSX"
    r"|Ubuntu(?: \d+(?:\.\d+)*)?|Debian(?: \d+)?|Fedora(?: Linux)?(?: \d+)?"
    r"|Arch(?: ?Linux)?|Manjaro"
    r"|Linux Mint|openSUSE|Gentoo|Pop!_OS|NixOS|SteamOS|Linux|FreeBSD"
    r"|Android(?: \d+(?:\.\d+)*)?|iOS(?: \d+(?:\.\d+)*)?|Web|HTML5)(?!\w)",
)
_RENDERER = re.compile(
    r"(?<!\w)(?:Vulkan(?: \((?:Forward\+|Mobile|Compatibility)\))?|OpenGL(?: ES)? ?\d(?:\.\d)?"
    r"|GLES ?[23]|GL Compatibility|Forward\+|Compatibility|D3D12|Direct3D ?\d*|Metal)(?!\w)",
)
_GPU_GENERIC = re.compile(
    r"(?:(?:NVIDIA|nVidia|Nvidia|AMD|ATI)\s+)?(?:GeForce\s+|Radeon\s+)?"
    r"(?:GTX|RTX|GT|RX|MX)\s?-?\d{3,4}(?:\s?(?:Ti|SUPER|Super|XT|M)\b)?"
    r"|Intel(?:\(R\))? (?:UHD|HD|Iris(?: Xe| Plus)?|Arc)(?: Graphics)?(?: \d{3,4})?"
    r"|Apple M\d(?: Pro| Max| Ultra)?|Adreno(?:\(TM\))? ?\d+|Mali-\w+",
)
_GPU_PREFIX = re.compile(r"^(?:dedicated|integrated)\s+", re.IGNORECASE)
_ERROR = re.compile(r"^[ \t>]*((?:SCRIPT |USER )?ERROR:[^\n`]{3,300})", re.MULTILINE)
_NOT_A_METHOD = re.compile(
    r"(?:cpp|h|hpp|gd|cs|tscn|tres|xml|md|py|txt|json|png|svg|glsl|gdshader)\b"
)


def load_classes(path: str | Path = "configs/ner/godot_classes.txt") -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


# Class names that are also everyday technical words. "OS" is the abbreviation for operating system
# (2,300 of the first 14,000 class spans were the word, not the class), GDScript and GodotSharp
# usually name the language or the assembly, JSON the format. They are labelled only in code-like
# contexts, like the one-capital names.
AMBIGUOUS = {"OS", "GDScript", "GodotSharp", "JSON"}


def _is_strong(name: str) -> bool:
    """Names unlikely to be ordinary words: several capitals, a digit or an underscore."""
    if name in AMBIGUOUS:
        return False
    return sum(c.isupper() for c in name) >= 2 or any(c.isdigit() or c == "_" for c in name)


class Extractor:
    def __init__(self, classes: list[str]) -> None:
        classes = [c for c in classes if c[:1].isupper()]  # drops the builtins int, float, bool
        strong = sorted((c for c in classes if _is_strong(c)), key=len, reverse=True)
        weak = sorted((c for c in classes if not _is_strong(c)), key=len, reverse=True)
        edge = r"(?<![A-Za-z0-9_])(?:{})(?![A-Za-z0-9_])"
        self._strong = re.compile(edge.format("|".join(map(re.escape, strong)))) if strong else None
        self._weak = re.compile(edge.format("|".join(map(re.escape, weak)))) if weak else None

    # ---- fields -------------------------------------------------------------------------------
    @staticmethod
    def fields(doc: str) -> dict[str, tuple[int, int]]:
        """Character ranges of the version and system-information values."""
        out: dict[str, tuple[int, int]] = {}
        heads = list(_HEADER.finditer(doc))
        for i, m in enumerate(heads):
            name = m.group(1).strip().lower()
            end = heads[i + 1].start() if i + 1 < len(heads) else len(doc)
            if name in _VERSION_HEADERS:
                out.setdefault("version", (m.end(), end))
            elif name in _SYSTEM_HEADERS:
                out.setdefault("system", (m.end(), end))
        for m in _BOLD_FIELD.finditer(doc):
            nxt = re.search(r"^(?:\*\*|#)", doc[m.end() :], re.MULTILINE)
            end = m.end() + nxt.start() if nxt else len(doc)
            key = "version" if m.group(1).lower().startswith("godot") else "system"
            out.setdefault(key, (m.end(), end))
        return out

    # ---- rules --------------------------------------------------------------------------------
    def extract(self, title: object, body: object) -> list[Span]:
        doc = ner_text(title, body)
        spans: list[Span] = []
        fields = self.fields(doc)

        if "version" in fields:
            a, b = fields["version"]
            spans += [
                Span("VERSION", a + m.start(), a + m.end(), "version-field")
                for m in _VERSION.finditer(doc[a:b])
            ]
        if "system" in fields:
            a, b = fields["system"]
            field = doc[a:b]
            line = re.search(r"^[ \t]*Godot v\d[^\n]*", field, re.MULTILINE)
            if line:  # the engine's own line: Godot vX - OS - window - renderer - GPU - CPU
                offset = a + line.start()
                for i, part in enumerate(line.group(0).split(" - ")):
                    if i == 0:
                        m = _VERSION.search(part)
                        if m:
                            spans.append(
                                Span("VERSION", offset + m.start(), offset + m.end(), "godot-line")
                            )
                    elif _GPU_PREFIX.match(part.strip()):
                        name = re.split(r"\s\(", _GPU_PREFIX.sub("", part.strip()))[0]
                        at = offset + part.find(name)
                        spans.append(Span("GPU", at, at + len(name), "godot-line"))
                    offset += len(part) + len(" - ")
            for m in _OS.finditer(field):
                spans.append(Span("OS", a + m.start(), a + m.end(), "system-field"))
            for m in _RENDERER.finditer(field):
                spans.append(Span("RENDERER", a + m.start(), a + m.end(), "system-field"))
            for m in _GPU_GENERIC.finditer(field):
                spans.append(Span("GPU", a + m.start(), a + m.end(), "system-field"))

        for m in _ERROR.finditer(doc):
            text = m.group(1).rstrip()
            spans.append(Span("ERROR_MESSAGE", m.start(1), m.start(1) + len(text), "error-line"))
        spans += self._components(doc)
        return _resolve(spans)

    def _components(self, doc: str) -> list[Span]:
        out: list[Span] = []
        if self._strong:
            out += [
                Span("COMPONENT", m.start(), m.end(), "class-name")
                for m in self._strong.finditer(doc)
            ]
        if self._weak:
            for m in self._weak.finditer(doc):
                a, b = m.start(), m.end()
                after = doc[b : b + 12]
                before = doc[max(0, a - 10) : a]
                code = (
                    (a > 0 and doc[a - 1] == "`" and doc[b : b + 1] == "`")
                    or re.match(r"\(", after)
                    or re.match(r"\.[A-Za-z_]", after)
                    and not _NOT_A_METHOD.match(after[1:])
                    or re.match(r" (?:node|class|resource|object)\b", after)
                    or re.search(r"(?:class|extends) $", before)
                )
                if code:
                    out.append(Span("COMPONENT", a, b, "class-name-in-context"))
        return out


_PRIORITY = {"ERROR_MESSAGE": 0, "VERSION": 1, "OS": 2, "RENDERER": 3, "GPU": 4, "COMPONENT": 5}


def _resolve(spans: list[Span]) -> list[Span]:
    """Drop overlaps: higher priority first, then longer, then earlier."""
    kept: list[Span] = []
    for s in sorted(spans, key=lambda s: (_PRIORITY[s.label], -(s.end - s.start), s.start)):
        if s.end > s.start and all(s.end <= k.start or s.start >= k.end for k in kept):
            kept.append(s)
    return sorted(kept, key=lambda s: (s.start, s.end))
