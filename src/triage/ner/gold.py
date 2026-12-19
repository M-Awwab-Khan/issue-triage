"""Gold NER set (Phase 3.6): turning an annotator's quoted spans into offsets, and Label Studio I/O.

An annotator (a person, or here a model working from the written guide) lists each entity as the
exact text, its label and which occurrence it is. This module locates the text in the document,
checks that spans do not overlap, and converts to and from Label Studio's task format.

Offsets: Python counts code points, Label Studio (JavaScript) counts UTF-16 code units. They differ
for characters outside the Basic Multilingual Plane (emoji), which issues contain, so every
conversion goes through `to_utf16` / `from_utf16`.
"""

from __future__ import annotations

import re
from typing import Any

LABELS = ("VERSION", "OS", "RENDERER", "GPU", "ERROR_MESSAGE", "COMPONENT")


def normalize_text(doc: str) -> str:
    """Line endings to \\n, so that offsets agree between Python and the browser."""
    return doc.replace("\r\n", "\n").replace("\r", "\n")


def to_utf16(doc: str, i: int) -> int:
    return len(doc[:i].encode("utf-16-le")) // 2


def from_utf16(doc: str, u: int) -> int:
    n = 0
    for k, ch in enumerate(doc):
        if n >= u:
            return k
        n += 2 if ord(ch) > 0xFFFF else 1
    return len(doc)


def _occurrences(doc: str, text: str) -> list[int]:
    """Start of every occurrence of `text` that is not inside a longer word or number."""
    out = []
    for m in re.finditer(re.escape(text), doc):
        a, b = m.start(), m.end()
        left_ok = a == 0 or not (doc[a - 1].isalnum() and text[0].isalnum())
        right_ok = b == len(doc) or not (doc[b].isalnum() and text[-1].isalnum())
        if left_ok and right_ok:
            out.append(a)
    return out


def resolve_spans(doc: str, items: list[dict[str, Any]]) -> list[tuple[str, int, int]]:
    """items: {label, text, nth}, nth a 1-based int or "all". Returns sorted (label, start, end).

    Raises ValueError if a text is not found, a label is unknown, or two spans overlap.
    """
    spans: list[tuple[str, int, int]] = []
    for it in items:
        label, text, nth = it["label"], it["text"], it.get("nth", 1)
        if label not in LABELS:
            raise ValueError(f"unknown label {label!r}")
        if not text.strip():
            raise ValueError("empty span text")
        if text != text.strip():
            raise ValueError(f"span text has leading or trailing whitespace: {text!r}")
        occ = _occurrences(doc, text)
        if not occ:
            raise ValueError(f"not found: {text[:60]!r}")
        if nth == "all":
            chosen = occ
        else:
            if not isinstance(nth, int) or nth < 1 or nth > len(occ):
                raise ValueError(f"occurrence {nth} of {text[:60]!r} (found {len(occ)})")
            chosen = [occ[nth - 1]]
        spans += [(label, a, a + len(text)) for a in chosen]
    spans = sorted(set(spans), key=lambda s: (s[1], s[2]))
    for prev, cur in zip(spans, spans[1:], strict=False):
        if cur[1] < prev[2]:
            raise ValueError(
                f"overlap: {doc[prev[1] : prev[2]][:40]!r} / {doc[cur[1] : cur[2]][:40]!r}"
            )
    return spans


def to_label_studio(
    issue_number: int, doc: str, spans: list[tuple[str, int, int]], *, who: str
) -> dict[str, Any]:
    """A Label Studio task with the spans as an ANNOTATION (not a prediction), for review."""
    result = [
        {
            "id": f"s{k}",
            "from_name": "label",
            "to_name": "text",
            "type": "labels",
            "value": {
                "start": to_utf16(doc, a),
                "end": to_utf16(doc, b),
                "text": doc[a:b],
                "labels": [label],
            },
        }
        for k, (label, a, b) in enumerate(spans)
    ]
    return {
        "data": {"text": doc, "issue_number": issue_number},
        "annotations": [
            {"result": result, "completed_by": 1, "ground_truth": False, "lead_time": 0}
        ],
        "meta": {"annotator": who},
    }


def from_label_studio(task: dict[str, Any]) -> list[tuple[str, int, int]]:
    """Spans (label, start, end) in Python offsets from the first non-cancelled annotation."""
    doc = task["data"]["text"]
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return []
    out = []
    for r in anns[0]["result"]:
        if r.get("type") != "labels":
            continue
        v = r["value"]
        out.append((v["labels"][0], from_utf16(doc, v["start"]), from_utf16(doc, v["end"])))
    return sorted(out, key=lambda s: (s[1], s[2]))


VALUE_TYPES = frozenset(
    {
        "Vector2",
        "Vector3",
        "Vector2i",
        "Rect2",
        "Color",
        "Transform2D",
        "Transform3D",
        "Basis",
        "Quaternion",
        "AABB",
        "Plane",
        "String",
        "Array",
        "Dictionary",
        "Object",
        "Variant",
    }
)  # guide ruling: built-in value types are not COMPONENT


def drop_value_types(doc: str, spans: list[Any]) -> list[Any]:
    """Remove COMPONENT spans that name a built-in value type (annotators were inconsistent)."""
    return [s for s in spans if not (s[0] == "COMPONENT" and doc[s[1] : s[2]] in VALUE_TYPES)]
