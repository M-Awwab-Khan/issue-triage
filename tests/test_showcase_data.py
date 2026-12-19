"""The showcase site may only ship aggregate numbers, never issue text or personal data."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "showcase" / "src" / "data" / "generated"

_spec = importlib.util.spec_from_file_location(
    "export_aggregates", ROOT / "scripts" / "showcase" / "export_aggregates.py"
)
assert _spec and _spec.loader
export_aggregates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export_aggregates)
scan = export_aggregates.scan


def test_scan_accepts_aggregates() -> None:
    assert scan({"topic:editor": 10955, "ci": [0.1, 0.2], "run": "f-modernbert-s42"}) == []


@pytest.mark.parametrize(
    "bad",
    [
        {"login": "someone"},
        {"rows": [{"title": "Crash on start"}]},
        {"note": "contact me at a.person@example.com"},
        {"note": "thanks @maintainer-name"},
        {"note": "x" * 500},
    ],
)
def test_scan_rejects_personal_or_free_text(bad: object) -> None:
    assert scan(bad)


@pytest.mark.skipif(not GENERATED.exists(), reason="no generated showcase data")
def test_committed_generated_files_are_aggregate_only() -> None:
    files = [p for p in GENERATED.glob("*.json") if p.name != "manifest.json"]
    assert files, "generated folder exists but is empty"
    for path in files:
        assert scan(json.loads(path.read_text(encoding="utf-8"))) == [], path.name
