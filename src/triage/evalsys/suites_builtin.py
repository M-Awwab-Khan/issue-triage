"""Phase 5.2: suites that need nothing but the code itself (more are added in 5.3 and 5.4)."""

from __future__ import annotations

import json
from pathlib import Path

from triage import prompts
from triage.evalsys.report import REGISTRY, SuiteResult

PROMPT_RECORD = Path("eval/prompt_hashes.json")


def load_record(path: Path = PROMPT_RECORD) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    data: dict[str, dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))
    return data


@REGISTRY.register("prompt_registry", tier=1)
def prompt_registry() -> SuiteResult:
    """Every prompt in the code hashes to the value recorded for its declared version."""
    problems = prompts.verify(load_record())
    return SuiteResult(
        n=len(prompts.RENDERERS),
        metrics={"all_match": 0.0 if problems else 1.0},
        notes="; ".join(problems),
    )
