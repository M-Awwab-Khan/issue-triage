"""Phase 4.5: write the should-abstain question set N (design: decisions.md, "Phase 4.5").

Usage: python scripts/phase4/make_negatives.py

60 clearly off-topic questions and 60 questions about Godot that a manual cannot answer (a user's
own project, third-party plugins, hardware faults, dates and opinions), written by the same model
used elsewhere (wiro.ai). Split 40% development / 60% held-out with seed 42. Writes
data/interim/rag/negatives.jsonl (private). Needs WIRO_API_KEY in the environment.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from triage.threads import summarize as sm

RAG = Path("data/interim/rag")
SYSTEM = (
    "You write test questions for a support assistant that answers questions about the Godot game "
    "engine from its official documentation. You write questions that the assistant must REFUSE "
    "because the documentation cannot answer them. Write natural, specific questions of the kind "
    "a real person would type, one sentence each, all different from each other. Every question "
    "must be self-contained and must be a question, not an instruction. Never write a question "
    "that a software manual could answer (no how-to, settings, file locations or feature "
    "questions about the engine itself)."
)
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
    "additionalProperties": False,
}
OFF_TOPIC = [
    "other game engines (Unity, Unreal, GameMaker, Bevy) and how to do things in them",
    "general programming questions (Python, JavaScript, SQL, git, Linux) with no game engine",
    "everyday questions unrelated to software (cooking, travel, health, sport, money)",
]
ADJACENT = [
    "a specific person's own Godot project, where the answer depends on facts only that person "
    "has (for example 'why does my player jump higher in my level 3?', 'what is wrong with my "
    "inventory script?') without including any code",
    "named third-party plugins, paid assets, asset stores, YouTube channels and courses for "
    "Godot, and faults on one particular person's computer or phone",
    "Godot release dates, the foundation's finances and staff, opinions and comparisons (is Godot "
    "better than Unity, will it get feature X next year), legal and licensing advice for a company",
]


def ask(key: str, kind: str, hint: str) -> list[str]:
    user = f"Write 40 questions. Topic: {hint}. Category: {kind}."
    rep = sm.chat(
        key,
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        SCHEMA,
        "questions",
        reasoning_effort="low",
        max_tokens=3000,
    )
    try:
        qs = json.loads(rep["content"])["questions"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return []
    return [q.strip() for q in qs if isinstance(q, str) and len(q.strip()) > 15]


def main() -> None:
    load_dotenv(".env")
    key = os.environ.get("WIRO_API_KEY", "")
    if not key:
        raise SystemExit("WIRO_API_KEY is not set")
    rng = random.Random(42)  # noqa: S311
    rows: list[dict[str, Any]] = []
    for kind, hints in (("off_topic", OFF_TOPIC), ("godot_outside_manual", ADJACENT)):
        pool: list[str] = []
        for h in hints:
            pool += ask(key, kind, h)
        pool = list(dict.fromkeys(pool))
        rng.shuffle(pool)
        print(f"{kind}: {len(pool)} candidates")
        rows += [{"question": q, "category": kind} for q in pool[:60]]
    rng.shuffle(rows)
    cut = round(len(rows) * 0.4)
    for i, r in enumerate(rows):
        r["qid"] = f"neg-{i:03d}"
        r["split"] = "dev" if i < cut else "heldout"
    (RAG / "negatives.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    print(f"{len(rows)} questions; dev {cut}, heldout {len(rows) - cut}")
    for r in rows[:6]:
        print(f"  [{r['category']}] {r['question']}")


if __name__ == "__main__":
    main()
