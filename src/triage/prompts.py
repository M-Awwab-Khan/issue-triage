"""Phase 5.2: the prompts that are in code, each with a version and a hash (decisions.md, Phase 5).

A prompt is rendered with fixed dummy inputs and hashed (sha256 of the messages as JSON), so a
change to the system text OR to the template around the inputs changes the hash.
`eval/prompt_hashes.json` records the hash of every (name, version) ever released; it is
append-only:

  - the code's current prompt must hash to the recorded value for its declared version;
  - changing a prompt's text therefore requires declaring a new version in code and adding a new
    entry to the record (a reviewer sees both in the diff);
  - an existing entry may never change (`append_only` compares against the record on `main`).

Prompts stay in git; no prompt service is used.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

Messages = list[dict[str, str]]


def _answer() -> tuple[str, Messages]:
    from triage.rag import answer as ans

    chunk = {"headings": ["Section", "Part"], "text": "Example passage."}
    return ans.PROMPT_VERSION, ans.messages("Example question?", [chunk])


def _rewrite() -> tuple[str, Messages]:
    from triage.serve import pipeline as pl

    hist = [{"role": "user", "text": "first"}, {"role": "assistant", "text": "reply"}]
    return pl.REWRITE_PROMPT_VERSION, pl.rewrite_messages(hist, "follow-up?")


def _planner() -> tuple[str, Messages]:
    from triage.agent import graph

    return graph.AGENT_PROMPT_VERSION, graph.decide_messages("Example?", ["[1] obs"], "shadow")


def _summary() -> tuple[str, Messages]:
    from triage.threads import summarize as sm

    return sm.PROMPT_VERSION, sm.messages("[0] Reporter: example thread")


RENDERERS: dict[str, Callable[[], tuple[str, Messages]]] = {
    "answer": _answer,
    "rewrite": _rewrite,
    "planner": _planner,
    "summary": _summary,
}


def digest(messages: Messages) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()


def current() -> dict[str, dict[str, str]]:
    """{name: {"version", "sha256"}} for the prompts as they are in the code now."""
    out: dict[str, dict[str, str]] = {}
    for name, render in RENDERERS.items():
        version, msgs = render()
        out[name] = {"version": version, "sha256": digest(msgs)}
    return out


def verify(recorded: dict[str, dict[str, str]]) -> list[str]:
    """Problems between the code and the record ([] when the code matches it)."""
    problems = []
    for name, cur in current().items():
        known = recorded.get(name, {})
        want = known.get(cur["version"])
        if want is None:
            problems.append(f"{name} {cur['version']}: version is not in the record")
        elif want != cur["sha256"]:
            problems.append(
                f"{name} {cur['version']}: text changed without a new version "
                f"(record {want[:12]}, code {cur['sha256'][:12]})"
            )
    return problems


def append_only(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Problems if `new` (this branch's record) altered or dropped an entry of `old` (main's)."""
    problems = []
    for name, versions in old.items():
        for version, sha in versions.items():
            got = new.get(name, {}).get(version)
            if got is None:
                problems.append(f"{name} {version}: entry removed from the record")
            elif got != sha:
                problems.append(f"{name} {version}: recorded hash changed")
    return problems
