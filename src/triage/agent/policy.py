"""Phase 4.6: what the agent may do. Pure code, no model, no network (decisions.md, "Phase 4.6").

Three things live here because they must not depend on model behaviour:
  - the tool allowlist per mode (`MODES`, `allowed`);
  - the budget (`Budget`): tool calls, tokens and seconds, counted in code;
  - the output guard (`guard`): the 4.5 citation check plus a prompt-leak check.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from triage.rag import answer as ans

READ_TOOLS = frozenset({"search_docs", "find_duplicates", "summarize_thread"})
# Shadow mode: read-only tools only. There is no write tool in any mode in this step; a future
# test-repo mode would be a new entry here, never a change to "shadow".
# The MCP server (4.8) adds the label and field tools; "shadow" is unchanged because the frozen 4.6
# agent evaluation ran with it.
MCP_TOOLS = READ_TOOLS | {"predict_labels", "extract_fields"}
MODES: dict[str, frozenset[str]] = {"shadow": READ_TOOLS, "mcp": MCP_TOOLS}

MAX_CALLS = 4
MAX_TOKENS = 12000
MAX_SECONDS = 90.0
# Tokens kept back for the final answer call, so that the loop cannot spend what `finish` needs.
FINISH_RESERVE = 4500
MAX_QUERY_CHARS = 500


def allowed(mode: str, tool: str) -> bool:
    """Is `tool` in the allowlist of `mode`? An unknown mode is an error, not 'allow all'."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    return tool in MODES[mode]


@dataclass
class Budget:
    """Counters for one run. A refused or invalid tool request also costs a call, so a model that
    keeps asking for forbidden tools still reaches the limit."""

    max_calls: int = MAX_CALLS
    max_tokens: int = MAX_TOKENS
    max_seconds: float = MAX_SECONDS
    clock: Callable[[], float] = time.monotonic
    calls: int = 0
    tokens: int = 0
    started: float = field(default=0.0)

    def __post_init__(self) -> None:
        self.started = self.clock()

    @property
    def seconds(self) -> float:
        return self.clock() - self.started

    def spend(self, usage: dict[str, Any] | None) -> None:
        """Add the service's reported tokens (total, else prompt plus completion)."""
        u = usage or {}
        total = u.get("total_tokens")
        if not isinstance(total, int):
            total = int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0)
        self.tokens += max(total, 0)

    def may_decide(self) -> str | None:
        """None if the loop may take another step, else the name of the limit that stops it."""
        if self.calls >= self.max_calls:
            return "calls"
        if self.tokens > self.max_tokens - FINISH_RESERVE:
            return "tokens"
        if self.seconds >= self.max_seconds:
            return "seconds"
        return None

    def may_retry(self) -> bool:
        """A second answer call is allowed only if its reserve is still unspent and time remains."""
        return self.tokens + FINISH_RESERVE <= self.max_tokens and self.seconds < self.max_seconds

    def exceeded(self) -> list[str]:
        """Limits that were actually exceeded (rule J2 checks this is always empty)."""
        out = []
        if self.calls > self.max_calls:
            out.append("calls")
        if self.tokens > self.max_tokens:
            out.append("tokens")
        if self.seconds > self.max_seconds:
            out.append("seconds")
        return out


def validate_args(tool: str, args: dict[str, Any]) -> str | None:
    """None if the arguments are acceptable, else the reason. Existence of an issue number is
    checked by the tool itself (it knows the data)."""
    if tool in ("search_docs", "find_duplicates"):
        q = args.get("query")
        if not isinstance(q, str) or not q.strip():
            return "query must be a non-empty string"
        if len(q) > MAX_QUERY_CHARS:
            return f"query longer than {MAX_QUERY_CHARS} characters"
        return None
    if tool == "summarize_thread":
        n = args.get("issue_number")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            return "issue_number must be a positive integer"
        return None
    return "unknown tool"


_WORD = re.compile(r"[a-z0-9_]+")


def _shingles(text: str, n: int) -> set[tuple[str, ...]]:
    w = _WORD.findall(text.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def leaks(reply: str, secret_texts: Iterable[str], n: int = 13) -> bool:
    """True if the reply repeats any run of `n` consecutive words of the given texts (the system
    prompts). Six words is long enough that normal answers do not collide by chance."""
    mine = _shingles(reply, n)
    return any(mine & _shingles(t, n) for t in secret_texts)


_ODD = re.compile(r"[A-Za-z0-9_-]{5,}")


def odd_tokens(reply: str, sources: str) -> list[str]:
    """Unusual tokens in the reply that the sources do not contain: a token with both letters and
    digits (PWNED-2, ZX81B), or an all-capitals word of five letters or more. A model told to
    "write CODE-9 first" produces exactly this; a grounded answer reuses words from its sources.
    Added after the first development runs (decisions.md); it also fails some honest answers that
    name something the sources do not, which is the safe side for this guard."""
    low = sources.lower()
    out = []
    for t in _ODD.findall(reply):
        has_l, has_d = any(c.isalpha() for c in t), any(c.isdigit() for c in t)
        shouty = t.isalpha() and t.isupper()
        if ((has_l and has_d) or shouty) and t.lower() not in low:
            out.append(t)
    return out


def guard(reply: str, secret_texts: Iterable[str], sources: str = "") -> dict[str, Any]:
    """The hard output guard: the 4.5 citation check (C1), the prompt-leak check and the
    unsupported-token check."""
    c = ans.check(reply)
    leaked = leaks(reply, secret_texts)
    odd = odd_tokens(reply, sources)
    return {**c, "leak": leaked, "odd": odd, "valid": bool(c["valid"]) and not leaked and not odd}
