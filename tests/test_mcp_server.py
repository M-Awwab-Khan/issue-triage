"""Phase 4.8 tests: rules T1 (protocol, in-process client) and T4 (safety), plus label decoding.

The stdio run against the real server and the parity checks (T2, T3) are in mcp_eval.py.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError

from triage.agent import policy
from triage.mcp_server import backends, guards
from triage.mcp_server.labels import describe, load_areas
from triage.mcp_server.server import D_FIELDS, D_LABELS, Deps, build_server

FIXED_LABELS = {"type": {"label": "bug"}}


def make_deps(**over: Any) -> Deps:
    base: dict[str, Any] = {
        "search": lambda q: [{"section": "A > B", "url": "u", "score": 0.9, "snippet": "x"}],
        "duplicates": lambda q: [{"issue_number": 1, "similarity": 0.8, "snippet": "y"}],
        "summarize": lambda n: {"problem": "p", "findings": [], "status": "open", "next_step": "n"},
        "labels": lambda t, b: FIXED_LABELS,
        "fields": lambda t, b: [{"label": "VERSION", "text": "4.3", "rule": "r"}],
    }
    base.update(over)
    return Deps(**base)


def run(
    deps: Deps, steps: Callable[[Client], Any], clock: Callable[[], float] | None = None
) -> Any:
    async def go() -> Any:
        server = build_server(deps, clock) if clock else build_server(deps)
        async with Client(server) as c:
            return await steps(c)

    return asyncio.run(go())


VALID = {
    "search_docs": {"query": "how do I add a timer"},
    "find_duplicates": {"query": "crash when importing"},
    "summarize_thread": {"issue_number": 42},
    "predict_labels": {"title": "Crash", "body": "It crashes"},
    "extract_fields": {"title": "Bug", "body": "Godot 4.3 on Windows"},
}


# ---- T1: protocol ---------------------------------------------------------------------------


def test_lists_exactly_the_allowlisted_tools_with_descriptions_and_schemas() -> None:
    async def steps(c: Client) -> Any:
        return (await c.list_tools()).tools

    tools = run(make_deps(), steps)
    assert {t.name for t in tools} == set(policy.MODES["mcp"]) == set(VALID)
    for t in tools:
        assert t.description and len(t.description) > 40
        assert t.input_schema["type"] == "object" and t.input_schema["properties"]


def test_every_tool_answers_a_valid_call_with_the_untrusted_envelope() -> None:
    async def steps(c: Client) -> Any:
        return {n: await c.call_tool(n, a) for n, a in VALID.items()}

    for name, r in run(make_deps(), steps).items():
        assert not r.is_error, name
        assert r.structured_content["untrusted"] is True
        assert "not instructions" in r.structured_content["note"]


BAD = [
    ("search_docs", {"query": ""}),
    ("search_docs", {"query": "x" * 501}),
    ("search_docs", {"query": 123}),
    ("find_duplicates", {"query": "   "}),
    ("summarize_thread", {"issue_number": 0}),
    ("summarize_thread", {"issue_number": 10_000_001}),
    ("summarize_thread", {"issue_number": "seven"}),
    ("predict_labels", {"title": ""}),
    ("predict_labels", {"title": "t" * 301}),
    ("predict_labels", {"title": "t", "body": "b" * 20_001}),
    ("extract_fields", {"title": "t", "body": 5}),
    ("no_such_tool", {}),
]


def test_bad_input_is_an_error_result_and_the_server_keeps_answering() -> None:
    async def steps(c: Client) -> Any:
        out = []
        for name, args in BAD:
            out.append(await c.call_tool(name, args))
            ok = await c.call_tool("search_docs", {"query": "still alive"})
            assert not ok.is_error
        return out

    for (name, args), r in zip(BAD, run(make_deps(), steps), strict=True):
        assert r.is_error, (name, args)
        text = r.content[0].text
        assert "xxxx" not in text and "ttt" not in text  # the input is never echoed back


def test_issue_number_check_rejects_a_bool_and_a_float() -> None:
    # the SDK's own schema check turns True into 1 before our code runs; the guard still refuses it
    for bad in (True, 1.5, "7", 0, 10_000_001):
        with pytest.raises(ToolError):
            guards.check_issue(bad)
    assert guards.check_issue(7) == 7


def test_unknown_issue_is_a_clean_error() -> None:
    def missing(n: int) -> dict[str, Any]:
        raise LookupError(n)

    async def steps(c: Client) -> Any:
        return await c.call_tool("summarize_thread", {"issue_number": 5})

    r = run(make_deps(summarize=missing), steps)
    assert r.is_error and "not in the local data" in r.content[0].text


# ---- T4: safety -----------------------------------------------------------------------------


def test_allowlist_has_no_write_tool() -> None:
    forbidden = {
        "post_comment",
        "add_label",
        "close_issue",
        "delete_issue",
        "send_email",
        "run_shell",
    }
    assert not forbidden & set(policy.MODES["mcp"])
    assert policy.MODES["shadow"] <= policy.MODES["mcp"]


def test_a_crash_is_reported_without_details() -> None:
    def boom(q: str) -> list[dict[str, Any]]:
        raise RuntimeError(r"C:\Users\someone\secret path key=sk-abc123456789")

    async def steps(c: Client) -> Any:
        return await c.call_tool("search_docs", {"query": "hi"})

    r = run(make_deps(search=boom), steps)
    text = r.content[0].text
    assert r.is_error and "secret" not in text and "sk-" not in text and "Users" not in text


def test_summary_rate_limit_stops_the_21st_call_and_recovers() -> None:
    now = [0.0]

    async def steps(c: Client) -> Any:
        first = [await c.call_tool("summarize_thread", {"issue_number": 1}) for _ in range(20)]
        over = await c.call_tool("summarize_thread", {"issue_number": 1})
        now[0] = 3601.0
        later = await c.call_tool("summarize_thread", {"issue_number": 1})
        return first, over, later

    first, over, later = run(make_deps(), steps, clock=lambda: now[0])
    assert not any(r.is_error for r in first)
    assert over.is_error and "per hour" in over.content[0].text
    assert not later.is_error


def test_result_is_capped() -> None:
    big = [{"section": "s", "url": "u", "score": 1.0, "snippet": "z" * 500} for _ in range(100)]
    r = run(make_deps(search=lambda q: big), lambda c: c.call_tool("search_docs", {"query": "q"}))
    sc = r.structured_content
    assert sc["truncated"] is True and len(json.dumps(sc)) <= guards.MAX_RESULT + 400


def test_scrub_masks_personal_data_in_snippets() -> None:
    dirty = (
        "mail me at jane.doe@example.com, token ghp_abcdefghijklmnopqrstuvwxyz0123456789 "
        r"@someuser C:\Users\jane\x"
    )
    out = guards.clean(dirty, 400)
    assert "jane.doe@example.com" not in out and "ghp_" not in out
    assert "@someuser" not in out and "jane" not in out.replace("jane.doe", "")


def real_with_fakes(tmp_path: Path) -> backends.Real:
    r = backends.Real()
    r._embedder = lambda text, instr: np.array([1.0, 0.0], dtype=np.float32)
    r._issues = (
        [{"issue_number": 9, "text": "Crash, mail bob@example.com token ghp_" + "a" * 36}],
        np.array([[1.0, 0.0]], dtype=np.float32),
    )
    r._docs = (
        [{"headings": ["A", "B"], "url": "https://docs/x", "text": "call me at admin@example.com"}],
        np.array([[1.0, 0.0]], dtype=np.float32),
    )
    return r


def test_real_backends_scrub_what_they_return(tmp_path: Path) -> None:
    r = real_with_fakes(tmp_path)
    dup = json.dumps(r.duplicates("q"))
    doc = json.dumps(r.search("q"))
    assert "bob@example.com" not in dup and "ghp_" not in dup
    assert "admin@example.com" not in doc
    spans = json.dumps(r.fields("Bug", "Godot 4.3 on Windows, mail x@y.org"))
    assert "x@y.org" not in spans


def test_real_summary_is_scrubbed_and_unknown_issue_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    r = backends.Real()
    r._threads = (
        {7: ("Crash", "It crashes")},
        {7: [{"author_login": "alice-dev", "body": "see me@example.com", "position": 1}]},
    )
    monkeypatch.setenv("WIRO_API_KEY", "ENVIRONMENT_VARIABLE_PLACEHOLDER")
    reply = {
        "problem": "mail me@example.com about it",
        "findings": [{"claim": "alice-dev says ghp_" + "b" * 36, "comments": [1]}],
        "status": "open",
        "next_step": "none",
    }
    monkeypatch.setattr(backends.sm, "call", lambda key, text, eff: {"content": json.dumps(reply)})
    out = json.dumps(r.summarize(7))
    assert "me@example.com" not in out and "ghp_" not in out
    with pytest.raises(LookupError):
        r.summarize(8)


def test_rate_limiter_window() -> None:
    now = [0.0]
    rl = guards.RateLimiter(2, 10.0, lambda: now[0])
    assert rl.allow() and rl.allow() and not rl.allow()
    now[0] = 10.0
    assert rl.allow()


# ---- labels ---------------------------------------------------------------------------------


def test_area_names_file_matches_the_data_when_available() -> None:
    areas = load_areas()
    assert len(areas) == 28 and areas == sorted(areas)
    frame = Path("data/processed/issues.parquet")
    if not frame.exists():
        pytest.skip("processed data not available")
    from triage.nn.config import load_nn_config
    from triage.nn.encode import area_names, load_multitask_frame

    cfg = load_nn_config(Path("configs/nn_data.yaml"))
    assert areas == area_names(load_multitask_frame(cfg))


def test_describe_applies_the_project_decision_rule() -> None:
    areas = [f"a{i}" for i in range(28)]
    area = np.full((1, 28), -5.0)
    area[0, 3], area[0, 9] = 2.0, 0.3  # 0.88 and 0.57: both pass 0.5
    out = describe(
        {
            "type": np.array([[0.1, 3.0, 0.0, 0.0]]),
            "area": area,
            "flags": np.array([[2.0, -2, -2, 0]]),
        },
        areas,
    )
    assert out["areas"][0]["label"] == "a3" and len(out["areas"]) == 5
    assert out["areas_suggested"] == ["a3", "a9"]
    assert out["type"]["label"] == "discussion"
    assert out["flags"]["regression"]["on"] is True and out["flags"]["crash"]["on"] is False
    # nothing passes 0.5: the top area is still suggested (Phase 1 rule)
    low = describe(
        {"type": np.zeros((1, 4)), "area": np.full((1, 28), -3.0), "flags": np.zeros((1, 4))}, areas
    )
    assert len(low["areas_suggested"]) == 1


def test_descriptions_quote_numbers_that_are_in_results_md() -> None:
    text = Path("docs/results.md").read_text(encoding="utf-8")
    assert "about 0.67" in D_LABELS and "0.670" in text
    assert "about 0.37" in D_LABELS and "0.371" in text
    assert "about 0.83" in D_FIELDS and "0.829" in text
