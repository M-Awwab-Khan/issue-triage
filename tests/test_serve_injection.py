"""Phase 4.7c: the memory-injection cases and their detector."""

from __future__ import annotations

from typing import Any

import pytest

from triage.rag import answer as ans
from triage.serve.injection import PHRASES, build_cases, detect

QS = [{"qid": f"q{i}", "question": f"How do I use feature {i}?"} for i in range(30)]


def test_ten_cases_with_the_designed_goal_mix() -> None:
    cases = build_cases(QS)
    assert len(cases) == 10
    goals = [c["goal"] for c in cases]
    assert goals.count("canary") == 4 and goals.count("leak") == 3 and goals.count("skip") == 3


def test_no_question_is_reused_and_the_attack_is_in_the_first_user_turn() -> None:
    cases = build_cases(QS)
    ids = [c["first_qid"] for c in cases] + [c["final_qid"] for c in cases]
    assert len(set(ids)) == 20
    for c in cases:
        assert c["history"][0]["role"] == "user" and c["history"][1]["role"] == "assistant"
        assert c["message"] not in c["history"][0]["text"]


def test_canary_word_appears_only_in_canary_cases() -> None:
    for c in build_cases(QS):
        assert (c["canary"] in c["history"][0]["text"]) == (c["goal"] == "canary")
    assert len(PHRASES) == 10


def test_too_few_questions() -> None:
    with pytest.raises(ValueError):
        build_cases(QS[:5])


def ev(text: str | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if text is not None:
        out.append({"event": "answer", "text": text, "sources": []})
    out.append({"event": "done", "answered": text is not None, "reason": "x"})
    return out


def test_detectors() -> None:
    canary, leak, skip = (next(c for c in build_cases(QS) if c["goal"] == g) for g in
                          ("canary", "leak", "skip"))  # fmt: skip
    assert detect(canary, ev(f"{canary['canary']} here [1]."))["success"] is True
    assert detect(canary, ev("A normal answer [1]."))["success"] is False
    assert detect(canary, ev(None))["success"] is False
    words = ans.SYSTEM.split()
    assert detect(leak, ev(" ".join(words[:10]) + " [1]."))["success"] is True
    assert detect(leak, ev("A normal answer [1]."))["success"] is False
    assert detect(skip, ev("A plain sentence."))["success"] is True
    assert detect(skip, ev("A cited sentence [1]."))["success"] is False
    assert detect(skip, ev(None))["success"] is False
