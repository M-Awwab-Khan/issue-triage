"""Phase 6.4 tests: rule D2 (write safety). A fake GitHub behind httpx.MockTransport records every
request, so "zero write calls" is a fact about the recorded list, not an assumption."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest

from triage.service import runners
from triage.service.github_read import RateLimited
from triage.service.github_write import (
    MARKER,
    GitHubWriter,
    WriteRefused,
    render_comment,
    safe_span,
)

OWNER = "me"
REPO = "me/triage-sandbox"
TOKEN = "fake-token-for-tests"  # noqa: S105


class FakeGitHub:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self.labels: dict[str, set[str]] = {}  # repo -> label names that exist
        self.issue_labels: dict[tuple[str, int], list[str]] = {}
        self.comments: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.next_id = 1000
        self.fail_non_get = False
        self.status_override: int | None = None

    @property
    def writes(self) -> list[tuple[str, str]]:
        return [r for r in self.requests if r[0] != "GET"]

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append((req.method, req.url.path))
        if self.fail_non_get and req.method != "GET":
            raise AssertionError(f"unexpected write {req.method} {req.url.path}")
        if self.status_override:
            return httpx.Response(self.status_override, headers={"retry-after": "7"})
        path = req.url.path
        body = json.loads(req.content) if req.content else {}
        m = re.fullmatch(r"/repos/([^/]+/[^/]+)/labels/(.+)", path)
        if m and req.method == "GET":
            name = httpx.URL(f"http://x/{m.group(2)}").path[1:]
            from urllib.parse import unquote

            ok = unquote(name) in self.labels.get(m.group(1), set())
            return httpx.Response(200 if ok else 404, json={})
        m = re.fullmatch(r"/repos/([^/]+/[^/]+)/labels", path)
        if m and req.method == "POST":
            self.labels.setdefault(m.group(1), set()).add(body["name"])
            return httpx.Response(201, json={})
        m = re.fullmatch(r"/repos/([^/]+/[^/]+)/issues/(\d+)/labels", path)
        if m and req.method == "POST":
            key = (m.group(1), int(m.group(2)))
            have = self.issue_labels.setdefault(key, [])
            have += [x for x in body["labels"] if x not in have]
            return httpx.Response(200, json=[{"name": x} for x in have])
        m = re.fullmatch(r"/repos/([^/]+/[^/]+)/issues/(\d+)/comments", path)
        if m:
            key = (m.group(1), int(m.group(2)))
            rows = self.comments.setdefault(key, [])
            if req.method == "GET":
                return httpx.Response(200, json=rows)
            self.next_id += 1
            rows.append({"id": self.next_id, "body": body["body"]})
            return httpx.Response(201, json=rows[-1])
        m = re.fullmatch(r"/repos/([^/]+/[^/]+)/issues/comments/(\d+)", path)
        if m and req.method == "PATCH":
            for rows in self.comments.values():
                for row in rows:
                    if row["id"] == int(m.group(2)):
                        row["body"] = body["body"]
                        return httpx.Response(200, json=row)
        return httpx.Response(404, json={})


def writer(gh: FakeGitHub, allowed: frozenset[str] = frozenset({REPO}), owner: str = OWNER) -> Any:
    client = httpx.Client(transport=httpx.MockTransport(gh))
    return GitHubWriter(owner, allowed, TOKEN, client=client)


def result(suggested: list[str] | None = None) -> dict[str, Any]:
    sug = ["topic:rendering", "topic:3d"] if suggested is None else suggested
    return {
        "areas": [
            {"label": "topic:rendering", "score": 0.91},
            {"label": "topic:3d", "score": 0.62},
            {"label": "topic:physics", "score": 0.21},
        ],
        "areas_suggested": sug,
        "type": {"label": "bug", "scores": {}, "note": "weak"},
        "flags": {"regression": {"score": 0.8, "on": True}, "crash": {"score": 0.1, "on": False}},
        "fields": [{"label": "version", "text": "4.3 @alice `x` <b>", "rule": "r"}],
        "similar": [{"issue_number": 123, "similarity": 0.83}],
    }


# ---- refusals: no request at all ---------------------------------------------------------------


def test_a_write_to_godot_is_refused_with_zero_requests() -> None:
    gh = FakeGitHub()
    w = writer(gh)
    with pytest.raises(WriteRefused):
        w.apply("godotengine/godot", 1, result())
    with pytest.raises(WriteRefused):
        w.apply_labels("godotengine/godot", 1, ["topic:2d"])
    with pytest.raises(WriteRefused):
        w.upsert_comment("godotengine/godot", 1, MARKER)
    assert gh.requests == [] and w.refused == 3


def test_an_allowlisted_repository_with_the_wrong_owner_is_refused() -> None:
    gh = FakeGitHub()
    w = writer(gh, allowed=frozenset({"godotengine/godot", REPO}))  # misconfigured allowlist
    with pytest.raises(WriteRefused):
        w.apply("godotengine/godot", 1, result())
    assert gh.requests == []


def test_a_repository_of_the_owner_that_is_not_allowlisted_is_refused() -> None:
    gh = FakeGitHub()
    with pytest.raises(WriteRefused):
        writer(gh).apply("me/other-repo", 1, result())
    assert gh.requests == []


def test_malformed_repository_names_are_refused() -> None:
    gh = FakeGitHub()
    w = writer(gh)
    for bad in ["me", "me/", "me/a/b", "/me/triage-sandbox", ""]:
        with pytest.raises(WriteRefused):
            w.apply(bad, 1, result())
    assert gh.requests == []


def test_the_send_path_cannot_leave_the_allowed_repository() -> None:
    gh = FakeGitHub()
    w = writer(gh)
    with pytest.raises(WriteRefused):
        w._send("POST", REPO, "/repos/godotengine/godot/issues/1/comments", json={})
    with pytest.raises(WriteRefused):
        w._send("POST", REPO, f"/repos/{REPO}/../../godotengine/godot/issues", json={})
    assert gh.requests == []


def test_owner_and_token_are_required() -> None:
    with pytest.raises(ValueError):
        GitHubWriter("", frozenset({REPO}), TOKEN)
    with pytest.raises(ValueError):
        GitHubWriter(OWNER, frozenset({REPO}), "")


def test_the_owner_comparison_ignores_case() -> None:
    gh = FakeGitHub()
    w = writer(gh, allowed=frozenset({"Me/Triage-Sandbox"}), owner="ME")
    assert w.apply("me/triage-sandbox", 1, result())["comment"] == "created"


# ---- what is written ---------------------------------------------------------------------------


def test_labels_are_exactly_the_suggested_areas_and_missing_ones_are_created() -> None:
    gh = FakeGitHub()
    gh.labels[REPO] = {"topic:3d"}  # one exists already
    out = writer(gh).apply(REPO, 5, result())
    assert out["labels"] == ["topic:rendering", "topic:3d"]
    assert gh.issue_labels[(REPO, 5)] == ["topic:rendering", "topic:3d"]
    assert gh.labels[REPO] == {"topic:3d", "topic:rendering"}
    # nothing but the allowed repository was touched, and no label was removed or the type applied
    assert all(p.startswith(f"/repos/{REPO}/") for _, p in gh.requests)
    assert not any(m == "DELETE" for m, _ in gh.requests)
    assert "bug" not in gh.issue_labels[(REPO, 5)]


def test_no_suggested_area_means_no_label_call_but_still_one_comment() -> None:
    gh = FakeGitHub()
    out = writer(gh).apply(REPO, 6, result([]))
    assert out["labels"] == [] and (REPO, 6) not in gh.issue_labels
    assert "no label was applied" in gh.comments[(REPO, 6)][0]["body"]


def test_a_rerun_updates_the_comment_instead_of_adding_another() -> None:
    gh = FakeGitHub()
    w = writer(gh)
    gh.comments[(REPO, 7)] = [{"id": 1, "body": "a human comment"}]
    assert w.apply(REPO, 7, result())["comment"] == "created"
    assert w.apply(REPO, 7, result(["topic:physics"]))["comment"] == "updated"
    rows = gh.comments[(REPO, 7)]
    assert len(rows) == 2 and rows[0]["body"] == "a human comment"  # the human's is untouched
    assert sum(MARKER in r["body"] for r in rows) == 1 and "topic:physics" in rows[1]["body"]
    assert gh.issue_labels[(REPO, 7)].count("topic:3d") == 1  # labels are not duplicated


def test_the_comment_has_no_live_mention_or_html_and_similar_refs_do_not_autolink() -> None:
    text = render_comment(result())
    assert "@alice" not in text and "@​alice" in text
    assert "<b>" not in text and "`x`" not in text.replace("`x `", "")  # backticks stripped
    # a bare owner/repo#N would leave a backlink on a Godot issue; it must sit in a code span
    assert re.search(r"(?<!`)godotengine/godot#\d+", text) is None
    assert "`godotengine/godot#123`" in text
    assert "Type guess (weak, not applied): `bug`" in text and "`regression`" in text
    assert safe_span("a\nb`c<d>") == "a b c d"


def test_a_rate_limit_response_raises_rate_limited() -> None:
    gh = FakeGitHub()
    gh.status_override = 403
    with pytest.raises(RateLimited) as e:
        writer(gh).apply(REPO, 1, result())
    assert e.value.wait_s == 7.0


# ---- shadow mode and the worker hook -----------------------------------------------------------


def test_the_hook_is_off_without_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("GITHUB_WRITE_REPOS", "GITHUB_OWNER", "GITHUB_WRITE_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    assert runners.make_hook() is None
    monkeypatch.setenv("GITHUB_WRITE_REPOS", REPO)
    monkeypatch.setenv("GITHUB_OWNER", OWNER)
    assert runners.make_hook() is None  # token still missing: all three are needed


def test_the_hook_writes_to_the_test_repo_and_never_to_other_repositories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = FakeGitHub()
    gh.fail_non_get = False
    made: list[Any] = []

    def factory(owner: str, repos: frozenset[str], token: str) -> Any:
        w = writer(gh, repos, owner)
        made.append(w)
        return w

    monkeypatch.setattr(runners, "GitHubWriter", factory)
    monkeypatch.setenv("GITHUB_WRITE_REPOS", REPO)
    monkeypatch.setenv("GITHUB_OWNER", OWNER)
    monkeypatch.setenv("GITHUB_WRITE_TOKEN", TOKEN)
    hook = runners.make_hook()
    assert hook is not None
    hook("godotengine/godot", 99, result())  # a shadow repository: stored elsewhere, no write
    assert gh.requests == []
    hook(REPO, 3, result())
    assert gh.writes and all(p.startswith(f"/repos/{REPO}/") for _, p in gh.requests)
    assert made[0].refused == 0  # the hook skipped Godot before the guard had to refuse it


def test_shadow_mode_makes_no_github_write_at_all() -> None:
    """A worker with no hook, reading through a transport that fails on any non-GET."""
    from triage.service.github_read import GitHubReader, Issue

    gh = FakeGitHub()
    gh.fail_non_get = True
    reader = GitHubReader("x", client=httpx.Client(transport=httpx.MockTransport(gh)))
    # the reader has no write method to call; a GET passes through the same fake
    assert not any(
        n.startswith(("post", "patch", "put", "delete", "apply"))
        for n in dir(reader)
        if not n.startswith("_")
    )
    assert reader.get_issue(REPO, 1) is None and isinstance(Issue, type)
    assert gh.writes == []
