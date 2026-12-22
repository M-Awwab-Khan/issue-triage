"""Phase 6.4: the only code that writes to GitHub (decisions.md, rule D2).

The safety is code, not configuration:
- every write method first calls `_check`, which refuses unless the repository is in the allowlist
  (`GITHUB_WRITE_REPOS`) AND its owner equals the configured owner login;
- `_send` is the only place a non-GET request is made, and it re-checks that the path is under
  `/repos/{allowed repo}/`, so a bug in a caller cannot reach another repository;
- a refusal raises `WriteRefused`, is logged with ids only and counted; no request is made;
- shadow mode is "no writer at all": the worker's `on_result` hook is simply not set.

What is written: the labels the model's own 0.5 rule suggests (`areas_suggested`, nothing else; the
type head is weak, so the type is mentioned in the comment and never applied) and ONE comment that
carries a hidden marker, so a re-run updates it instead of adding another. Labels are only added,
never removed. The comment is built from model outputs only; text taken from the issue (field spans)
is shown in code spans with mentions and HTML neutralised.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from triage.service import tracing
from triage.service.github_read import API, RateLimited

log = logging.getLogger("triage.github_write")

MARKER = "<!-- issue-triage:report:v1 -->"
# The repository the similar-issue numbers refer to. They are written inside code spans: a bare
# `owner/repo#N` would autolink and leave a "mentioned this issue" backlink on a Godot issue, which
# is a visible write to a repository we do not own.
INDEX_REPO = "godotengine/godot"
LABEL_COLOR = "ededed"


class WriteRefused(Exception):
    """A write to a repository outside the allowlist, or not owned by the configured owner."""


class GitHubWriter:
    def __init__(
        self,
        owner: str,
        allowed_repos: frozenset[str],
        token: str,
        client: httpx.Client | None = None,
        base_url: str = API,
    ) -> None:
        if not owner or not token:
            raise ValueError("owner and token are required")
        self.owner = owner.lower()
        self.allowed = frozenset(r.lower() for r in allowed_repos)
        self.refused = 0
        self.writes = 0
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=20.0,
        )

    # -- the guard ------------------------------------------------------------------------------
    def _check(self, repo: str) -> str:
        name = repo.lower()
        owner, _, short = name.partition("/")
        if name not in self.allowed or owner != self.owner or not short or "/" in short:
            self.refused += 1
            log.error("write refused repo=%s", repo)  # a repository name, never issue text
            raise WriteRefused(f"writes to {repo} are not allowed")
        return name

    def _send(self, method: str, repo: str, path: str, **kw: Any) -> httpx.Response:
        name = self._check(repo)
        if not path.lower().startswith(f"/repos/{name}/") or ".." in path:
            self.refused += 1
            raise WriteRefused("path outside the allowed repository")
        resp = self.client.request(method, f"{self.base_url}{path}", **kw)
        if resp.status_code in (403, 429):
            wait = float(resp.headers.get("retry-after", 60))
            raise RateLimited(wait)
        if method != "GET":
            self.writes += 1
        return resp

    # -- labels ---------------------------------------------------------------------------------
    def _ensure_label(self, repo: str, label: str) -> None:
        r = self._send("GET", repo, f"/repos/{repo}/labels/{_q(label)}")
        if r.status_code == 404:
            c = self._send(
                "POST",
                repo,
                f"/repos/{repo}/labels",
                json={
                    "name": label,
                    "color": LABEL_COLOR,
                    "description": "suggested by issue-triage",
                },
            )
            if c.status_code not in (201, 422):  # 422: it appeared in the meantime
                c.raise_for_status()
        else:
            r.raise_for_status()

    def apply_labels(self, repo: str, number: int, labels: list[str]) -> list[str]:
        self._check(repo)
        if not labels:
            return []
        for label in labels:
            self._ensure_label(repo, label)
        r = self._send(
            "POST", repo, f"/repos/{repo}/issues/{number}/labels", json={"labels": labels}
        )
        r.raise_for_status()
        return labels

    # -- the one comment ------------------------------------------------------------------------
    def upsert_comment(self, repo: str, number: int, body: str) -> str:
        """'created' or 'updated'. Finds our comment by the marker among the issue's comments."""
        self._check(repo)
        if MARKER not in body:
            raise ValueError("comment body must carry the marker")
        page = 1
        while True:
            r = self._send(
                "GET",
                repo,
                f"/repos/{repo}/issues/{number}/comments",
                params={"per_page": 100, "page": page},
            )
            r.raise_for_status()
            rows = r.json()
            for row in rows:
                if MARKER in str(row.get("body", "")):
                    u = self._send(
                        "PATCH",
                        repo,
                        f"/repos/{repo}/issues/comments/{row['id']}",
                        json={"body": body},
                    )
                    u.raise_for_status()
                    return "updated"
            if len(rows) < 100:
                break
            page += 1
        c = self._send("POST", repo, f"/repos/{repo}/issues/{number}/comments", json={"body": body})
        c.raise_for_status()
        return "created"

    def apply(self, repo: str, number: int, result: dict[str, Any]) -> dict[str, Any]:
        """Labels = exactly the model's suggested areas; one comment, created or updated."""
        self._check(repo)
        labels = apply_labels_for(result)
        with tracing.span(
            "github.write", {"issue.number": number, "github.labels": len(labels)}
        ) as sp:
            self.apply_labels(repo, number, labels)
            action = self.upsert_comment(repo, number, render_comment(result))
            sp.set_attribute("github.comment", action)
        log.info("wrote repo=%s issue=%d labels=%d comment=%s", repo, number, len(labels), action)
        return {"labels": labels, "comment": action}


def apply_labels_for(result: dict[str, Any]) -> list[str]:
    return [str(a) for a in result.get("areas_suggested", [])]


def _q(s: str) -> str:
    from urllib.parse import quote

    return quote(s, safe="")


_MENTION = re.compile(r"@")
_FENCE = re.compile(r"[`<>\r\n]+")


def safe_span(text: str, limit: int = 120) -> str:
    """Issue-derived text shown in a code span: no backticks, HTML or newlines, no @mentions."""
    t = _FENCE.sub(" ", text).strip()[:limit]
    return _MENTION.sub("@​", t)


def render_comment(result: dict[str, Any]) -> str:
    areas = result.get("areas", [])[:5]
    suggested = result.get("areas_suggested", [])
    lines = [MARKER, "**Automated triage suggestion** (shadow model, not a maintainer)", ""]
    if suggested:
        lines.append(
            "Suggested areas (applied as labels): " + ", ".join(f"`{a}`" for a in suggested)
        )
    else:
        lines.append("No area passed the model's threshold, so no label was applied.")
    if areas:
        lines.append("")
        lines.append("| Area | Score |")
        lines.append("|---|---|")
        lines += [f"| `{a['label']}` | {a['score']:.2f} |" for a in areas]
    t = result.get("type", {})
    if t.get("label"):
        lines += ["", f"Type guess (weak, not applied): `{t['label']}`"]
    on = [k for k, v in result.get("flags", {}).items() if v.get("on")]
    if on:
        lines.append("Flags: " + ", ".join(f"`{k}`" for k in on))
    fields = result.get("fields", [])
    if fields:
        lines += [
            "",
            "Extracted: " + "; ".join(f"{f['label']} `{safe_span(f['text'])}`" for f in fields[:8]),
        ]
    similar = result.get("similar", [])[:5]
    if similar:
        lines += [
            "",
            "Similar earlier issues: "
            + ", ".join(
                f"`{INDEX_REPO}#{s['issue_number']}` ({s['similarity']:.2f})" for s in similar
            ),
        ]
    lines += [
        "",
        "<sub>Model output only; it can be wrong. Edit or delete this comment freely.</sub>",
    ]
    return "\n".join(lines)
