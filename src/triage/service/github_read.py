"""Phase 6.3: read-only GitHub access for the poller and the worker.

Only GET requests exist in this class; the write path is a different class (6.4) with its own
guard. Rate limits: requests are authenticated when a token is set, listings use `If-None-Match`
(a 304 is not charged against the primary limit), a low `x-ratelimit-remaining` or a 403/429 with
`Retry-After` / `x-ratelimit-reset` makes the caller wait instead of hammering.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger("triage.github")

API = "https://api.github.com"


class RateLimited(Exception):
    def __init__(self, wait_s: float) -> None:
        super().__init__(f"rate limited, wait {wait_s:.0f}s")
        self.wait_s = wait_s


@dataclass(frozen=True)
class Issue:
    repo: str
    number: int
    title: str
    body: str
    created_at: str
    updated_at: str
    state: str
    author_type: str = ""  # "User", "Bot"; empty when unknown


class GitHubReader:
    def __init__(
        self,
        token: str | None = None,
        client: httpx.Client | None = None,
        base_url: str = API,
        min_remaining: int = 20,
        repo_tokens: dict[str, str] | None = None,
    ) -> None:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.client = client or httpx.Client(headers=headers, timeout=20.0)
        self.base_url = base_url.rstrip("/")
        self.min_remaining = min_remaining
        # a token for one repository (a private test repository the default token cannot see)
        self.repo_tokens = {k.lower(): v for k, v in (repo_tokens or {}).items()}

    def _get(self, path: str, params: dict[str, Any] | None, etag: str | None) -> httpx.Response:
        headers = {"If-None-Match": etag} if etag else {}
        parts = path.split("/")
        own = self.repo_tokens.get("/".join(parts[2:4]).lower()) if len(parts) > 3 else None
        if own:
            headers["Authorization"] = f"Bearer {own}"
        resp = self.client.get(f"{self.base_url}{path}", params=params, headers=headers)
        if resp.status_code in (403, 429):
            raise RateLimited(self._wait(resp))
        if resp.status_code >= 500:
            raise RateLimited(30.0)
        remaining = resp.headers.get("x-ratelimit-remaining")
        if remaining is not None and int(remaining) < self.min_remaining:
            log.warning("GitHub rate limit low: %s remaining", remaining)
        return resp

    @staticmethod
    def _wait(resp: httpx.Response) -> float:
        if "retry-after" in resp.headers:
            return float(resp.headers["retry-after"])
        reset = resp.headers.get("x-ratelimit-reset")
        if reset:
            return max(1.0, float(reset) - time.time())
        return 60.0

    def list_new_issues(
        self, repo: str, etag: str | None = None, per_page: int = 30
    ) -> tuple[list[Issue], str | None, bool]:
        """Newest issues first (pull requests removed). Returns (issues, etag, changed); a 304
        gives ([], the same etag, False)."""
        resp = self._get(
            f"/repos/{repo}/issues",
            {"state": "open", "sort": "created", "direction": "desc", "per_page": per_page},
            etag,
        )
        if resp.status_code == 304:
            return [], etag, False
        resp.raise_for_status()
        issues = [to_issue(repo, d) for d in resp.json() if "pull_request" not in d]
        return issues, resp.headers.get("etag"), True

    def issue_events(self, repo: str, number: int, max_pages: int = 10) -> list[dict[str, Any]]:
        """All events of an issue (label changes among them), oldest first; read-only."""
        events: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            resp = self._get(
                f"/repos/{repo}/issues/{number}/events", {"per_page": 100, "page": page}, None
            )
            resp.raise_for_status()
            batch = resp.json()
            events += batch
            if len(batch) < 100:
                break
        return events

    def issues_created_between(
        self, repo: str, start: str, end: str, max_pages: int = 200
    ) -> list[Issue]:
        """Issues (no pull requests) created in [start, end), newest first. The list endpoint
        returns pull requests too, so a busy repository takes many pages."""
        out: list[Issue] = []
        for page in range(1, max_pages + 1):
            resp = self._get(
                f"/repos/{repo}/issues",
                {
                    "state": "all",
                    "sort": "created",
                    "direction": "desc",
                    "per_page": 100,
                    "page": page,
                },
                None,
            )
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            for d in batch:
                created = str(d["created_at"])
                if created >= end or "pull_request" in d:
                    continue
                if created < start:
                    return out
                out.append(to_issue(repo, d))
        return out

    def get_issue(self, repo: str, number: int) -> Issue | None:
        """The issue, or None for a pull request, a deleted issue or one that is not found."""
        resp = self._get(f"/repos/{repo}/issues/{number}", None, None)
        if resp.status_code in (404, 410):
            return None
        resp.raise_for_status()
        data = resp.json()
        return None if "pull_request" in data else to_issue(repo, data)


def to_issue(repo: str, d: dict[str, Any]) -> Issue:
    return Issue(
        repo=repo,
        number=int(d["number"]),
        title=str(d.get("title") or ""),
        body=str(d.get("body") or ""),
        created_at=str(d["created_at"]),
        updated_at=str(d["updated_at"]),
        state=str(d.get("state") or ""),
        author_type=str((d.get("user") or {}).get("type") or ""),
    )
