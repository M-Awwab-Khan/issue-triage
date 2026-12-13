"""Authenticated GitHub GraphQL client with rate-limit handling.

The token is read from the GITHUB_TOKEN environment variable (or .env) and is
never logged. Only reads are performed: this client has no write methods.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx
from dotenv import load_dotenv

GRAPHQL_URL = "https://api.github.com/graphql"
MAX_RETRIES = 5


class GitHubError(RuntimeError):
    """Raised when the API returns an error we cannot recover from."""


def _retry_delay(resp: httpx.Response, attempt: int, now: float) -> float | None:
    """Seconds to wait before retrying, or None if the response is not retryable.

    Honors Retry-After, then X-RateLimit-Reset when the quota is exhausted,
    and falls back to exponential backoff for 5xx responses.
    """
    if resp.status_code in (403, 429):
        retry_after = resp.headers.get("retry-after")
        if retry_after is not None:
            return float(retry_after) + 1
        if resp.headers.get("x-ratelimit-remaining") == "0":
            reset = float(resp.headers.get("x-ratelimit-reset", now + 60))
            return max(reset - now, 0) + 1
        return 2.0**attempt  # secondary limit without headers
    if resp.status_code >= 500:
        return 2.0**attempt
    return None


class GitHubClient:
    def __init__(
        self,
        token: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        load_dotenv()
        token = token or os.environ.get("GITHUB_TOKEN")
        if not token:
            raise GitHubError("GITHUB_TOKEN is not set (see .env.example)")
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {token}", "User-Agent": "issue-triage-research"},
            timeout=30,
            transport=transport,
        )
        self._sleep = sleep
        self._clock = clock

    def graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        for attempt in range(MAX_RETRIES):
            resp = self._client.post(GRAPHQL_URL, json={"query": query, "variables": variables})
            delay = _retry_delay(resp, attempt, self._clock())
            if delay is not None:
                self._sleep(delay)
                continue
            resp.raise_for_status()
            body = resp.json()
            if "errors" in body and not body.get("data"):
                raise GitHubError(str(body["errors"])[:500])
            data: dict[str, Any] = body["data"]
            return data
        raise GitHubError(f"gave up after {MAX_RETRIES} attempts")

    def close(self) -> None:
        self._client.close()
