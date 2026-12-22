"""Entry points: `python -m triage.service.runners worker|poller` (environment-only config).

REDIS_URL, DATABASE_URL            required
GITHUB_TOKEN                       read-only token (without one the rate limit is far lower)
WATCH_REPOS                        comma-separated owner/name list (poller)
POLL_SECONDS                       default 15
POLL_BACKFILL                      newest issues to triage on a repository's first poll, default 0
GITHUB_WRITE_REPOS, GITHUB_OWNER,  the worker writes (labels + one comment) only when all three are
GITHUB_WRITE_TOKEN                 set, only to those repositories, which the owner must own
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

import psycopg
import redis
from dotenv import load_dotenv

from triage.service import logs, obs, store, tracing
from triage.service.core import TriageEngine
from triage.service.github_read import GitHubReader
from triage.service.github_write import GitHubWriter
from triage.service.poller import Poller
from triage.service.queue import JobQueue
from triage.service.worker import OnResult, Worker


def _env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"{name} must be set")
    return value


def make_hook() -> OnResult | None:
    """The writer hook, or None (pure shadow mode) unless the owner configured writes. Results for
    repositories outside the allowlist (Godot) are stored and never written back."""
    names = os.environ.get("GITHUB_WRITE_REPOS", "").split(",")
    repos = frozenset(r.strip() for r in names if r.strip())
    owner, token = os.environ.get("GITHUB_OWNER", ""), os.environ.get("GITHUB_WRITE_TOKEN", "")
    if not (repos and owner and token):
        logging.getLogger("triage.worker").info("shadow mode: no GitHub writes configured")
        return None
    writer = GitHubWriter(owner, repos, token)

    def hook(repo: str, number: int, result: dict[str, Any]) -> None:
        if repo.lower() in writer.allowed:
            writer.apply(repo, number, result)

    return hook


def main(argv: list[str]) -> int:
    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO)
    if len(argv) != 1 or argv[0] not in ("worker", "poller"):
        print("usage: python -m triage.service.runners worker|poller", file=sys.stderr)
        return 2
    queue = JobQueue(redis.Redis.from_url(_env("REDIS_URL")))
    # the write token is scoped to the test repository (Issues read and write), so it also reads it
    write_repos = [r.strip() for r in os.environ.get("GITHUB_WRITE_REPOS", "").split(",")]
    write_token = os.environ.get("GITHUB_WRITE_TOKEN", "")
    own = {r: write_token for r in write_repos if r and write_token}
    reader = GitHubReader(os.environ.get("GITHUB_TOKEN") or None, repo_tokens=own)
    if argv[0] == "poller":
        repos = [r.strip() for r in _env("WATCH_REPOS").split(",") if r.strip()]
        logs.setup("triage-poller")
        tracing.setup("triage-poller")
        tracing.instrument_libraries()
        pm = obs.PollerMetrics(repos)
        obs.serve(pm.registry, int(os.environ.get("POLLER_METRICS_PORT", "9102")))
        poller = Poller(reader, queue, repos, int(os.environ.get("POLL_BACKFILL", "0")), metrics=pm)
        poller.run(float(os.environ.get("POLL_SECONDS", "15")))
        return 0
    url = _env("DATABASE_URL")
    with psycopg.connect(url) as conn:
        store.ensure_schema(conn)
    logs.setup("triage-worker")
    tracing.setup("triage-worker")
    tracing.instrument_libraries()
    hook = make_hook()
    wm = obs.WorkerMetrics(queue.depth)
    obs.serve(wm.registry, int(os.environ.get("WORKER_METRICS_PORT", "9101")))
    Worker(
        queue,
        reader,
        TriageEngine.from_real(),
        lambda: psycopg.connect(url),
        on_result=hook,
        metrics=wm,
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
