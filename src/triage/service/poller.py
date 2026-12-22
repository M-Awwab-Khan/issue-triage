"""Phase 6.3: the poller (decisions.md, rule D6).

Every `interval` seconds, for each watched repository: one conditional GET of the newest issues.
A 304 changes nothing and costs no primary rate limit. Issues newer than the repository's
watermark are enqueued once; the watermark is the newest `created_at` already seen, so the first
run does not triage the backlog (set `backfill` to take the newest N on purpose). Comments on old
issues change their `updated_at` but not their `created_at`, so they are never re-enqueued.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from triage.service import heartbeat, tracing
from triage.service.github_read import GitHubReader, RateLimited
from triage.service.obs import PollerMetrics
from triage.service.queue import JobQueue
from triage.service.webhook import dedupe_key, new_issue_job

log = logging.getLogger("triage.poller")


class Poller:
    def __init__(
        self,
        reader: GitHubReader,
        queue: JobQueue,
        repos: list[str],
        backfill: int = 0,
        metrics: PollerMetrics | None = None,
    ) -> None:
        self.metrics = metrics
        self.reader, self.queue, self.repos, self.backfill = reader, queue, repos, backfill
        self.etags: dict[str, str | None] = {}
        self.blocked_until = 0.0

    def _wm_key(self, repo: str) -> str:
        return f"{self.queue.stream}:watermark:{repo}"

    def poll_repo(self, repo: str) -> int:
        with tracing.suppressed():  # one trace per poll would be noise
            issues, etag, changed = self.reader.list_new_issues(repo, self.etags.get(repo))
        self.etags[repo] = etag
        if self.metrics is not None:
            self.metrics.last_poll.set_to_current_time()
        if not changed:
            return 0
        raw = self.queue.r.get(self._wm_key(repo))
        first_run = raw is None
        watermark = "" if raw is None else raw.decode() if isinstance(raw, bytes) else str(raw)
        newest = max((i.created_at for i in issues), default=watermark)
        if self.metrics is not None and issues:
            self.metrics.newest_seen(repo, max(i.created_at for i in issues))
        if first_run:
            ordered = sorted(issues, key=lambda i: i.created_at, reverse=True)
            fresh = ordered[: self.backfill]
        else:
            fresh = [i for i in issues if i.created_at > watermark]
        queued = 0
        for issue in sorted(fresh, key=lambda i: i.created_at):
            job = new_issue_job(
                repo,
                {
                    "number": issue.number,
                    "updated_at": issue.updated_at,
                    "created_at": issue.created_at,
                },
                "poll",
            )
            with tracing.span(
                "poller.enqueue", {"issue.number": issue.number, "issue.repo": repo}
            ) as sp:
                accepted = self.queue.enqueue(job, dedupe_key(repo, issue.number))
                sp.set_attribute("job.queued", accepted)
            if accepted:
                queued += 1
                if self.metrics is not None:
                    self.metrics.queued.labels(repo).inc()
        if newest > watermark or first_run:
            self.queue.r.set(self._wm_key(repo), max(newest, watermark))
        return queued

    def _count(self, outcome: str) -> None:
        if self.metrics is not None:
            self.metrics.polls.labels(outcome).inc()

    def poll_once(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for repo in self.repos:
            if time.time() < self.blocked_until:
                break
            try:
                out[repo] = self.poll_repo(repo)
                self._count("ok")
            except RateLimited as e:
                self._count("rate_limited")
                self.blocked_until = time.time() + e.wait_s
                log.warning("poll paused %.0fs: %s", e.wait_s, e)
                break
            except Exception as e:  # one bad repository must not stop the others
                self._count("error")
                log.error("poll failed repo=%s: %s", repo, type(e).__name__)
        return out

    def run(
        self,
        interval_s: float,
        stop: Callable[[], bool] = lambda: False,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        while not stop():
            heartbeat.beat()
            queued = self.poll_once()
            if any(queued.values()):
                log.info("poll queued %s", queued)
            sleep(interval_s)
