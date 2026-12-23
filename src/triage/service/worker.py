"""Phase 6.3: the worker. One job: fetch the issue, run the engine, store the result.

The issue text is fetched here, used in memory, and dropped: the job, the stored row and the log
lines carry ids, sizes and timings only (rule D8). A job that raises is not acknowledged; the queue
redelivers it after its backoff and dead-letters it after three tries (rule D6). The optional
`on_result` hook is where 6.4 attaches the GitHub writer.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from triage.service import heartbeat, store, tracing
from triage.service.core import TriageEngine
from triage.service.github_read import GitHubReader
from triage.service.github_write import INDEX_REPO
from triage.service.obs import WorkerMetrics
from triage.service.queue import Job, JobQueue

log = logging.getLogger("triage.worker")

OnResult = Callable[[str, int, dict[str, Any]], None]


class Worker:
    def __init__(
        self,
        queue: JobQueue,
        reader: GitHubReader,
        engine: TriageEngine,
        connect: Callable[[], Any],
        consumer: str = "worker-1",
        on_result: OnResult | None = None,
        metrics: WorkerMetrics | None = None,
    ) -> None:
        self.metrics = metrics
        self.queue, self.reader, self.engine = queue, reader, engine
        self.connect, self.consumer, self.on_result = connect, consumer, on_result

    def handle(self, job: Job) -> str:
        """'ok', 'skipped' (gone, closed or a pull request) or raises. Never logs issue text."""
        f = job.fields
        repo, number, stamp = f["repo"], int(f["issue_number"]), f["source_stamp"]
        t0 = time.perf_counter()
        with tracing.span("ingest.fetch", {"issue.number": number}):
            issue = self.reader.get_issue(repo, number)
        if issue is None or issue.state != "open":
            return "skipped"
        fetch_ms = (time.perf_counter() - t0) * 1000
        # the index holds Godot issues: only a Godot issue can find itself in it
        own = issue.number if repo == INDEX_REPO else None
        result = self.engine.run(issue.title, issue.body, own)
        result["job"] = {
            "source": f.get("source", ""),
            "issue_created_at": f.get("created_at", ""),
            "deliveries": job.deliveries,
            "fetch_ms": round(fetch_ms, 1),
        }
        with self.connect() as conn:
            store.save_result(conn, repo, number, stamp, result)
        if self.on_result is not None:
            self.on_result(repo, number, result)
        if self.metrics is not None:
            self.metrics.stored(repo, f.get("created_at", ""), result)
        log.info(
            "job ok repo=%s issue=%d chars=%d fetch_ms=%.0f total_ms=%s deliveries=%d",
            repo,
            number,
            len(issue.title) + len(issue.body),
            fetch_ms,
            result["timings_ms"]["total"],
            job.deliveries,
        )
        return "ok"

    def run_once(self, block_ms: int = 1000) -> str | None:
        job = self.queue.next(self.consumer, block_ms)
        if job is None:
            return None
        started = time.perf_counter()
        ctx = tracing.extract(job.fields)
        if ctx is not None:
            tracing.record_queue_wait(job.fields, ctx)
        attrs = {
            "issue.number": int(job.fields.get("issue_number", "0") or 0),
            "issue.repo": job.fields.get("repo", ""),
            "job.source": job.fields.get("source", ""),
            "job.deliveries": job.deliveries,
        }
        try:
            with tracing.span("worker.job", attrs, context=ctx) as sp:
                outcome = self.handle(job)
                sp.set_attribute("job.outcome", outcome)
        except Exception as e:  # not acknowledged: the queue redelivers it after its backoff
            if self.metrics is not None:
                self.metrics.job_done("error", time.perf_counter() - started)
            log.error(
                "job failed id=%s deliveries=%d: %s",
                job.message_id,
                job.deliveries,
                type(e).__name__,
            )
            return "error"
        self.queue.ack(job)
        if self.metrics is not None:
            self.metrics.job_done(outcome, time.perf_counter() - started)
        return outcome

    def run(self, stop: Callable[[], bool] = lambda: False) -> None:
        while not stop():
            heartbeat.beat()
            self.run_once()
