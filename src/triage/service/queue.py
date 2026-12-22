"""Phase 6.3: the job queue on a Redis Stream (decisions.md, "Phase 6 design", rule D6).

How it works, in the words to use in an interview:
- `enqueue` appends a job to a stream (XADD). A job is a few short strings (repository, issue
  number, a timestamp, where it came from); it never holds issue text, because Redis stores it too.
- Workers read through a *consumer group* (XREADGROUP): each message goes to one worker, and stays
  in the group's pending list (PEL) until that worker acknowledges it (XACK). A worker that dies
  leaves its message pending.
- `reclaim` finds pending messages that have been idle longer than a backoff that doubles with every
  delivery (base, 2*base, 4*base ...). A message that is still within its tries is claimed by the
  asking worker and delivered again; one that has been delivered `max_tries` times without an ack
  is moved to the dead-letter stream and acknowledged, so it cannot block the queue.
- One mechanism covers both failure kinds: a job that raised (the worker does not ack) and a worker
  that was killed (it never acked). Nothing is lost, and nothing runs forever.
- `claim_once` makes enqueueing idempotent: `SET key NX EX` is atomic, so two pollers, or a
  webhook and a poll, racing on the same (repository, issue, stamp) enqueue it once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import redis

from triage.service import tracing

log = logging.getLogger("triage.queue")

STREAM = "triage:jobs"
GROUP = "workers"
DEAD = "triage:dead"
DEDUPE_TTL_S = 30 * 24 * 3600  # the same 30 days as the retention rule


@dataclass(frozen=True)
class Job:
    message_id: str
    fields: dict[str, str]
    deliveries: int


class JobQueue:
    def __init__(
        self,
        client: redis.Redis,
        *,
        stream: str = STREAM,
        group: str = GROUP,
        dead: str = DEAD,
        max_tries: int = 3,
        base_idle_ms: int = 30_000,
        max_len: int = 10_000,
    ) -> None:
        self.r: Any = client  # redis-py's stubs are sync/async unions; treat as the sync client
        self.stream, self.group, self.dead = stream, group, dead
        self.max_tries = max_tries
        self.base_idle_ms = base_idle_ms
        self.max_len = max_len
        try:
            self.r.xgroup_create(stream, group, id="0", mkstream=True)
        except redis.ResponseError as e:  # BUSYGROUP: the group already exists
            if "BUSYGROUP" not in str(e):
                raise

    # -- producing ------------------------------------------------------------------------------
    def claim_once(self, key: str, ttl_s: int = DEDUPE_TTL_S) -> bool:
        """True the first time `key` is seen, False afterwards (atomic)."""
        return bool(self.r.set(f"{self.stream}:seen:{key}", "1", nx=True, ex=ttl_s))

    def enqueue(self, fields: dict[str, str], dedupe_key: str | None = None) -> bool:
        if dedupe_key is not None and not self.claim_once(dedupe_key):
            return False
        # carries the trace context (a no-op with tracing off): ids and a time, never text
        self.r.xadd(self.stream, tracing.inject(fields), maxlen=self.max_len, approximate=True)
        return True

    # -- consuming ------------------------------------------------------------------------------
    def next(self, consumer: str, block_ms: int = 1000) -> Job | None:
        """A job whose retry time has come (reclaimed first), else a new one, else None."""
        job = self.reclaim(consumer)
        if job is not None:
            return job
        resp = self.r.xreadgroup(
            self.group, consumer, {self.stream: ">"}, count=1, block=block_ms or None
        )
        for _stream, messages in resp or []:
            for mid, fields in messages:
                return Job(_s(mid), _d(fields), 1)
        return None

    def ack(self, job: Job) -> None:
        self.r.xack(self.stream, self.group, job.message_id)
        self.r.xdel(self.stream, job.message_id)

    def reclaim(self, consumer: str) -> Job | None:
        pending: Any = self.r.xpending_range(self.stream, self.group, "-", "+", 20)
        for p in pending:
            mid, idle, times = (
                _s(p["message_id"]),
                int(p["time_since_delivered"]),
                int(p["times_delivered"]),
            )
            if idle < self.base_idle_ms * 2 ** max(0, times - 1):
                continue
            if times >= self.max_tries:
                self._dead_letter(mid, times)
                continue
            claimed = self.r.xclaim(
                self.stream, self.group, consumer, min_idle_time=idle, message_ids=[mid]
            )
            for cid, fields in claimed:
                if fields:
                    return Job(_s(cid), _d(fields), times + 1)
        return None

    def _dead_letter(self, mid: str, times: int) -> None:
        rows = self.r.xrange(self.stream, mid, mid)
        fields = _d(rows[0][1]) if rows else {}
        fields["deliveries"] = str(times)
        fields["source_message_id"] = mid
        self.r.xadd(self.dead, fields, maxlen=self.max_len, approximate=True)
        self.r.xack(self.stream, self.group, mid)
        self.r.xdel(self.stream, mid)
        log.error("job moved to dead-letter after %d deliveries id=%s", times, mid)

    # -- reporting ------------------------------------------------------------------------------
    def depth(self) -> dict[str, int]:
        pending: Any = self.r.xpending(self.stream, self.group)
        return {
            "stream": int(self.r.xlen(self.stream)),
            "pending": int(pending["pending"]),
            "dead": int(self.r.xlen(self.dead)),
        }


def _s(v: Any) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def _d(fields: dict[Any, Any]) -> dict[str, str]:
    return {_s(k): _s(v) for k, v in fields.items()}
