"""Phase 6.2: limits and metrics for the public endpoints (decisions.md, "Phase 6 design", rule D4).

One pure ASGI middleware does three jobs, in this order, for every request:
  1. a per-client rate limit (429 with Retry-After),
  2. a cap on the request body (413), by Content-Length and by counting bytes as they arrive,
  3. Prometheus counters and a latency histogram, including for the requests refused above.
`/health`, `/ready` and `/metrics` are exempt from the limits. It is an ASGI class, not a
BaseHTTPMiddleware, so the server-sent events of `/ask` stream without buffering.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram

from triage.service.obs import LlmMetrics, PredictionMetrics

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]

EXEMPT = {"/health", "/ready", "/metrics"}
KNOWN = {"/triage", "/ask", "/webhook/github", "/health", "/ready", "/metrics"}


@dataclass(frozen=True)
class Settings:
    max_body_bytes: int = 1_000_000
    rate_per_minute: int = 60
    trust_proxy: bool = False  # read the client from X-Forwarded-For (only behind our own proxy)

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            max_body_bytes=int(os.environ.get("MAX_BODY_BYTES", cls.max_body_bytes)),
            rate_per_minute=int(os.environ.get("RATE_PER_MINUTE", cls.rate_per_minute)),
            trust_proxy=os.environ.get("TRUST_PROXY", "").lower() == "true",
        )


class KeyedRateLimiter:
    """At most `limit` calls per key in any `window` seconds (a sliding window per key)."""

    def __init__(
        self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit, self.window, self.clock = limit, window, clock
        self.calls: dict[str, deque[float]] = {}

    def retry_after(self, key: str) -> float:
        """0.0 if the call is allowed now (and it is counted), else seconds until a slot frees."""
        now = self.clock()
        q = self.calls.setdefault(key, deque())
        while q and now - q[0] >= self.window:
            q.popleft()
        if len(q) >= self.limit:
            return max(self.window - (now - q[0]), 0.001)
        q.append(now)
        if len(self.calls) > 10_000:  # drop idle keys so the table cannot grow without bound
            for k in [k for k, v in self.calls.items() if not v or now - v[-1] >= self.window]:
                del self.calls[k]
        return 0.0


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "triage_http_requests_total",
            "HTTP requests",
            ["path", "method", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "triage_http_request_seconds", "HTTP request time", ["path"], registry=self.registry
        )
        self.limited = Counter(
            "triage_rate_limited_total",
            "Requests refused by the rate limit",
            registry=self.registry,
        )
        self.too_large = Counter(
            "triage_body_too_large_total", "Requests refused for size", registry=self.registry
        )
        self.jobs = Counter(
            "triage_jobs_total", "Triage jobs by outcome", ["outcome"], registry=self.registry
        )
        self.prediction = PredictionMetrics(self.registry)
        self.llm = LlmMetrics(self.registry)
        self.webhooks = Counter(
            "triage_webhook_deliveries_total",
            "Webhook deliveries by outcome",
            ["outcome"],
            registry=self.registry,
        )


def label_for(path: str) -> str:
    if path in KNOWN:
        return path
    return "/conversations/{id}" if path.startswith("/conversations/") else "other"


class LimitsMiddleware:
    def __init__(
        self,
        app: Callable[[Scope, Receive, Send], Awaitable[None]],
        settings: Settings,
        metrics: Metrics,
        limiter: KeyedRateLimiter | None = None,
    ) -> None:
        self.app, self.settings, self.metrics = app, settings, metrics
        self.limiter = limiter or KeyedRateLimiter(settings.rate_per_minute)

    def client_key(self, scope: Scope) -> str:
        if self.settings.trust_proxy:
            for k, v in scope.get("headers", []):
                if k == b"x-forwarded-for":
                    return str(v.decode("latin-1").split(",")[0].strip())
        client = scope.get("client")
        return str(client[0]) if client else "unknown"

    async def refuse(self, send: Send, status: int, detail: str, headers: dict[str, str]) -> None:
        body = json.dumps({"detail": detail}).encode()
        raw = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        raw += [(k.encode(), v.encode()) for k, v in headers.items()]
        await send({"type": "http.response.start", "status": status, "headers": raw})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path, method = scope["path"], scope["method"]
        label = label_for(path)
        status = {"code": 500}
        started = {"done": False}
        t0 = time.perf_counter()

        async def send_wrapped(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                started["done"] = True
            await send(message)

        try:
            if path not in EXEMPT:
                wait = self.limiter.retry_after(self.client_key(scope))
                if wait > 0:
                    self.metrics.limited.inc()
                    retry = {"retry-after": str(int(wait) + 1)}
                    await self.refuse(send_wrapped, 429, "rate limit exceeded", retry)
                    return
                declared = dict(scope.get("headers", [])).get(b"content-length")
                if declared is not None and int(declared) > self.settings.max_body_bytes:
                    self.metrics.too_large.inc()
                    await self.refuse(send_wrapped, 413, "request body too large", {})
                    return

            # A request without Content-Length (chunked) is read, up to the cap, BEFORE the app sees
            # it, and then replayed: an exception raised while the app reads the body would be
            # turned into a 400 by the framework, not the 413 this should be.
            inner_receive: Receive = receive
            if (
                path not in EXEMPT
                and method in ("POST", "PUT", "PATCH")
                and dict(scope.get("headers", [])).get(b"content-length") is None
            ):
                buffered: list[MutableMapping[str, Any]] = []
                total = 0
                while True:
                    message = await receive()
                    buffered.append(message)
                    if message["type"] != "http.request":
                        break
                    total += len(message.get("body", b""))
                    if total > self.settings.max_body_bytes:
                        self.metrics.too_large.inc()
                        await self.refuse(send_wrapped, 413, "request body too large", {})
                        return
                    if not message.get("more_body", False):
                        break
                replay = iter(buffered)

                async def replay_receive() -> MutableMapping[str, Any]:
                    nxt = next(replay, None)
                    return nxt if nxt is not None else await receive()

                inner_receive = replay_receive

            await self.app(scope, inner_receive, send_wrapped)
        finally:
            self.metrics.requests.labels(label, method, str(status["code"])).inc()
            self.metrics.latency.labels(label).observe(time.perf_counter() - t0)
