"""Phase 6.3: the GitHub webhook handler (decisions.md, rule D1).

Order matters and is the point of the rule:
1. no secret configured -> 503 (fail closed, never accept unsigned input);
2. the signature is checked on the RAW bytes with a constant-time comparison -> 401 otherwise;
3. only then is the body parsed;
4. a delivery id seen before is acknowledged and ignored (GitHub redelivers);
5. the handler only enqueues. No model work happens in the request.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from triage.service import tracing
from triage.service.queue import JobQueue

log = logging.getLogger("triage.webhook")


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    if not header or not secret:
        return False
    return hmac.compare_digest(sign(secret, body), header)


def new_issue_job(repo: str, issue: dict[str, Any], source: str) -> dict[str, str]:
    """The only fields a job carries: where the issue is and when. Never its text."""
    return {
        "repo": repo,
        "issue_number": str(issue["number"]),
        "source_stamp": str(issue["updated_at"]),
        "created_at": str(issue["created_at"]),
        "source": source,
    }


def dedupe_key(repo: str, number: int | str) -> str:
    """A new issue is triaged once, whichever of the poller and the webhook sees it first."""
    return f"issue:{repo}#{number}"


def make_router(
    queue: JobQueue | None, secret: str | None, repos: frozenset[str], counter: Any = None
) -> APIRouter:
    router = APIRouter()

    def count(outcome: str) -> None:
        if counter is not None:
            counter.labels(outcome).inc()

    @router.post("/webhook/github")
    async def github(request: Request) -> JSONResponse:
        if not secret or queue is None:
            count("unconfigured")
            return JSONResponse({"detail": "webhook not configured"}, status_code=503)
        body = await request.body()
        if not verify_signature(secret, body, request.headers.get("x-hub-signature-256")):
            count("bad_signature")
            log.warning("webhook rejected: bad or missing signature")
            return JSONResponse({"detail": "invalid signature"}, status_code=401)
        try:
            payload = json.loads(body)
        except ValueError:
            count("bad_body")
            return JSONResponse({"detail": "invalid body"}, status_code=400)
        event = request.headers.get("x-github-event", "")
        delivery = request.headers.get("x-github-delivery", "")
        if event == "ping":
            return JSONResponse({"status": "pong"})
        if delivery and not queue.claim_once(f"delivery:{delivery}"):
            count("duplicate")
            return JSONResponse({"status": "duplicate"})
        if event != "issues" or not isinstance(payload, dict) or payload.get("action") != "opened":
            count("ignored")
            return JSONResponse({"status": "ignored"})
        issue = payload.get("issue") or {}
        repo = str((payload.get("repository") or {}).get("full_name", ""))
        if "pull_request" in issue or not repo or "number" not in issue:
            count("ignored")
            return JSONResponse({"status": "ignored"})
        if repos and repo not in repos:
            count("ignored")
            return JSONResponse({"status": "ignored"})
        with tracing.span(
            "webhook.receive", {"issue.number": int(issue["number"]), "issue.repo": repo}
        ) as sp:
            queued = queue.enqueue(
                new_issue_job(repo, issue, "webhook"), dedupe_key(repo, issue["number"])
            )
            sp.set_attribute("job.queued", queued)
        count("queued" if queued else "duplicate")
        log.info("webhook %s repo=%s issue=%s queued=%s", event, repo, issue["number"], queued)
        return JSONResponse({"status": "queued" if queued else "duplicate"}, status_code=202)

    return router
