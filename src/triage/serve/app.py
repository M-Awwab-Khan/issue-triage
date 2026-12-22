"""The FastAPI service (decisions.md, "Phase 4.7 design" and "Phase 6 design").

    POST   /ask                      {message, conversation_id?}  -> text/event-stream (SSE)
    POST   /triage                   {title, body}  -> model outputs for one issue (6.2)
    POST   /webhook/github           signed GitHub delivery -> job on the queue (6.3)
    DELETE /conversations/{id}       remove a conversation and its turns
    GET    /health  /ready  /metrics  liveness, readiness (503 when degraded), Prometheus

The conversation id of a new conversation is returned in the `X-Conversation-Id` header, so the
client has it before the first event. Single-user, localhost, no login (stated limit). Turn text is
never logged: log lines carry ids, sizes, reasons and timings only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import redis
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from triage.serve import memory
from triage.serve.pipeline import Llm, Pipeline
from triage.service import health as svc_health
from triage.service import llm_obs, logs, tracing
from triage.service import store as svc_store
from triage.service.core import TriageEngine
from triage.service.http import LimitsMiddleware, Metrics, Settings
from triage.service.queue import JobQueue
from triage.service.webhook import make_router

log = logging.getLogger("triage.serve")

MAX_MESSAGE_CHARS = 2000
ABSTAIN_TEXT = "No answer: the Godot manual did not support one."


class AskRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    conversation_id: str | None = None


class TriageRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    body: str = Field(default="", max_length=20_000)


def sse(ev: dict[str, Any]) -> str:
    name = ev["event"]
    body = {k: v for k, v in ev.items() if k != "event"}
    return f"event: {name}\ndata: {json.dumps(body)}\n\n"


def create_app(
    pipeline: Pipeline | None,
    connect: Callable[[], memory.Conn],
    purge_on_start: bool = True,
    engine: TriageEngine | None = None,
    settings: Settings | None = None,
    checks: dict[str, svc_health.Check] | None = None,
    queue: JobQueue | None = None,
    webhook_secret: str | None = None,
    watch_repos: frozenset[str] = frozenset(),
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> Any:
        with connect() as c:
            memory.ensure_schema(c)
            svc_store.ensure_schema(c)
        task = asyncio.create_task(purge_daily()) if purge_on_start else None
        yield
        if task:
            task.cancel()

    def purge_once() -> int:
        with connect() as c:
            svc_store.purge_older_than(c)  # shadow results: 30 days
            return memory.purge_older_than(c)

    async def purge_daily() -> None:
        """The 30-day retention job: once at start, then every 24 hours."""
        while True:
            log.info(
                "retention purge removed %d conversations", await asyncio.to_thread(purge_once)
            )
            await asyncio.sleep(24 * 3600)

    app = FastAPI(title="issue-triage", lifespan=lifespan)

    metrics = Metrics()
    app.state.metrics = metrics
    app.add_middleware(LimitsMiddleware, settings=settings or Settings(), metrics=metrics)

    app.include_router(make_router(queue, webhook_secret, watch_repos, metrics.webhooks))

    @app.get("/health")
    def health() -> dict[str, Any]:
        status, results = svc_health.run_checks(checks or {})
        return {"status": status, "checks": results}

    @app.get("/ready")
    def ready() -> JSONResponse:
        status, results = svc_health.run_checks(checks or {})
        code = 200 if status == "ok" else 503
        return JSONResponse({"status": status, "checks": results}, status_code=code)

    @app.get("/metrics")
    def metrics_endpoint() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/triage")
    def triage(req: TriageRequest) -> dict[str, Any]:
        if engine is None:
            raise HTTPException(status_code=503, detail="triage engine not configured")
        try:
            result = engine.run(req.title, req.body)
        except Exception as e:  # never a traceback or issue text to the client
            log.error("triage failed: %s", type(e).__name__)
            metrics.jobs.labels("error").inc()
            raise HTTPException(status_code=500, detail="triage failed") from None
        metrics.jobs.labels("ok").inc()
        metrics.prediction.record(result)
        log.info(
            "triage chars=%d ms=%s", len(req.title) + len(req.body), result["timings_ms"]["total"]
        )
        return result

    @app.post("/ask")
    def ask(req: AskRequest) -> StreamingResponse:
        if pipeline is None:
            raise HTTPException(status_code=503, detail="answers are not configured")
        conn = connect()
        try:
            if req.conversation_id is None:
                cid = memory.new_conversation(conn)
            elif memory.exists(conn, req.conversation_id):
                cid = req.conversation_id
            else:
                raise HTTPException(status_code=404, detail="unknown conversation")
            hist = memory.history(conn, cid)
            memory.add_turn(conn, cid, "user", req.message)
        except BaseException:
            conn.close()
            raise

        def events() -> Iterator[str]:
            try:
                try:
                    for ev in pipeline.stream(req.message, hist):
                        if ev["event"] == "answer":
                            memory.add_turn(conn, cid, "assistant", ev["text"], True, ev["sources"])
                        elif ev["event"] == "abstain":
                            memory.add_turn(conn, cid, "assistant", ABSTAIN_TEXT, False)
                        if ev["event"] == "done":
                            log.info(
                                "ask conversation=%s chars=%d answered=%s reason=%s tokens=%s s=%s",
                                cid,
                                len(req.message),
                                ev["answered"],
                                ev["reason"],
                                ev["tokens"],
                                ev["seconds"],
                            )
                        yield sse(ev)
                except Exception as e:  # fail closed: never a traceback or partial text to the user
                    log.error("ask conversation=%s failed: %s", cid, type(e).__name__)
                    memory.add_turn(conn, cid, "assistant", ABSTAIN_TEXT, False)
                    yield sse({"event": "abstain", "reason": "error"})
                    yield sse({"event": "done", "answered": False, "reason": "error"})
            finally:
                conn.close()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"X-Conversation-Id": cid, "Cache-Control": "no-cache"},
        )

    @app.delete("/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str) -> Response:
        with connect() as c:
            if not memory.delete(c, conversation_id):
                raise HTTPException(status_code=404, detail="unknown conversation")
        return Response(status_code=204)

    return app


def wire() -> Pipeline:
    """The real pipeline: bge-base search over the docs index, the wiro.ai model, the 4.5 gate.
    Needs WIRO_API_KEY (environment or .env) and the private 4.4 and 4.5 files in data/interim/rag.
    Heavy imports are here so that tests do not load the embedding model."""
    from triage.agent import tools as tl
    from triage.threads import summarize as sm

    load_dotenv(".env")
    key = os.environ.get("WIRO_API_KEY", "")
    if not key:
        raise RuntimeError("WIRO_API_KEY must be set")
    rag = Path(os.environ.get("RAG_DIR", "data/interim/rag"))
    tau = float(json.loads((rag / "answers_tau.json").read_text())["tau"])
    chunks = [
        json.loads(x) for x in (rag / "corpus.jsonl").read_text("utf-8").splitlines() if x.strip()
    ]
    vectors = np.load(rag / "emb_bge-base.npz")["vectors"]
    search_tool = tl.search_docs_tool(tl.Embedder(), chunks, vectors)

    def search(query: str) -> tuple[list[dict[str, Any]], float]:
        r = search_tool({"query": query, "issue_number": 0})
        return r.chunks or [], r.score or 0.0

    def llm(msgs: list[dict[str, str]], schema: dict[str, Any], name: str, mt: int) -> Any:
        return sm.chat(key, msgs, schema, name, reasoning_effort="low", max_tokens=mt)

    llm_fn: Llm = llm
    return Pipeline(llm_fn, search, tau)


def default_app() -> FastAPI:
    """For `uvicorn --factory triage.serve.app:default_app --host 127.0.0.1`. Needs DATABASE_URL
    as well as what `wire` needs."""
    load_dotenv(".env")
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        raise RuntimeError("DATABASE_URL must be set")
    # answers need a model key; triage does not, so a missing key only turns /ask off
    pipeline = wire() if os.environ.get("WIRO_API_KEY") else None
    if pipeline is None:
        log.warning("WIRO_API_KEY is not set: /ask is disabled")

    def connect() -> memory.Conn:
        return psycopg.connect(url)

    checks = svc_health.default_checks(connect)
    queue: JobQueue | None = None
    if os.environ.get("REDIS_URL"):  # the webhook needs the queue; /triage and /ask do not
        client = redis.Redis.from_url(os.environ["REDIS_URL"])
        queue = JobQueue(client)
        checks["redis"] = svc_health.redis_check(client)
    watch = frozenset(r.strip() for r in os.environ.get("WATCH_REPOS", "").split(",") if r.strip())
    logs.setup("triage-api")
    tracing.setup("triage-api")
    app = create_app(
        pipeline,
        connect,
        engine=TriageEngine.from_real(),
        settings=Settings.from_env(),
        checks=checks,
        queue=queue,
        webhook_secret=os.environ.get("WEBHOOK_SECRET") or None,
        watch_repos=watch,
    )
    if pipeline is not None:
        pipeline.llm = llm_obs.instrument(pipeline.llm, app.state.metrics.llm)
        pipeline.search = llm_obs.traced_search(pipeline.search)
    tracing.instrument_app(app)
    return app
