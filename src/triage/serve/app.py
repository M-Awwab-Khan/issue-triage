"""Phase 4.7: the FastAPI service (decisions.md, "Phase 4.7 design").

    POST   /ask                      {message, conversation_id?}  -> text/event-stream (SSE)
    DELETE /conversations/{id}       remove a conversation and its turns
    GET    /health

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
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from triage.serve import memory
from triage.serve.pipeline import Llm, Pipeline

log = logging.getLogger("triage.serve")

MAX_MESSAGE_CHARS = 2000
ABSTAIN_TEXT = "No answer: the Godot manual did not support one."


class AskRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    conversation_id: str | None = None


def sse(ev: dict[str, Any]) -> str:
    name = ev["event"]
    body = {k: v for k, v in ev.items() if k != "event"}
    return f"event: {name}\ndata: {json.dumps(body)}\n\n"


def create_app(
    pipeline: Pipeline,
    connect: Callable[[], memory.Conn],
    purge_on_start: bool = True,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> Any:
        with connect() as c:
            memory.ensure_schema(c)
        task = asyncio.create_task(purge_daily()) if purge_on_start else None
        yield
        if task:
            task.cancel()

    def purge_once() -> int:
        with connect() as c:
            return memory.purge_older_than(c)

    async def purge_daily() -> None:
        """The 30-day retention job: once at start, then every 24 hours."""
        while True:
            log.info(
                "retention purge removed %d conversations", await asyncio.to_thread(purge_once)
            )
            await asyncio.sleep(24 * 3600)

    app = FastAPI(title="issue-triage", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(req: AskRequest) -> StreamingResponse:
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
    pipeline = wire()
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        raise RuntimeError("DATABASE_URL must be set")
    return create_app(pipeline, lambda: psycopg.connect(url))
