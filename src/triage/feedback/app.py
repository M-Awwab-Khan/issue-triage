"""Phase 8.5: the feedback page (rules F1 to F3): review the model's output on recent issues and,
separately, rate 100 issues blind.

Reachable only through an SSH tunnel: the Compose service publishes on 127.0.0.1 and Caddy does not
forward it. Issue text comes from GitHub at view time, is held in memory and is escaped with
`html.escape` before it is written to a page; this module never calls a language model, so a
prompt-injection sentence in an issue has nothing to act on. Every POST needs the page's CSRF token
and the Host header must be a local one (a web page in the same browser cannot post to the tunnel).
"""

from __future__ import annotations

import hmac
import html
import logging
import os
import secrets
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qs

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from triage.data.mapping import load_mapping
from triage.feedback import store
from triage.monitor.scoring import pred_from_result
from triage.nn.encode import TYPES
from triage.service.github_read import GitHubReader, Issue

log = logging.getLogger("triage.feedback")

MAX_BODY_CHARS = 3000
MAX_FORM_BYTES = 20_000
RECENT = 25
CSS = (
    "body{font:15px/1.4 system-ui,sans-serif;max-width:860px;margin:1.5rem auto;padding:0 1rem}"
    "pre{white-space:pre-wrap;background:#f4f4f4;padding:.6rem;border-radius:4px}"
    "fieldset{margin:.5rem 0}label{margin-right:1rem;display:inline-block}"
    ".card{border:1px solid #ccc;border-radius:6px;padding:.8rem;margin:1rem 0}"
    ".reveal{background:#eef7ee}"
)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def page(title: str, body: str) -> HTMLResponse:
    doc = (
        f"<!doctype html><meta charset=utf-8><title>{esc(title)}</title><style>{CSS}</style>"
        f"<h1>{esc(title)}</h1><p><a href='/'>Review</a> | "
        f"<a href='/rate'>Blind rating</a></p>{body}"
    )
    return HTMLResponse(doc)


def choices(types_name: str, areas_name: str, areas: list[str], chosen_type: str = "",
            chosen: tuple[str, ...] = ()) -> str:  # fmt: skip
    t = "".join(
        f"<label><input type=radio name={types_name} value='{esc(x)}'"
        f"{' checked' if x == chosen_type else ''}> {esc(x)}</label>"
        for x in TYPES
    )
    a = "".join(
        f"<label><input type=checkbox name={areas_name} value='{esc(x)}'"
        f"{' checked' if x in chosen else ''}> {esc(x.removeprefix('topic:'))}</label>"
        for x in areas
    )
    return (
        f"<fieldset><legend>Type</legend>{t}</fieldset>"
        f"<fieldset><legend>Areas</legend>{a}</fieldset>"
    )


def create_app(
    reader: Any, connect: Callable[[], psycopg.Connection[Any]], repo: str,
    areas: list[str], reviewer: str = "owner",
    allowed_hosts: tuple[str, ...] = ("localhost:8090", "127.0.0.1:8090"),
) -> FastAPI:  # fmt: skip
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    token = secrets.token_urlsafe(24)
    titles: dict[int, Issue | None] = {}

    def issue(n: int) -> Issue | None:
        if n not in titles:
            titles[n] = reader.get_issue(repo, n)
        return titles[n]

    def csrf() -> str:
        return f"<input type=hidden name=csrf value='{esc(token)}'>"

    @app.middleware("http")
    async def host_check(request: Request, call_next: Callable[..., Any]) -> Response:
        if request.headers.get("host", "") not in allowed_hosts:
            return Response("forbidden host", status_code=403)
        return await call_next(request)  # type: ignore[no-any-return]

    async def form(request: Request) -> dict[str, list[str]]:
        raw = await request.body()
        if len(raw) > MAX_FORM_BYTES:
            raise HTTPException(413)
        data = parse_qs(raw.decode("utf-8", "replace"), keep_blank_values=True)
        if not hmac.compare_digest(data.get("csrf", [""])[0], token):
            raise HTTPException(403, "bad token")
        return data

    def valid(data: dict[str, list[str]]) -> tuple[str | None, list[str]]:
        t = data.get("type", [""])[0]
        chosen = [a for a in data.get("area", []) if a in areas]
        return (t if t in TYPES else None), sorted(set(chosen))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def review() -> HTMLResponse:
        with connect() as conn:
            store.ensure_schema(conn)
            rows = conn.execute(
                "SELECT repo, issue_number, result FROM ("
                "  SELECT DISTINCT ON (issue_number) repo, issue_number, result, id "
                "  FROM triage_results WHERE repo = %s ORDER BY issue_number, id"
                ") f ORDER BY id DESC LIMIT %s",
                (repo, RECENT),
            ).fetchall()
        cards = []
        for _, n, result in rows:
            ptype, _, top = pred_from_result(result)
            suggested = ", ".join(result.get("areas_suggested", []))
            it = issue(n)
            title = it.title if it else "(not available)"
            cards.append(
                f"<div class=card><b>#{esc(n)}</b> {esc(title)}<br>model: type "
                f"<b>{esc(ptype)}</b>, areas <b>{esc(suggested)}</b> (top {esc(top)})"
                f"<form method=post action='/review/{int(n)}'>{csrf()}"
                f"{choices('type', 'area', areas, ptype, tuple(result.get('areas_suggested', [])))}"
                "<button name=action value=approve>Approve</button> "
                "<button name=action value=correct>Save my correction</button> "
                "<button name=action value=flag>Flag</button></form></div>"
            )
        return page(
            f"Review recent issues: {repo}", "".join(cards) or "<p>No triaged issues yet.</p>"
        )

    @app.post("/review/{number}")
    async def review_post(number: int, request: Request) -> RedirectResponse:
        data = await form(request)
        action = data.get("action", [""])[0]
        if action not in ("approve", "correct", "flag"):
            raise HTTPException(400)
        t, chosen = valid(data)
        with connect() as conn:
            store.ensure_schema(conn)
            if action == "flag":
                store.save_feedback(conn, repo, number, "both", action, [], reviewer)
            else:
                store.save_feedback(conn, repo, number, "type", action, [t] if t else [], reviewer)
                store.save_feedback(conn, repo, number, "areas", action, chosen, reviewer)
        return RedirectResponse("/", status_code=303)

    @app.get("/rate", response_class=HTMLResponse)
    def rate() -> HTMLResponse:
        with connect() as conn:
            store.ensure_schema(conn)
            todo = store.make_draw(conn, repo)
            done = store.rated(conn, repo)
        left = [n for n in todo if n not in done]
        if not todo:
            return page("Blind rating", "<p>No replayed issues to draw from yet.</p>")
        if not left:
            return page("Blind rating", f"<p>All {len(todo)} rated. Thank you.</p>")
        n = left[0]
        it = issue(n)
        head = f"<p>{len(done)} of {len(todo)} rated. Choose labels BEFORE looking anything up.</p>"
        if it is None:
            skip = (
                f"<form method=post action='/rate/{n}'>{csrf()}"
                "<button name=skip value=1>Skip</button></form>"
            )
            return page("Blind rating", head + "<p>This issue is not available.</p>" + skip)
        body = it.body[:MAX_BODY_CHARS] + (" ..." if len(it.body) > MAX_BODY_CHARS else "")
        return page(
            "Blind rating",
            f"{head}<div class=card><b>{esc(it.title)}</b><pre>{esc(body)}</pre></div>"
            f"<form method=post action='/rate/{n}'>{csrf()}{choices('type', 'area', areas)}"
            "<button>Submit</button> <button name=skip value=1>Skip</button></form>",
        )

    @app.post("/rate/{number}", response_class=HTMLResponse)
    async def rate_post(number: int, request: Request) -> HTMLResponse:
        data = await form(request)
        with connect() as conn:
            store.ensure_schema(conn)
            if number not in store.draw(conn, repo):
                raise HTTPException(404)
            if data.get("skip"):
                store.save_rating(conn, repo, number, None, [], reviewer, skipped=True)
                return page("Skipped", "<p>Skipped.</p><p><a href='/rate'>Next</a></p>")
            t, chosen = valid(data)
            if t is None or not chosen:
                raise HTTPException(400, "choose a type and at least one area")
            store.save_rating(conn, repo, number, t, chosen, reviewer)
            ref = store.truth_and_prediction(conn, repo, number)
        show = ""
        if ref:  # revealed only now, after the rating is stored
            show = (
                f"<div class='card reveal'>You: {esc(t)}, {esc(', '.join(chosen))}<br>"
                f"Model: {esc(ref['pred_type'])}, {esc(', '.join(ref['pred_areas']))}<br>"
                f"Maintainers: {esc(ref['true_type'] or '(none)')}, "
                f"{esc(', '.join(ref['true_areas']))}</div>"
            )
        return page("Saved", f"{show}<p><a href='/rate'>Next issue</a></p>")

    return app


def app() -> FastAPI:
    """uvicorn factory: `uvicorn triage.feedback.app:app --factory`."""
    repos = [r.strip() for r in os.environ.get("WATCH_REPOS", "").split(",") if r.strip()]
    written = {r.strip().lower() for r in os.environ.get("GITHUB_WRITE_REPOS", "").split(",")}
    human = [r for r in repos if r.lower() not in written]
    reader = GitHubReader(os.environ.get("GITHUB_TOKEN") or None)
    url = os.environ["DATABASE_URL"]
    hosts = tuple(
        h.strip()
        for h in os.environ.get("FEEDBACK_HOSTS", "localhost:8090,127.0.0.1:8090").split(",")
    )
    return create_app(
        reader, lambda: psycopg.connect(url), human[0], load_mapping().areas,
        os.environ.get("FEEDBACK_REVIEWER", "owner"), hosts,
    )  # fmt: skip
