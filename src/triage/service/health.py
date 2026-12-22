"""Phase 6.2: readiness checks (decisions.md, "Phase 6 design", rule D4).

A check returns "ok" or a short reason. The service stays up when a check fails: `/health` then says
"degraded" and `/ready` answers 503, so a container health check can restart or hold traffic, but a
missing model file never crashes the process. Reasons name files, never contents.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

Check = Callable[[], str]


def file_check(path: Path) -> Check:
    def check() -> str:
        return "ok" if path.exists() else f"missing file: {path.name}"

    return check


def database_check(connect: Callable[[], Any]) -> Check:
    def check() -> str:
        try:
            with connect() as c:
                c.execute("SELECT 1")
        except Exception as e:  # any failure means "not ready"; the type is enough for the reader
            return f"database unreachable ({type(e).__name__})"
        return "ok"

    return check


def redis_check(client: Any) -> Check:
    def check() -> str:
        try:
            client.ping()
        except Exception as e:
            return f"redis unreachable ({type(e).__name__})"
        return "ok"

    return check


def default_checks(connect: Callable[[], Any]) -> dict[str, Check]:
    from triage.mcp_server.labels import onnx_path

    rag = Path(os.environ.get("RAG_DIR", "data/interim/rag"))
    return {
        "database": database_check(connect),
        "label_model": file_check(onnx_path()),
        "issue_index": file_check(rag / "issue_docs.jsonl"),
        "issue_vectors": file_check(rag / "issue_emb_bge-base.npz"),
    }


def run_checks(checks: dict[str, Check]) -> tuple[str, dict[str, str]]:
    results = {name: fn() for name, fn in checks.items()}
    return ("ok" if all(v == "ok" for v in results.values()) else "degraded"), results
