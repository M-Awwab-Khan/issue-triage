"""Phase 4.8: the real implementations behind the five tools, built from local data.

Everything heavy loads on first use. Private inputs: `data/interim/rag` (docs index, issue index),
`data/processed/issues.parquet` and `data/raw/comments.parquet` (threads), `data/interim/onnx`
(label model). Needs WIRO_API_KEY in the environment for `summarize_thread` only.
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from triage.mcp_server import guards as g
from triage.mcp_server.labels import LabelModel
from triage.mcp_server.server import Deps
from triage.ner.silver import Extractor, load_classes, ner_text
from triage.rag import retrieve as rt
from triage.threads import summarize as sm

BGE_PREFIX = "Represent this sentence for searching relevant passages: "
TOP = 5


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


class Real:
    """Lazy, thread-safe holder of the real resources."""

    def __init__(self) -> None:
        load_dotenv(".env")
        self.rag = Path(os.environ.get("RAG_DIR", "data/interim/rag"))
        self.lock = threading.Lock()
        self._embedder: Any = None
        self._docs: tuple[list[dict[str, Any]], np.ndarray] | None = None
        self._issues: tuple[list[dict[str, Any]], np.ndarray] | None = None
        self._threads: tuple[dict[int, tuple[str, str]], dict[int, list[dict[str, Any]]]] | None
        self._threads = None
        self.labels_model = LabelModel()
        self.extractor = Extractor(load_classes(), wide=True)

    def embedder(self) -> Any:
        with self.lock:
            if self._embedder is None:
                from triage.agent.tools import Embedder

                self._embedder = Embedder()
            return self._embedder

    def search(self, query: str) -> list[dict[str, Any]]:
        if self._docs is None:
            self._docs = (
                read_jsonl(self.rag / "corpus.jsonl"),
                np.load(self.rag / "emb_bge-base.npz")["vectors"],
            )
        chunks, vectors = self._docs
        q = self.embedder()(query, True)
        sc = rt.dense_scores(q[None, :], vectors)[0]
        top = [int(j) for j in np.argsort(-sc)[:TOP]]
        return [
            {
                "section": " > ".join(chunks[j]["headings"]),
                "url": chunks[j]["url"],
                "score": round(float(sc[j]), 4),
                "snippet": g.clean(chunks[j]["text"]),
            }
            for j in top
        ]

    def duplicates(self, query: str) -> list[dict[str, Any]]:
        if self._issues is None:
            self._issues = (
                read_jsonl(self.rag / "issue_docs.jsonl"),
                np.load(self.rag / "issue_emb_bge-base.npz")["vectors"],
            )
        docs, vectors = self._issues
        q = self.embedder()(query, False)
        sc = rt.dense_scores(q[None, :], vectors)[0]
        top = [int(j) for j in np.argsort(-sc)[:TOP]]
        return [
            {
                "issue_number": int(docs[j]["issue_number"]),
                "similarity": round(float(sc[j]), 4),
                "snippet": g.clean(str(docs[j]["text"])),
            }
            for j in top
        ]

    def thread_data(
        self,
    ) -> tuple[dict[int, tuple[str, str]], dict[int, list[dict[str, Any]]]]:
        if self._threads is None:
            issues = pd.read_parquet(
                "data/processed/issues.parquet", columns=["issue_number", "title", "body"]
            )
            titles = {
                int(str(r["issue_number"])): (str(r["title"]), str(r["body"]))
                for r in issues.to_dict("records")
            }
            cm = pd.read_parquet("data/raw/comments.parquet").sort_values(
                ["issue_number", "position"]
            )
            comments: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for rec in cm.to_dict("records"):
                comments[int(rec["issue_number"])].append({str(k): v for k, v in rec.items()})
            self._threads = (titles, comments)
        return self._threads

    def summarize(self, n: int) -> dict[str, Any]:
        titles, comments = self.thread_data()
        if n not in titles:
            raise LookupError(n)
        key = os.environ.get("WIRO_API_KEY", "")
        if not key:
            raise RuntimeError("WIRO_API_KEY is not set")  # shown to the client as a generic error
        title, body = titles[n]
        text = sm.thread_text(title, body, comments.get(n, []), None, harden=True)
        parsed = sm.parse(sm.call(key, text, "low").get("content"))
        if parsed is None:
            raise RuntimeError("the summary could not be produced")
        return {
            "problem": g.clean(str(parsed["problem"]), 600),
            "findings": [g.clean(str(f["claim"]), 400) for f in parsed["findings"]],
            "status": g.clean(str(parsed["status"]), 200),
            "next_step": g.clean(str(parsed["next_step"]), 400),
        }

    def fields(self, title: str, body: str) -> list[dict[str, Any]]:
        doc = ner_text(title, body)
        return [
            {"label": s.label, "text": g.clean(s.text(doc), 200), "rule": s.source}
            for s in self.extractor.extract(title, body)
        ]


def real_deps() -> Deps:
    r = Real()
    return Deps(
        search=r.search,
        duplicates=r.duplicates,
        summarize=r.summarize,
        labels=r.labels_model.predict,
        fields=r.fields,
    )
