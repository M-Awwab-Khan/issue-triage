"""Phase 4.6c: the three real read-only tools, built from local data (nothing is fetched here).

  - `search_docs`: the 4.5 retrieval (bge-base with the query instruction, cosine, top 5 chunks);
    returns the chunks and the top-1 score that the abstain gate uses;
  - `find_duplicates`: similar closed issues from the 4.4b index (bge-base, no instruction, because
    both sides are issues). The fine-tuned duplicate model of Phase 3 is not on this machine, so
    this is a similar-issue search and is reported as that (decisions.md, 4.6 amendment);
  - `summarize_thread`: the Phase 3 summariser on one issue thread, with delimiter hardening.

`Embedder` loads the embedding model once; calls are serialised with a lock because the evaluation
runs a few agent runs at the same time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from triage.agent.graph import Tool, ToolResult
from triage.dedup.embed import MODELS, pool
from triage.rag import retrieve as rt
from triage.threads import summarize as sm

BGE_PREFIX = "Represent this sentence for searching relevant passages: "
SNIPPET = 250
TOP = 5


class Embedder:
    """bge-base, CLS pooling, L2-normalised, loaded once."""

    def __init__(self) -> None:
        m = MODELS["bge-base"]
        self.tok = AutoTokenizer.from_pretrained(m.hf_id)
        self.net = AutoModel.from_pretrained(m.hf_id).eval()
        self.lock = threading.Lock()

    @torch.no_grad()
    def __call__(self, text: str, instruction: bool) -> np.ndarray:
        t = (BGE_PREFIX if instruction else "") + text
        with self.lock:
            enc = self.tok([t], truncation=True, max_length=512, return_tensors="pt")
            h = self.net(**enc).last_hidden_state
            v = torch.nn.functional.normalize(pool(h, enc["attention_mask"], "cls"), dim=1)
        return v[0].numpy().astype(np.float32)


def search_docs_tool(
    embed: Callable[[str, bool], np.ndarray],
    chunks: list[dict[str, Any]],
    vectors: np.ndarray,
) -> Tool:
    def run(args: dict[str, Any]) -> ToolResult:
        q = embed(str(args["query"]), True)
        sc = rt.dense_scores(q[None, :], vectors)[0]
        top = [int(j) for j in np.argsort(-sc)[:TOP]]
        found = [chunks[j] for j in top]
        lines = [
            f"- {' > '.join(c['headings'])}: {' '.join(c['text'].split())[:SNIPPET]}" for c in found
        ]
        text = f"top score {sc[top[0]]:.2f}\n" + "\n".join(lines)
        return ToolResult(text, chunks=found, score=float(sc[top[0]]))

    return run


def find_duplicates_tool(
    embed: Callable[[str, bool], np.ndarray],
    issues: list[dict[str, Any]],
    vectors: np.ndarray,
) -> Tool:
    def run(args: dict[str, Any]) -> ToolResult:
        q = embed(str(args["query"]), False)
        sc = rt.dense_scores(q[None, :], vectors)[0]
        top = [int(j) for j in np.argsort(-sc)[:TOP]]
        lines = [
            f"- #{issues[j]['issue_number']} (similarity {sc[j]:.2f}): "
            f"{' '.join(str(issues[j]['text']).split())[:SNIPPET]}"
            for j in top
        ]
        return ToolResult("\n".join(lines))

    return run


def summarize_thread_tool(
    titles: dict[int, tuple[str, str]],
    comments: dict[int, list[dict[str, Any]]],
    summarise: Callable[[str], dict[str, Any]],
) -> Tool:
    """`titles` maps issue number to (title, body); `summarise` calls the model on the thread text
    and returns the parsed summary or an {"error": ...} record."""

    def run(args: dict[str, Any]) -> ToolResult:
        n = int(args["issue_number"])
        if n not in titles:
            return ToolResult("", error=f"issue {n} does not exist in the local data")
        title, body = titles[n]
        text = sm.thread_text(title, body, comments.get(n, []), None, harden=True)
        rep = summarise(text)
        parsed = sm.parse(rep.get("content"))
        if parsed is None:
            return ToolResult("", error="the summary could not be produced")
        finds = "; ".join(f["claim"] for f in parsed["findings"])
        return ToolResult(
            f"problem: {parsed['problem']} findings: {finds} status: {parsed['status']} "
            f"next step: {parsed['next_step']}"
        )

    return run
