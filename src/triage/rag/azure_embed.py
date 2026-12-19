"""Embeddings from an Azure AI Foundry / Azure OpenAI deployment (text-embedding-3-small).

Credentials come from the environment (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY,
AZURE_OPENAI_EMBEDDING_DEPLOYMENT) and are never printed or logged. Only public docs text and
model-written questions are sent. Vectors are L2-normalised so the dot product is the cosine, as for
the local models. text-embedding-3-small returns 1,536 dimensions (no query instruction exists).
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
import numpy as np

API_VERSION = "2024-10-21"
BATCH = 64
MAX_CHARS = 24000  # about 6,000 tokens, well under the model's 8,191-token input limit


def settings() -> tuple[str, str, str]:
    try:
        endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
        key = os.environ["AZURE_OPENAI_API_KEY"]
        deployment = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]
    except KeyError as e:  # name only, never a value
        raise SystemExit(f"{e.args[0]} is not set") from None
    return endpoint, key, deployment


def request(texts: list[str], retries: int = 6) -> dict[str, Any]:
    endpoint, key, deployment = settings()
    url = f"{endpoint}/openai/deployments/{deployment}/embeddings?api-version={API_VERSION}"
    last = ""
    for attempt in range(retries):
        try:
            r = httpx.post(
                url,
                headers={"api-key": key, "Content-Type": "application/json"},
                json={"input": [t[:MAX_CHARS] for t in texts]},
                timeout=120,
            )
        except httpx.HTTPError as e:
            last = type(e).__name__
            time.sleep(2**attempt)
            continue
        if r.status_code == 200:
            out: dict[str, Any] = r.json()
            return out
        last = f"HTTP {r.status_code}"
        if r.status_code in (429, 500, 502, 503, 504):
            wait = float(r.headers.get("retry-after", 2**attempt))
            time.sleep(min(wait, 60))
            continue
        raise RuntimeError(f"embedding request failed: {last}")  # not retryable, no body printed
    raise RuntimeError(f"embedding request failed after {retries} tries: {last}")


def embed(texts: list[str], log_every: int = 20) -> tuple[np.ndarray, int]:
    """L2-normalised float32 vectors in input order, and the total tokens billed."""
    vecs: list[list[float]] = []
    tokens = 0
    for i in range(0, len(texts), BATCH):
        d = request(texts[i : i + BATCH])
        data = sorted(d["data"], key=lambda x: x["index"])
        vecs.extend(x["embedding"] for x in data)
        tokens += int(d.get("usage", {}).get("total_tokens", 0))
        if (i // BATCH + 1) % log_every == 0:
            print(f"  azure: {len(vecs)}/{len(texts)} texts, {tokens} tokens", flush=True)
    arr = np.asarray(vecs, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr, tokens
