"""Sentence embeddings for duplicate retrieval, with plain `transformers` (no extra dependency).

A bi-encoder turns each issue into ONE vector, independently of any other issue. Retrieval is then
a dot product between the query vector and every earlier issue vector. Two choices differ by model:

* pooling: how the per-token vectors become one vector. `cls` takes the first token (BGE),
  `mean` averages the real tokens (MiniLM). Using the wrong one silently degrades quality.
* normalisation: vectors are scaled to length 1, so the dot product is the cosine similarity.

No instruction prefix is added: BGE's prefix is meant for short queries against long passages, and
here both sides are issues (symmetric similarity).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


@dataclass(frozen=True)
class EmbedModel:
    name: str
    hf_id: str
    pooling: str  # "cls" or "mean"
    dim: int


MODELS = {
    "minilm": EmbedModel("minilm", "sentence-transformers/all-MiniLM-L6-v2", "mean", 384),
    "bge-small": EmbedModel("bge-small", "BAAI/bge-small-en-v1.5", "cls", 384),
    "bge-base": EmbedModel("bge-base", "BAAI/bge-base-en-v1.5", "cls", 768),
}


def pool(hidden: torch.Tensor, mask: torch.Tensor, how: str) -> torch.Tensor:
    """(batch, tokens, dim) token vectors to (batch, dim), ignoring padding."""
    if how == "cls":
        return hidden[:, 0]
    if how == "mean":
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
    raise ValueError("pooling must be 'cls' or 'mean'")


@torch.no_grad()
def embed(
    texts: list[str],
    model: EmbedModel,
    max_len: int = 256,
    batch_size: int = 32,
    cache: Path | None = None,
    log_every: int = 20,
) -> np.ndarray:
    """L2-normalised float32 embeddings, in the order of `texts`.

    Texts are processed longest-first-sorted by length so batches pad little. With `cache`, finished
    chunks are saved and a restarted run continues where it stopped (a full run takes a long time
    on CPU).
    """
    tok = AutoTokenizer.from_pretrained(model.hf_id)
    net = AutoModel.from_pretrained(model.hf_id).eval()
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.zeros((len(texts), model.dim), dtype=np.float32)
    done = np.zeros(len(texts), dtype=bool)
    if cache is not None and cache.exists():
        saved = np.load(cache)
        out, done = saved["vectors"], saved["done"]
    todo = [i for i in order if not done[i]]
    t0, n_batches = time.time(), 0
    for start in range(0, len(todo), batch_size):
        idx = todo[start : start + batch_size]
        enc = tok(
            [texts[i] for i in idx],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        hidden = net(**enc).last_hidden_state
        vec = torch.nn.functional.normalize(
            pool(hidden, enc["attention_mask"], model.pooling), dim=1
        )
        out[idx] = vec.numpy().astype(np.float32)
        done[idx] = True
        n_batches += 1
        if n_batches % log_every == 0:
            rate = (start + len(idx)) / (time.time() - t0)
            left = (len(todo) - start - len(idx)) / rate
            print(
                f"  {model.name}: {done.sum()}/{len(texts)} "
                f"({rate:.0f}/s, ~{left / 60:.0f} min left)",
                flush=True,
            )
            if cache is not None and n_batches % (log_every * 25) == 0:
                np.savez(cache, vectors=out, done=done)
    if cache is not None:
        np.savez(cache, vectors=out, done=done)
    return out
