"""Contrastive fine-tuning of a bi-encoder on known duplicate pairs (Phase 3.4).

The idea. A bi-encoder maps each issue to a vector; duplicates should be close, unrelated ones far.
Training shows the model a batch of (query, positive) pairs. For query i, its positive is the
right answer and every OTHER document in the batch is a wrong answer ("in-batch negatives"). Each
pair also brings one HARD negative: an issue that looks similar (same area, ranked high by the
zero-shot model) but is not a known duplicate. The loss is cross-entropy over the similarity scores:
push the positive's score up and all negatives' scores down (InfoNCE).

The trap: a "negative" may secretly be a duplicate of the query. Two queries from the same duplicate
group in one batch would punish the model for being right. So every document that belongs to the
query's own duplicate group (`comp` ids from the TRAINING pairs only) is masked out of that query's
softmax. Unmarked duplicates cannot be masked; they are label noise we cannot remove.

This file is pure torch/transformers and is pasted unchanged into the Kaggle notebook.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


def encode(net: Any, tok: Any, texts: list[str], max_len: int, device: str) -> torch.Tensor:
    """Unit-length mean-pooled vectors, with gradients (used in training)."""
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(
        device
    )
    return F.normalize(mean_pool(net(**enc).last_hidden_state, enc["attention_mask"]), dim=1)


def contrastive_loss(
    q: torch.Tensor,
    d: torch.Tensor,
    q_comp: torch.Tensor,
    d_comp: torch.Tensor,
    scale: float = 20.0,
) -> torch.Tensor:
    """InfoNCE with duplicate-group masking.

    q: (B, dim) query vectors. d: (D, dim) document vectors where document i (i < B) is the
    positive of query i; the rest are other positives and hard negatives. q_comp, d_comp: duplicate
    group ids (-1 = in no group). `scale` is 1/temperature (20 = temperature 0.05).
    """
    b = q.shape[0]
    sims = scale * (q @ d.T)
    in_group = (q_comp[:, None] == d_comp[None, :]) & (q_comp[:, None] >= 0)
    own = torch.zeros_like(in_group)
    own[torch.arange(b), torch.arange(b)] = True
    sims = sims.masked_fill(in_group & ~own, float("-inf"))
    return F.cross_entropy(sims, torch.arange(b, device=q.device))


def train_biencoder(
    texts: list[str],
    q: np.ndarray,
    pos: np.ndarray,
    pool: np.ndarray,
    comp: np.ndarray,
    hf_id: str,
    seed: int,
    epochs: int = 3,
    lr: float = 2e-5,
    batch: int = 32,
    scale: float = 20.0,
    max_len: int = 256,
    device: str = "cuda",
    log: Callable[[str], None] = print,
) -> tuple[Any, Any, list[float]]:
    """Fine-tune and return (net, tokenizer, loss per epoch).

    q, pos: row of each training pair's query and positive. pool: (pairs, M) rows of candidate hard
    negatives (-1 = empty); one is drawn at random per pair per epoch. comp: duplicate group id per
    issue row (-1 = none). Linear warm-up for 10% of the steps, then linear decay; AdamW; gradient
    clipping at 1.0. Nothing is selected on validation or test: every setting is fixed up front.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(hf_id)
    net = AutoModel.from_pretrained(hf_id).to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(q) / batch)
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm))
    )
    comp_t = torch.as_tensor(comp, device=device)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(q))
        total, n, t0 = 0.0, 0, time.time()
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            if len(idx) < 2:
                continue
            neg = np.array([rng.choice(pool[i][pool[i] >= 0]) for i in idx])
            doc_rows = np.concatenate([pos[idx], neg])
            qv = encode(net, tok, [texts[r] for r in q[idx]], max_len, device)
            dv = encode(net, tok, [texts[r] for r in doc_rows], max_len, device)
            loss = contrastive_loss(
                qv,
                dv,
                comp_t[torch.as_tensor(q[idx], device=device)],
                comp_t[torch.as_tensor(doc_rows, device=device)],
                scale,
            )
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
            n += len(idx)
        history.append(total / n)
        secs = time.time() - t0
        log(f"seed {seed} epoch {epoch + 1}/{epochs}: loss {history[-1]:.4f} ({secs:.0f}s)")
    return net.eval(), tok, history


@torch.no_grad()
def embed_with(
    net: Any,
    tok: Any,
    texts: list[str],
    max_len: int = 256,
    batch_size: int = 128,
    device: str = "cuda",
) -> np.ndarray:
    """Unit-length float32 vectors for all texts, in order (texts sorted by length for speed)."""
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.zeros((len(texts), net.config.hidden_size), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        out[idx] = encode(net, tok, [texts[i] for i in idx], max_len, device).float().cpu().numpy()
    return out
