"""Token classifier for the six issue entities (Phase 3.7).

The classifier is trained on SILVER labels (rules, `triage.ner.silver`) and judged on the GOLD set
in 3.8. Pieces, in the order the data flows:

  strip_headers   remove markdown heading lines (and map the spans), so the model cannot learn the
                  shortcut "the text right after `### System information` is a version / OS"
  token_labels    one BIO tag per token from character spans
  make_windows    cut a long token sequence into overlapping windows of at most `size` tokens
  decode_spans    turn per-token tags back into character spans
  train_tokcls / predict_spans   the PyTorch training loop and the sliding-window inference

BIO tags: `B-X` is the first token of an entity of type X, `I-X` a continuation, `O` outside.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

LABELS = ("VERSION", "OS", "RENDERER", "GPU", "ERROR_MESSAGE", "COMPONENT")
TAGS = ["O"] + [f"{p}-{label}" for label in LABELS for p in ("B", "I")]
TAG_ID = {t: i for i, t in enumerate(TAGS)}
Span = tuple[str, int, int]

_HEADING = re.compile(r"^#{1,6}[ \t]+.*(?:\n|\Z)", re.MULTILINE)


def strip_headers(text: str, spans: Sequence[Span]) -> tuple[str, list[Span]]:
    """Delete markdown heading lines. Spans inside a deleted line are dropped (the silver rules
    never put one there); the others are shifted by the amount removed before them."""
    cuts = [(m.start(), m.end()) for m in _HEADING.finditer(text)]
    if not cuts:
        return text, list(spans)
    out, last = [], 0
    for a, b in cuts:
        out.append(text[last:a])
        last = b
    out.append(text[last:])

    def shift(i: int) -> int:
        return i - sum(min(i, b) - a for a, b in cuts if i > a)

    kept = []
    for label, a, b in spans:
        if any(ca <= a and b <= cb for ca, cb in cuts):
            continue
        if any(a < cb and b > ca for ca, cb in cuts):
            raise ValueError("a span crosses a heading line")
        kept.append((label, shift(a), shift(b)))
    return "".join(out), kept


def token_labels(offsets: Sequence[tuple[int, int]], spans: Sequence[Span]) -> list[int]:
    """BIO tag id per token. A token belongs to a span if their character ranges overlap; the first
    such token is B, the rest I. Tokens with an empty range (special tokens) get -100 (ignored)."""
    tags = [TAG_ID["O"]] * len(offsets)
    for label, a, b in spans:
        first = True
        for i, (s, e) in enumerate(offsets):
            if e > s and s < b and e > a:
                tags[i] = TAG_ID[f"{'B' if first else 'I'}-{label}"]
                first = False
    return [t if e > s else -100 for t, (s, e) in zip(tags, offsets, strict=True)]


def make_windows(n: int, size: int, stride: int) -> list[tuple[int, int]]:
    """Token ranges [a, b) of at most `size` tokens; consecutive windows overlap by `stride`."""
    if n <= size:
        return [(0, n)]
    step = size - stride
    wins = []
    a = 0
    while True:
        b = min(a + size, n)
        wins.append((a, b))
        if b == n:
            return wins
        a += step


def decode_spans(
    text: str, offsets: Sequence[tuple[int, int]], tag_ids: Sequence[int]
) -> list[Span]:
    """Character spans from per-token tags. An I- tag with no open entity of its type starts one."""
    spans: list[Span] = []
    cur: list[Any] | None = None
    for (s, e), t in zip(offsets, tag_ids, strict=True):
        if e <= s:
            continue
        tag = TAGS[t] if t >= 0 else "O"
        if tag == "O":
            if cur:
                spans.append((cur[0], cur[1], cur[2]))
            cur = None
            continue
        kind, label = tag.split("-", 1)
        if kind == "I" and cur and cur[0] == label:
            cur[2] = e
        else:
            if cur:
                spans.append((cur[0], cur[1], cur[2]))
            cur = [label, s, e]
    if cur:
        spans.append((cur[0], cur[1], cur[2]))
    out = []
    for label, a, b in spans:  # trim whitespace that byte-level tokens carry
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((label, a, b))
    return out


def encode_windows(
    tok: Any,
    text: str,
    spans: Sequence[Span] | None,
    size: int = 512,
    stride: int = 128,
) -> list[dict[str, Any]]:
    """Tokenise a whole text (no truncation) and cut it into windows with [CLS] and [SEP].

    Each item has input_ids, labels (None without spans), offsets (character offsets of its
    tokens, (0, 0) for special tokens) and `tok_range` (the window's range in the full sequence).
    """
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]
    full = token_labels(offs, spans) if spans is not None else None
    cls, sep = tok.cls_token_id, tok.sep_token_id
    items = []
    for a, b in make_windows(len(ids), size - 2, stride):
        items.append(
            {
                "input_ids": [cls, *ids[a:b], sep],
                "labels": None if full is None else [-100, *full[a:b], -100],
                "offsets": [(0, 0), *offs[a:b], (0, 0)],
                "tok_range": (a, b),
            }
        )
    return items


def _collate(batch: list[dict[str, Any]], pad_id: int, device: str) -> dict[str, torch.Tensor]:
    n = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    for i, x in enumerate(batch):
        k = len(x["input_ids"])
        ids[i, :k] = torch.tensor(x["input_ids"])
        att[i, :k] = 1
        if x.get("labels") is not None:
            lab[i, :k] = torch.tensor(x["labels"])
    return {"input_ids": ids.to(device), "attention_mask": att.to(device), "labels": lab.to(device)}


def train_tokcls(
    items: list[dict[str, Any]],
    hf_id: str,
    seed: int,
    epochs: int = 2,
    lr: float = 3e-5,
    batch: int = 16,
    device: str = "cuda",
    log: Callable[[str], None] = print,
) -> tuple[Any, Any]:
    """Fine-tune a token classifier on windows from `encode_windows`. Returns (model, tokenizer).

    AdamW, 10% linear warm-up then linear decay, gradient clipping at 1.0, fp16 autocast.
    """
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForTokenClassification.from_pretrained(
        hf_id,
        num_labels=len(TAGS),
        id2label=dict(enumerate(TAGS)),
        label2id=TAG_ID,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(items) + batch - 1) // batch)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm))
    )
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    model.train()
    step, history = 0, []
    for epoch in range(epochs):
        order = rng.permutation(len(items))
        run = 0.0
        for k in range(0, len(order), batch):
            b = _collate([items[i] for i in order[k : k + batch]], tok.pad_token_id, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            loss = F.cross_entropy(
                logits.float().reshape(-1, len(TAGS)), b["labels"].reshape(-1), ignore_index=-100
            )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run += float(loss)
            if step % 200 == 0:
                log(f"epoch {epoch + 1} step {step}/{steps} loss {run / 200:.4f}")
                history.append(run / 200)
                run = 0.0
    model.eval()
    return model, tok


@torch.no_grad()
def predict_spans(
    model: Any, tok: Any, text: str, size: int = 512, stride: int = 128, device: str = "cuda"
) -> list[Span]:
    """Predicted character spans for one text: logits are averaged where windows overlap."""
    items = encode_windows(tok, text, None, size, stride)
    n = items[-1]["tok_range"][1]
    total = np.zeros((n, len(TAGS)), dtype=np.float64)
    count = np.zeros(n)
    offs: list[tuple[int, int]] = [(0, 0)] * n
    for it in items:
        ids = torch.tensor([it["input_ids"]], device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0]
        lg = torch.log_softmax(logits.float(), -1)[1:-1].cpu().numpy()
        a, b = it["tok_range"]
        total[a:b] += lg
        count[a:b] += 1
        offs[a:b] = it["offsets"][1:-1]
    pred = (total / np.maximum(count, 1)[:, None]).argmax(-1) if n else np.array([], dtype=int)
    return decode_spans(text, offs, pred.tolist())
