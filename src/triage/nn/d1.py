"""System One arm: LiquidAI/d1-omni-600M, asked two questions per issue.

d1 is a "decision model": it reads a state (here the issue title and body) plus named questions and
answers each with a probability distribution over options, without writing any text. Two things in
the model's own code shape this module (docs/results.md, probe entry):

- its public methods are `@torch.no_grad()` and end in `.tolist()`, so they cannot be trained. This
  module keeps a copy of the model's `_forward` that returns the option logits as tensors.
- every question is a separate row that re-runs the whole trunk over the issue, so 33 questions
  cost 33 passes (0.84 s per issue on a T4). We ask two: one `choice` over the 28 areas and one over
  the four types. Flags are not asked, so this arm has no flags head (`heads` in the run record).

The area answer is a single choice, so the arm predicts one area per issue. Its area "logits"
are the log-probabilities of the 28 options; under the repository's area rule (sigmoid >= 0.5,
top area always included, `triage.nn.decode`) that reduces to "the most probable area".

Everything that touches the remote code takes the model and its module as arguments, so the
logic is tested with small stand-ins (tests/test_d1.py) and only the real loading needs the model.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from triage.nn.encode import TYPES

D1_MODEL = "LiquidAI/d1-omni-600M"
D1_REVISION = "02b55d7076f15129e59ab3f94783f32c4b088674"  # pinned: the remote code is third-party
BODY_CHARS = 3000
HEADS = ("type", "area")  # this arm has no flags head
TYPE_CRITERIA = {
    "bug": "Something is broken or behaves wrongly",
    "discussion": "A question, proposal or open-ended discussion",
    "documentation": "A problem or request about the documentation",
    "enhancement": "A request for a new feature or improvement",
}
SECRET_NAMES = (
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "R2_ACCOUNT_ID",
    "GITHUB_TOKEN",
    "WIRO_API_KEY",
)


# --- questions and targets (pure) ----------------------------------------------------------------


def option_names(areas: Sequence[str]) -> list[str]:
    """Option names for the area question: the label without its `topic:` prefix."""
    names = [a.removeprefix("topic:") for a in areas]
    if len(set(names)) != len(names):
        raise ValueError("area names are not unique after removing the prefix")
    return names


def build_questions(areas: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The two questions. Option order is the order of `areas` and of `TYPES`."""
    return {
        "area": {
            "type": "choice",
            "instructions": "Which area of the project does this GitHub issue belong to?",
            "criteria": {n: a for n, a in zip(option_names(areas), areas, strict=True)},
        },
        "type": {
            "type": "choice",
            "instructions": "What kind of issue is this?",
            "criteria": {t: TYPE_CRITERIA[t] for t in TYPES},
        },
    }


def make_state(title: object, body: object, limit: int = BODY_CHARS) -> dict[str, str]:
    """What the model reads: the title and the original body (cut at `limit` characters)."""
    return {
        "title": "" if title is None else str(title),
        "body": ("" if body is None else str(body))[:limit],
    }


def soft_area_target(area_labels: np.ndarray) -> np.ndarray:
    """One row per issue: probability 1/k on each of its k areas (all zeros when it has none)."""
    y = (area_labels > 0.5).astype(np.float32)
    k = y.sum(axis=1, keepdims=True)
    return np.asarray(y / np.maximum(k, 1.0), dtype=np.float32)


def choice_loss(z: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the option distribution against a (soft) target, in float32."""
    return -(target.float() * torch.log_softmax(z.float(), dim=-1)).sum()


def refuse_secrets_in_environment(environ: dict[str, str] | None = None) -> None:
    """Third-party code is about to run: no known secret may be in the environment."""
    import os

    env = os.environ if environ is None else environ
    present = [n for n in SECRET_NAMES if env.get(n)]
    if present:
        raise RuntimeError(f"remove {present} from the environment before loading the model")


# --- the model's own code, as tensors ------------------------------------------------------------


def load_model(device: str = "cuda") -> Any:
    """The pinned revision in float16 (the model card advises against bfloat16)."""
    from transformers import AutoModel

    refuse_secrets_in_environment()
    model = AutoModel.from_pretrained(
        D1_MODEL, revision=D1_REVISION, trust_remote_code=True, dtype=torch.float16
    )
    return model.to(device).eval()


def remote_module(model: Any) -> ModuleType:
    return sys.modules[type(model).__module__]


def make_rows(model: Any, mod: Any, state: Any, questions: Sequence[dict[str, Any]]) -> list[tuple]:  # type: ignore[type-arg]
    """(prefix, ids, markers, question, calibrate) per question, built by the model's own code."""
    qs = [mod.as_question(q) for q in questions]
    length = model.config.max_length
    seqs = [mod.encode(model.tokenizer, state, q, length, None, False) for q in qs]
    return [(None, ids, markers, q, True) for q, (ids, markers) in zip(qs, seqs, strict=True)]


def row_logits(model: Any, mod: Any, rows: Sequence[tuple]) -> list[torch.Tensor]:  # type: ignore[type-arg]
    """The option logits of every row. This is d1's `_forward` for text rows, minus no_grad and
    minus `.tolist()`, so a loss can be taken on the result and gradients reach the adapters."""
    dev = model.device
    seqs = [model.encoder.embed_tokens(torch.tensor(r[1], device=dev)) for r in rows]
    lens = [len(r[1]) for r in rows]
    h = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    pad = torch.arange(h.shape[1], device=dev)[None] < torch.tensor(lens, device=dev)[:, None]
    h = model.encoder(h, pad, torch.zeros(len(rows), dtype=torch.long, device=dev))
    k = max(len(r[2]) for r in rows)
    pos = torch.zeros(len(rows), k, dtype=torch.long, device=dev)
    msk = torch.zeros(len(rows), k, dtype=torch.bool, device=dev)
    for i, r in enumerate(rows):
        pos[i, : len(r[2])] = torch.tensor(r[2], device=dev)
        msk[i, : len(r[2])] = True
    qtype = torch.tensor([mod.QTYPES[r[3].type] for r in rows], device=dev)
    z = model.head(h, pad, pos, msk, qtype)
    return [zi[: r[3].options] for zi, r in zip(z, rows, strict=True)]


# --- LoRA ----------------------------------------------------------------------------------------


def lora_target_names(model: nn.Module) -> list[str]:
    """Full names of the linear layers of the text trunk and the decision head (no vision/audio)."""
    return [
        n
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and n.startswith(("encoder.", "head."))
    ]


def wrap_lora(model: nn.Module, rank: int, alpha: int, dropout: float = 0.05) -> nn.Module:
    """Inject LoRA adapters in place and freeze the rest. Call once on a freshly loaded model."""
    from peft import LoraConfig, get_peft_model

    if any("lora_" in n for n, _ in model.named_parameters()):
        raise RuntimeError("the model already has adapters; load it again")
    names = lora_target_names(model)
    if not names:
        raise RuntimeError("no linear layers found for LoRA")
    wrapped = get_peft_model(
        model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=names)
    )
    for p in model.parameters():  # the gradient scaler cannot unscale float16 gradients
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return wrapped


# --- training ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class D1Settings:
    seed: int = 42
    epochs: int = 1
    lr: float = 2e-4
    lora_rank: int = 16
    lora_alpha: int = 32
    micro_batch: int = 2  # issues per forward/backward (each issue is two rows of ~1k tokens)
    accum: int = 4  # micro-batches per optimizer step: 8 issues per step
    warmup_fraction: float = 0.1
    grad_clip: float = 1.0
    max_train: int = 16000  # issues used per epoch (random subset of all labelled history)
    max_minutes: float = 150.0  # safety stop; the schedule is planned for the full subset

    def as_params(self) -> dict[str, object]:
        return asdict(self)


def _batches(items: np.ndarray, size: int) -> list[np.ndarray]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def train(
    model: Any,
    mod: Any,
    df: pd.DataFrame,
    areas: Sequence[str],
    s: D1Settings,
    *,
    on_step: Callable[[int, int, float], None] | None = None,
) -> dict[str, float]:
    """Train every parameter that requires a gradient (the adapters) on the rows of `df`.

    Loss per issue: cross-entropy of the area choice against a uniform distribution over its true
    areas (if it has any) plus cross-entropy of the type choice (if it has one). A missing label is
    left out of the loss, as in the multi-head model. Returns mean losses and step counts.
    """
    from triage.nn.encode import label_set
    from triage.nn.loop import linear_warmup_decay, set_seed

    set_seed(s.seed)
    labels = label_set(df, areas)
    area_target = soft_area_target(labels.area_labels)
    states = [make_state(t, b) for t, b in zip(df["title"], df["body"], strict=True)]
    questions = build_questions(areas)
    q_area, q_type = questions["area"], questions["type"]
    rng = np.random.default_rng(s.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("nothing to train: no parameter requires a gradient")
    opt = torch.optim.AdamW(params, lr=s.lr, weight_decay=0.0)
    n_use = min(len(df), s.max_train)
    micro = math.ceil(n_use / s.micro_batch)
    total_steps = max(1, math.ceil(micro / s.accum)) * s.epochs
    sched = linear_warmup_decay(opt, total_steps, round(s.warmup_fraction * total_steps))
    device = model.device
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sums = {"total": 0.0, "area": 0.0, "type": 0.0}
    first = np.random.default_rng(s.seed).permutation(len(df))[:n_use]  # the first epoch's issues
    n_micro = step = 0
    started = time.time()
    stopped_by_time = False
    model.train()
    for _epoch in range(s.epochs):
        order = rng.permutation(len(df))[:n_use]
        opt.zero_grad(set_to_none=True)
        for chunk in _batches(order, s.micro_batch):
            rows, kinds, targets = [], [], []
            for r in chunk:
                if labels.area_mask[r]:
                    rows += make_rows(model, mod, states[r], [q_area])
                    kinds.append("area")
                    targets.append(torch.tensor(area_target[r]))
                if labels.type_mask[r]:
                    rows += make_rows(model, mod, states[r], [q_type])
                    kinds.append("type")
                    targets.append(torch.tensor(int(labels.type_label[r])))
            if not rows:
                continue
            zs = row_logits(model, mod, rows)
            parts: dict[str, list[torch.Tensor]] = {"area": [], "type": []}
            for z, kind, t in zip(zs, kinds, targets, strict=True):
                if kind == "area":
                    parts["area"].append(choice_loss(z, t.to(z.device)))
                else:
                    onehot = torch.zeros(z.shape[0], device=z.device)
                    onehot[int(t)] = 1.0
                    parts["type"].append(choice_loss(z, onehot))
            loss_area = torch.stack(parts["area"]).mean() if parts["area"] else z.new_zeros(())
            loss_type = torch.stack(parts["type"]).mean() if parts["type"] else z.new_zeros(())
            loss = (loss_area.float() + loss_type.float()) / s.accum
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            sums["total"] += float(loss.detach()) * s.accum
            sums["area"] += float(loss_area.detach())
            sums["type"] += float(loss_type.detach())
            n_micro += 1
            if n_micro % s.accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(params, s.grad_clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if on_step:
                    on_step(step, total_steps, sums["total"] / n_micro)
                if time.time() - started > s.max_minutes * 60:
                    stopped_by_time = True
                    break
        if stopped_by_time:
            break
    return {
        "train_loss_total": sums["total"] / max(1, n_micro),
        "train_loss_area": sums["area"] / max(1, n_micro),
        "train_loss_type": sums["type"] / max(1, n_micro),
        "steps_done": float(step),
        "steps_planned": float(total_steps),
        "issues_used": float(n_use),
        "n_area_train": float(labels.area_mask[first].sum()),
        "n_type_train": float(labels.type_mask[first].sum()),
        "stopped_by_time": float(stopped_by_time),
    }


# --- prediction ----------------------------------------------------------------------------------


@torch.no_grad()
def predict(
    model: Any,
    mod: Any,
    df: pd.DataFrame,
    areas: Sequence[str],
    *,
    batch_issues: int = 4,
    on_batch: Callable[[int, int], None] | None = None,
) -> dict[str, np.ndarray]:
    """Logits per row of `df`: type (option logits), area (log-probabilities), flags (NaN)."""
    model.eval()
    questions = build_questions(areas)
    q_area, q_type = questions["area"], questions["type"]
    n = len(df)
    out = {
        "type": np.zeros((n, len(TYPES)), dtype=np.float32),
        "area": np.zeros((n, len(areas)), dtype=np.float32),
        "flags": np.full((n, 4), np.nan, dtype=np.float32),  # not asked: recorded as missing
    }
    states = [make_state(t, b) for t, b in zip(df["title"], df["body"], strict=True)]
    for start in range(0, n, batch_issues):
        idx = range(start, min(n, start + batch_issues))
        rows = []
        for r in idx:
            rows += make_rows(model, mod, states[r], [q_area])
            rows += make_rows(model, mod, states[r], [q_type])
        zs = row_logits(model, mod, rows)
        for j, r in enumerate(idx):
            out["area"][r] = torch.log_softmax(zs[2 * j].float(), dim=-1).cpu().numpy()
            out["type"][r] = zs[2 * j + 1].float().cpu().numpy()
        if on_batch:
            on_batch(min(n, start + batch_issues), n)
    return out
