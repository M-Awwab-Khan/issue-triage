"""Plain-PyTorch training loop for the Phase 2 multi-head model.

Pieces, in the order a run uses them:
    make_optimizer       AdamW with a smaller learning rate for the encoder than for the new heads
    linear_warmup_decay  learning-rate schedule: rise from 0, then fall linearly back to 0
    train_one_epoch      forward, masked loss, backward, clip, optimizer and scheduler step
    predict              logits for every row of a set, in the set's own row order
    score                point metrics for the three heads (cheap, used after every epoch)
    EarlyStopper         remembers the best epoch and says when to stop
    fit                  the epoch loop that ties them together and restores the best weights

Nothing here reads the test period: the caller decides which sets to pass in.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from triage.eval.metrics import confusion_matrix, macro_f1_from_confusion
from triage.eval.multilabel import evaluate_multilabel
from triage.nn.dataset import IssueDataset, collate
from triage.nn.decode import area_prediction, flag_prediction
from triage.nn.encode import FLAGS, TYPES, EncodedSet
from triage.nn.model import LossWeights, MultiHeadModel, area_pos_weight, multitask_loss


@dataclass(frozen=True)
class TrainSettings:
    """Every knob of a run. Recorded with the run, so nothing is hidden in a notebook cell."""

    seed: int = 42
    epochs: int = 4
    batch_size: int = 16
    lr_encoder: float = 3e-5
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    grad_clip: float = 1.0
    patience: int = 2
    select_on: str = "area"  # "area", "type" or "mean" (of the two macro-F1 scores)
    mixed_precision: bool = True  # only has an effect on a GPU
    loss_weights: LossWeights = field(default_factory=LossWeights)
    # E5: weight the positives of each area by (negatives / positives) ** power, capped. 0 = off.
    area_weight_power: float = 0.0
    area_weight_max: float = 20.0

    def as_params(self) -> dict[str, object]:
        out = asdict(self)
        out["loss_weights"] = asdict(self.loss_weights)
        return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (legacy seeding is what third-party code reads)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --- optimizer and schedule ---------------------------------------------------------------------


def make_optimizer(model: MultiHeadModel, s: TrainSettings) -> AdamW:
    """Four parameter groups: (encoder, heads) x (with weight decay, without).

    Biases and normalisation weights get no weight decay: they are not "big weight matrices" that
    need shrinking, and decaying them tends to hurt.
    """

    def split(module: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        decay: list[nn.Parameter] = []
        plain: list[nn.Parameter] = []
        for name, p in module.named_parameters():
            if not p.requires_grad:  # frozen (E0 frozen embeddings, LoRA base weights)
                continue
            (plain if p.ndim < 2 or "bias" in name else decay).append(p)
        return decay, plain

    enc_decay, enc_plain = split(model.encoder)
    head_decay: list[nn.Parameter] = []
    head_plain: list[nn.Parameter] = []
    for head in (model.type_head, model.area_head, model.flag_head):
        d, p = split(head)
        head_decay += d
        head_plain += p
    groups = [
        {"params": enc_decay, "lr": s.lr_encoder, "weight_decay": s.weight_decay},
        {"params": enc_plain, "lr": s.lr_encoder, "weight_decay": 0.0},
        {"params": head_decay, "lr": s.lr_head, "weight_decay": s.weight_decay},
        {"params": head_plain, "lr": s.lr_head, "weight_decay": 0.0},
    ]
    return AdamW([g for g in groups if g["params"]])


def linear_warmup_decay(optimizer: AdamW, total_steps: int, warmup_steps: int) -> LambdaLR:
    """Multiplier on each group's learning rate: 0 -> 1 over the warm-up, then 1 -> 0 linearly."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return LambdaLR(optimizer, factor)


# --- one epoch, prediction ----------------------------------------------------------------------


def _to(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def make_loader(
    data: EncodedSet, pad_id: int, batch_size: int, *, shuffle: bool, seed: int = 0
) -> DataLoader[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)  # the shuffle order is part of the seed
    return DataLoader(
        IssueDataset(data),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen if shuffle else None,
        collate_fn=lambda items: collate(items, pad_id=pad_id),
    )


def train_one_epoch(
    model: MultiHeadModel,
    loader: DataLoader[dict[str, torch.Tensor]],
    optimizer: AdamW,
    scheduler: LambdaLR,
    s: TrainSettings,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    pos_weight: torch.Tensor | None = None,
) -> dict[str, float]:
    """One pass over the training set. Returns the mean loss (total and per head) for logging."""
    model.train()
    use_amp = scaler.is_enabled()
    sums = {"total": 0.0, "type": 0.0, "area": 0.0, "flags": 0.0}
    n_batches = 0
    for raw in loader:
        batch = _to(raw, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(batch["input_ids"], batch["attention_mask"])
        # the loss is computed in float32 even under mixed precision: log-probabilities are fragile
        loss, parts = multitask_loss(
            {k: v.float() for k, v in logits.items()}, batch, s.loss_weights, pos_weight
        )
        scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
        scaler.unscale_(
            optimizer
        )  # gradients back to their true size, so the clip threshold is real
        nn.utils.clip_grad_norm_(model.parameters(), s.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        sums["total"] += float(loss.detach())
        for k, v in parts.items():
            sums[k] += v
        n_batches += 1
    return {k: v / max(1, n_batches) for k, v in sums.items()}


@torch.no_grad()
def predict(
    model: MultiHeadModel,
    data: EncodedSet,
    pad_id: int,
    device: torch.device,
    *,
    batch_size: int = 64,
    mixed_precision: bool = False,
) -> dict[str, np.ndarray]:
    """Raw logits for every row; row i of the result is row i of `data` (batch order undone)."""
    model.eval()
    loader = make_loader(data, pad_id, batch_size, shuffle=False)
    out = {
        "type": np.zeros((len(data), len(TYPES)), dtype=np.float32),
        "area": np.zeros((len(data), len(data.areas)), dtype=np.float32),
        "flags": np.zeros((len(data), len(FLAGS)), dtype=np.float32),
    }
    use_amp = mixed_precision and device.type == "cuda"
    for raw in loader:
        batch = _to(raw, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(batch["input_ids"], batch["attention_mask"])
        rows = raw["index"].numpy()
        for k in out:
            out[k][rows] = logits[k].float().cpu().numpy()
    return out


# --- scoring ------------------------------------------------------------------------------------


def score(
    logits: dict[str, np.ndarray],
    data: EncodedSet,
    heads: tuple[str, ...] = ("type", "area", "flags"),
) -> dict[str, float]:
    """Point metrics per head on the rows that have a label for it. No intervals (see below).

    type: macro-F1 over the four types (rows with a type label only).
    area: macro-F1 over areas present, micro-F1 and precision@1 (rows with an area label only).
    flags: macro-F1 over the four flags (all rows).
    Intervals (week bootstrap) are computed once at the end of a run, not after every epoch.
    A model without a flags head (`heads` without "flags") gets no flags score.
    """
    out: dict[str, float] = {}
    tm = data.type_mask
    true_t = [TYPES[i] for i in data.type_label[tm]]
    pred_t = [TYPES[i] for i in logits["type"][tm].argmax(axis=1)]
    conf = confusion_matrix(true_t, pred_t, TYPES)
    out["type_macro_f1"] = float(macro_f1_from_confusion(conf))
    out["type_accuracy"] = float(np.trace(conf) / max(1, conf.sum()))

    am = data.area_mask
    pred_a, top = area_prediction(logits["area"][am])
    area_eval = evaluate_multilabel(
        data.area_labels[am] > 0.5, pred_a, top, data.areas, groups=data.groups[am], n_boot=100
    )
    out["area_macro_f1"] = area_eval.macro_f1
    out["area_micro_f1"] = area_eval.micro_f1
    out["area_p_at_1"] = area_eval.p_at_1

    if "flags" not in heads:
        return out
    pred_f, top_f = flag_prediction(logits["flags"])
    flag_eval = evaluate_multilabel(
        data.flag_labels > 0.5,
        pred_f,
        top_f,
        FLAGS,
        groups=data.groups,
        n_boot=100,
    )
    out["flags_macro_f1"] = flag_eval.macro_f1
    return out


def selection_value(metrics: dict[str, float], select_on: str) -> float:
    if select_on == "area":
        return metrics["area_macro_f1"]
    if select_on == "type":
        return metrics["type_macro_f1"]
    if select_on == "mean":
        return (metrics["area_macro_f1"] + metrics["type_macro_f1"]) / 2.0
    raise ValueError(f"select_on must be area, type or mean, not {select_on!r}")


# --- early stopping -----------------------------------------------------------------------------


class EarlyStopper:
    """Tracks the best value seen. `update` returns True when the epoch is a new best."""

    def __init__(self, patience: int) -> None:
        if patience < 1:
            raise ValueError("patience must be at least 1")
        self.patience = patience
        self.best = -np.inf
        self.best_epoch = -1
        self._since_best = 0

    def update(self, value: float, epoch: int) -> bool:
        if value > self.best:
            self.best, self.best_epoch, self._since_best = value, epoch, 0
            return True
        self._since_best += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self._since_best >= self.patience


# --- the loop -----------------------------------------------------------------------------------


@dataclass
class FitResult:
    history: list[dict[str, float]]  # one row per epoch: train losses and validation metrics
    best_epoch: int  # 1-based
    best_value: float
    best_logits: dict[str, np.ndarray]  # validation logits of the best epoch
    stopped_early: bool


def _prepare(
    model: MultiHeadModel, train: EncodedSet, pad_id: int, s: TrainSettings, device: torch.device
) -> tuple[
    DataLoader[dict[str, torch.Tensor]],
    AdamW,
    LambdaLR,
    torch.amp.GradScaler,
    bool,
    torch.Tensor | None,
]:
    """What `fit` and `fit_fixed` share: seed, loader, optimizer, schedule, scaler, weights."""
    set_seed(s.seed)
    model.to(device)
    loader = make_loader(train, pad_id, s.batch_size, shuffle=True, seed=s.seed)
    total_steps = s.epochs * len(loader)
    optimizer = make_optimizer(model, s)
    scheduler = linear_warmup_decay(optimizer, total_steps, int(s.warmup_fraction * total_steps))
    use_amp = s.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pos_weight = None
    if s.area_weight_power > 0:  # from the training rows only, never from validation
        pos_weight = area_pos_weight(
            train.area_labels, train.area_mask, s.area_weight_power, s.area_weight_max
        ).to(device)
    return loader, optimizer, scheduler, scaler, use_amp, pos_weight


def fit(
    model: MultiHeadModel,
    train: EncodedSet,
    val: EncodedSet,
    pad_id: int,
    s: TrainSettings,
    device: torch.device,
    on_epoch: Callable[[int, dict[str, float]], None] | None = None,
) -> FitResult:
    """Train for up to `s.epochs`, evaluate on `val` after each epoch, keep the best epoch.

    The model ends with the weights of the best epoch (not the last one). `val` is only used to pick
    that epoch; it is the search fold, never the test period.
    """
    loader, optimizer, scheduler, scaler, use_amp, pos_weight = _prepare(
        model, train, pad_id, s, device
    )

    stopper = EarlyStopper(s.patience)
    started = time.time()
    best_state: dict[str, torch.Tensor] = {}
    best_logits: dict[str, np.ndarray] = {}
    history: list[dict[str, float]] = []
    for epoch in range(1, s.epochs + 1):
        losses = train_one_epoch(model, loader, optimizer, scheduler, s, device, scaler, pos_weight)
        logits = predict(model, val, pad_id, device, mixed_precision=use_amp)
        metrics = score(logits, val)
        row = {"epoch": float(epoch), "elapsed_s": time.time() - started}
        row |= {f"train_loss_{k}": v for k, v in losses.items()} | metrics
        history.append(row)
        if on_epoch is not None:
            on_epoch(epoch, row)
        if stopper.update(selection_value(metrics, s.select_on), epoch):
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_logits = logits
        if stopper.should_stop:
            break
    model.load_state_dict(best_state)
    return FitResult(
        history=history,
        best_epoch=stopper.best_epoch,
        best_value=float(stopper.best),
        best_logits=best_logits,
        stopped_early=len(history) < s.epochs,
    )


def fit_fixed(
    model: MultiHeadModel,
    train: EncodedSet,
    pad_id: int,
    s: TrainSettings,
    device: torch.device,
    on_epoch: Callable[[int, dict[str, float]], None] | None = None,
) -> list[dict[str, float]]:
    """Train for exactly `s.epochs` and keep the LAST epoch. No validation, no early stopping.

    Used for the final run on all history before the test period: there is no validation fold left
    to pick an epoch on, and the test period must never be used for that. The number of epochs is
    fixed beforehand from the search. Returns the per-epoch training losses.
    """
    loader, optimizer, scheduler, scaler, _, pos_weight = _prepare(model, train, pad_id, s, device)
    started = time.time()
    history: list[dict[str, float]] = []
    for epoch in range(1, s.epochs + 1):
        losses = train_one_epoch(model, loader, optimizer, scheduler, s, device, scaler, pos_weight)
        row = {"epoch": float(epoch), "elapsed_s": time.time() - started}
        row |= {f"train_loss_{k}": v for k, v in losses.items()}
        history.append(row)
        if on_epoch is not None:
            on_epoch(epoch, row)
    return history
