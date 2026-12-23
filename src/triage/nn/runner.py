"""One entry point for a Phase 2 training run on Kaggle or Colab (and on a laptop for a smoke test).

The notebook only sets up the machine and calls `scripts/phase2/run.py`; every choice is a command
line argument, so the notebook never has to be edited or re-uploaded. Modes:

- search:  train before the search fold, validate on it, keep the best epoch (as E1 to E5).
- final:   train on ALL labelled history before the test period for a fixed number of epochs, keep
           the last epoch, score the test period once. Needs --confirm-final.
- --smoke: a few dozen rows of 128 tokens, one epoch, never touches the test period (final mode
           then scores search-fold validation rows). Its record has kind "smoke", no replay.

Heavy imports (torch, transformers, peft) happen inside the functions, so the pure helpers can be
tested and imported without them.
"""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path
from typing import Any

# attention and MLP projection layers that LoRA adapts, by model family (checked by name in tests)
LORA_TARGETS = {
    "modernbert": ["Wqkv", "Wo", "Wi"],
    "distilbert": ["q_lin", "k_lin", "v_lin", "out_lin", "lin1", "lin2"],
    "deberta": ["query_proj", "key_proj", "value_proj", "dense"],
}
EXPERIMENTS = {
    "search": "issue-triage/phase2-search",
    "final": "issue-triage/phase2-final",
    "smoke": "issue-triage/phase2-smoke",
}


def lora_targets(model_name: str) -> list[str]:
    low = model_name.lower()
    for family, names in LORA_TARGETS.items():
        if family in low:
            return names
    raise ValueError(f"no LoRA target modules known for {model_name}; add them to LORA_TARGETS")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 2 training run (writes a run record)")
    p.add_argument("--mode", choices=["search", "final"], required=True)
    p.add_argument("--model", default="answerdotai/ModernBERT-base", help="Hugging Face encoder")
    p.add_argument("--name", required=True, help="run name, e.g. f1-modernbert-s42")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=3, help="search mode only")
    p.add_argument("--area-weight-power", type=float, default=0.0)
    p.add_argument("--lr-encoder", type=float, default=None, help="default 3e-5, 3e-4 with LoRA")
    p.add_argument("--lora-rank", type=int, default=0, help="0 = full fine-tune")
    p.add_argument("--lora-alpha", type=int, default=None, help="default 2 x rank")
    p.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    p.add_argument("--out", type=Path, default=Path("..") / "runs")
    p.add_argument("--save-weights", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--confirm-final", action="store_true", help="required for the test period")
    p.add_argument(
        "--test-start",
        type=date.fromisoformat,
        default=None,
        help="final mode only: first day of the scored period (default: configs/nn_data.yaml). "
        "Training uses every labelled issue created before it. Used by the Phase 8.6 cycle.",
    )
    p.add_argument(
        "--test-end",
        type=date.fromisoformat,
        default=None,
        help="final mode only: first day AFTER the scored period (default: open-ended)",
    )
    a = p.parse_args(argv)
    if a.mode == "final" and not (a.confirm_final or a.smoke):
        p.error("final mode scores the test period once; pass --confirm-final to do it")
    if (a.test_start or a.test_end) and a.mode != "final":
        p.error("--test-start and --test-end only apply to final mode")
    if a.test_end and not a.test_start:
        p.error("--test-end needs --test-start")
    if a.lora_rank < 0:
        p.error("--lora-rank must be >= 0")
    return a


def kind_of(args: argparse.Namespace) -> str:
    return "smoke" if args.smoke else str(args.mode)


def train_settings(args: argparse.Namespace) -> Any:
    from triage.nn.loop import TrainSettings

    lr = args.lr_encoder
    if lr is None:
        lr = 3e-4 if args.lora_rank else 3e-5
    return TrainSettings(
        seed=args.seed,
        epochs=1 if args.smoke else args.epochs,
        patience=args.patience,
        lr_encoder=lr,
        area_weight_power=args.area_weight_power,
    )


def build_model(args: argparse.Namespace, n_areas: int) -> Any:
    """Encoder (optionally wrapped with LoRA adapters) plus the three heads."""
    from transformers import AutoModel

    from triage.nn.model import MultiHeadModel

    encoder = AutoModel.from_pretrained(args.model)
    hidden = encoder.config.hidden_size
    if args.lora_rank:
        from peft import LoraConfig, get_peft_model

        encoder = get_peft_model(
            encoder,
            LoraConfig(
                r=args.lora_rank,
                lora_alpha=args.lora_alpha or 2 * args.lora_rank,
                lora_dropout=0.05,
                target_modules=lora_targets(args.model),
            ),
        )
    return MultiHeadModel(encoder, hidden, n_areas=n_areas, pooling=args.pooling)


def count_params(model: Any) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


def weights_to_save(model: Any) -> dict[str, Any]:
    """Trainable tensors only when part of the model is frozen (LoRA: adapters + heads), else all.

    Floating-point tensors are stored in float16 on the CPU (half the size; export code casts back).
    """
    frozen = any(not p.requires_grad for p in model.parameters())
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    state = {}
    for name, tensor in model.state_dict().items():
        if frozen and name not in trainable:
            continue
        t = tensor.detach().cpu()
        state[name] = t.half() if t.is_floating_point() else t
    return state


def save_weights(path: Path, model: Any, meta: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "state": weights_to_save(model)}, path)


def merge_final_metrics(history: list[dict[str, float]], metrics: dict[str, float]) -> None:
    """Put the final scores into the last epoch row, so the record looks like a search record."""
    history[-1].update(metrics)


def run(args: argparse.Namespace) -> Path:
    import torch
    from transformers import AutoTokenizer

    from triage.nn.config import load_nn_config
    from triage.nn.encode import (
        area_names,
        encode_frame,
        final_frames,
        fold_frames,
        load_multitask_frame,
    )
    from triage.nn.loop import fit, fit_fixed, predict, score
    from triage.nn.record import build_record, write_run_record

    started_at = time.time()
    cfg = load_nn_config(Path("configs/nn_data.yaml"))
    cfg = cfg.model_copy(update={"tokenizer": args.model})
    if args.test_start:  # a retraining cycle: later cutoff, later scored period
        window = cfg.window.model_copy(
            update={"test_start": args.test_start, "test_end": args.test_end}
        )
        cfg = cfg.model_copy(update={"window": window})
    if args.smoke:  # short inputs: the point is to exercise every code path in a minute or two
        cfg = cfg.model_copy(update={"max_len": 128})
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    df = load_multitask_frame(cfg)
    areas = area_names(df)
    kind = kind_of(args)
    if args.mode == "final" and not args.smoke:
        train_df, eval_df = final_frames(df, cfg)  # the test period: used once, at the end
        split = {
            "train_start": str(cfg.train_start),
            "test_start": str(cfg.window.test_start),
            "test_end": str(cfg.window.test_end) if cfg.window.test_end else "open",
        }
    else:
        train_df, eval_df = fold_frames(df, cfg, cfg.search_fold)
        split = {"train_start": str(cfg.train_start), "val_start": str(cfg.search_fold)}
    if args.smoke:
        train_df, eval_df = train_df.tail(64), eval_df.head(32)
    train = encode_frame(train_df, tok, cfg, areas)
    evaluated = encode_frame(eval_df, tok, cfg, areas)
    print("train", len(train), "| evaluated", len(evaluated), "| kind", kind, flush=True)

    settings = train_settings(args)
    model = build_model(args, len(areas))
    counts = count_params(model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "|", counts, "|", settings.as_params(), flush=True)
    t0 = time.time()

    def show(epoch: int, row: dict[str, float]) -> None:
        extra = ""
        if "area_macro_f1" in row:
            extra = f" | val area macro-F1 {row['area_macro_f1']:.3f}"
        loss = row["train_loss_total"]
        print(f"epoch {epoch}: loss {loss:.4f}{extra} | {time.time() - t0:.0f}s", flush=True)

    pad = tok.pad_token_id
    if args.mode == "search":
        result = fit(model, train, evaluated, pad, settings, device, on_epoch=show)
        history = result.history
        best_epoch, stopped, logits = result.best_epoch, result.stopped_early, result.best_logits
    else:
        history = fit_fixed(model, train, pad, settings, device, on_epoch=show)
        logits = predict(model, evaluated, pad, device, mixed_precision=settings.mixed_precision)
        merge_final_metrics(history, score(logits, evaluated))
        best_epoch, stopped = settings.epochs, False

    params = (
        settings.as_params()
        | cfg.model_dump(mode="json")
        | {"pooling": args.pooling, "lora_rank": args.lora_rank, "mode": args.mode}
        | counts
    )
    record = build_record(
        run_name=args.name,
        experiment=EXPERIMENTS[kind],
        kind=kind,
        model_name=args.model,
        params=params,
        history=history,
        best_epoch=best_epoch,
        stopped_early=stopped,
        seed=settings.seed,
        areas=list(areas),
        n_train={
            "type": int(train.type_mask.sum()),
            "area": int(train.area_mask.sum()),
            "flags": len(train),
        },
        n_val=len(evaluated),
        split=split,
        started_at=started_at,
    )
    out = write_run_record(args.out / args.name, record, evaluated, logits)
    print("run record:", out, "| commit", record["git_commit"], "| dirty", record["git_dirty"])
    if args.save_weights:
        meta = {"model": args.model, "areas": list(areas), "pooling": args.pooling} | params
        save_weights(out / "weights.pt", model, meta)
        print("weights saved:", round((out / "weights.pt").stat().st_size / 1e6), "MB")
    return out


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))
