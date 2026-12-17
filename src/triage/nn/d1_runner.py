"""One entry point for the d1 System One arm on Kaggle (zero-shot or LoRA), writing a run record.

Same rules as `triage.nn.runner`: `--mode search` trains before the search fold and scores it,
`--mode final` trains on all labelled history before the test period and scores the test period
once (needs `--confirm-final`), `--smoke` is a minute-scale check that never reads the test
period and writes a record that cannot be replayed. Methods:

- zeroshot: no training; d1 answers the two questions as shipped.
- lora:     rank-16 adapters on the trunk and the decision head, one epoch over a random subset.

The record has `heads = [type, area]` (no flags question is asked), so replay logs no flags metrics.
Heavy imports happen inside the functions so the argument handling can be tested without torch.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from triage.nn.runner import EXPERIMENTS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="d1 System One run (writes a run record)")
    p.add_argument("--mode", choices=["search", "final"], required=True)
    p.add_argument("--method", choices=["zeroshot", "lora"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=None, help="default 2 x rank")
    p.add_argument("--micro-batch", type=int, default=2, help="issues per forward pass")
    p.add_argument("--accum", type=int, default=4, help="micro-batches per optimizer step")
    p.add_argument("--max-train", type=int, default=16000, help="issues trained on per epoch")
    p.add_argument("--max-minutes", type=float, default=150.0, help="training time safety stop")
    p.add_argument("--max-eval", type=int, default=0, help="search mode: score a sample (0 = all)")
    p.add_argument("--out", type=Path, default=Path("..") / "runs")
    p.add_argument("--save-weights", action="store_true", help="lora only: save the adapters")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--confirm-final", action="store_true", help="required for the test period")
    a = p.parse_args(argv)
    if a.mode == "final" and not (a.confirm_final or a.smoke):
        p.error("final mode scores the test period once; pass --confirm-final to do it")
    if a.mode == "final" and a.max_eval and not a.smoke:
        p.error("--max-eval applies to search mode: a final run scores every test issue")
    if a.lora_rank < 1:
        p.error("--lora-rank must be at least 1")
    return a


def kind_of(args: argparse.Namespace) -> str:
    return "smoke" if args.smoke else str(args.mode)


def settings_of(args: argparse.Namespace) -> Any:
    from triage.nn.d1 import D1Settings

    smoke = args.smoke
    return D1Settings(
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha or 2 * args.lora_rank,
        micro_batch=args.micro_batch,
        accum=1 if smoke else args.accum,
        max_train=16 if smoke else args.max_train,
        max_minutes=args.max_minutes,
    )


def run(args: argparse.Namespace) -> Path:
    import torch

    from triage.nn import d1
    from triage.nn.config import load_nn_config
    from triage.nn.encode import (
        area_names,
        final_frames,
        fold_frames,
        label_set,
        load_multitask_frame,
    )
    from triage.nn.loop import score
    from triage.nn.record import build_record, write_run_record
    from triage.nn.runner import count_params, save_weights

    started_at = time.time()
    cfg = load_nn_config(Path("configs/nn_data.yaml"))
    df = load_multitask_frame(cfg)
    areas = area_names(df)
    kind = kind_of(args)
    if args.mode == "final" and not args.smoke:
        train_df, eval_df = final_frames(df, cfg)  # the test period: used once, at the end
        split = {"train_start": str(cfg.train_start), "test_start": str(cfg.window.test_start)}
    else:
        train_df, eval_df = fold_frames(df, cfg, cfg.search_fold)
        split = {"train_start": str(cfg.train_start), "val_start": str(cfg.search_fold)}
    if args.smoke:
        eval_df = eval_df.head(16)
    elif args.max_eval and len(eval_df) > args.max_eval:
        eval_df = eval_df.sample(n=args.max_eval, random_state=args.seed)
    eval_set = label_set(eval_df, areas)
    s = settings_of(args)
    print("train pool", len(train_df), "| scored", len(eval_set), "| kind", kind, flush=True)

    model = d1.load_model()
    mod = d1.remote_module(model)
    history: list[dict[str, float]] = []
    n_train = {"type": 0, "area": 0, "flags": 0}
    if args.method == "lora":
        d1.wrap_lora(model, s.lora_rank, s.lora_alpha)
        counts = count_params(model)
        print("device:", model.device, "|", counts, "|", s.as_params(), flush=True)
        t0 = time.time()

        def show(step: int, total: int, loss: float) -> None:
            if step % 25 == 0 or step == total:
                print(f"step {step}/{total}: loss {loss:.4f} | {time.time() - t0:.0f}s", flush=True)

        row = d1.train(model, mod, train_df, areas, s, on_step=show)
        row["epoch"] = float(s.epochs)
        history.append(row)
        n_train = {
            "type": int(row["n_type_train"]),
            "area": int(row["n_area_train"]),
            "flags": 0,
        }
    else:
        counts = count_params(model)
        history.append({"epoch": 1.0})
        print("device:", model.device, "|", counts, flush=True)
    t1 = time.time()

    def shown(done: int, total: int) -> None:
        if done % 200 < 4 or done == total:
            print(f"scored {done}/{total} | {time.time() - t1:.0f}s", flush=True)

    logits = d1.predict(model, mod, eval_df, areas, on_batch=shown)
    history[-1].update(score(logits, eval_set, heads=d1.HEADS))
    params = (
        s.as_params()
        | cfg.model_dump(mode="json")
        | {
            "method": args.method,
            "mode": args.mode,
            "d1_revision": d1.D1_REVISION,
            "body_chars": d1.BODY_CHARS,
            "questions": 2,
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if torch.cuda.is_available()
            else 0.0,
        }
        | counts
    )
    record = build_record(
        run_name=args.name,
        experiment=EXPERIMENTS[kind],
        kind=kind,
        model_name=f"{d1.D1_MODEL}:{args.method}",
        params=params,
        history=history,
        best_epoch=len(history),
        stopped_early=bool(history[0].get("stopped_by_time", 0.0)),
        seed=s.seed,
        areas=list(areas),
        n_train=n_train,
        n_val=len(eval_set),
        split=split,
        heads=d1.HEADS,
        started_at=started_at,
    )
    out = write_run_record(args.out / args.name, record, eval_set, logits)
    print("run record:", out, "| commit", record["git_commit"], "| dirty", record["git_dirty"])
    if args.save_weights and args.method == "lora":
        save_weights(
            out / "weights.pt", model, {"model": d1.D1_MODEL, "areas": list(areas)} | params
        )
        print("weights saved:", round((out / "weights.pt").stat().st_size / 1e6), "MB")
    return out


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))
