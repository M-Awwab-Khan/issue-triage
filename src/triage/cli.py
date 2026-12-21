"""Command line entry point: `triage train baseline --config configs/baseline.yaml`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from triage.evalsys import cli as eval_cli


def force_utf8() -> None:
    """MLflow prints an emoji when a run ends, and the Windows console (cp1252) cannot encode it,
    which crashed a run. Make stdout and stderr UTF-8 (replacing anything unencodable)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def summary(rows: list[dict[str, Any]]) -> str:
    """Pooled validation results, one line per (model, training start)."""
    lines = []
    for r in rows:
        if r["fold"] != "pooled":
            continue
        lo, hi = r["macro_f1_ci"]
        f1 = " ".join(f"{c[:4]}={v:.2f}" for c, v in r["per_class_f1"].items())
        lines.append(
            f"{r['model']:9s} from {r['train_start']}  macro-F1 {r['macro_f1']:.3f} "
            f"[{lo:.3f}, {hi:.3f}]  accuracy {r['accuracy']:.3f}  F1: {f1}"
        )
    return "\n".join(lines)


def area_summary(results: dict[str, dict[str, Any]]) -> str:
    """Pooled validation results, one line per area model."""
    lines = []
    for m, r in results.items():
        lines.append(
            f"{m:12s} macro-F1 {r['val_macro_f1']:.3f} [{r['val_macro_f1_ci_low']:.3f}, "
            f"{r['val_macro_f1_ci_high']:.3f}]  micro-F1 {r['val_micro_f1']:.3f}  "
            f"p@1 {r['val_p_at_1']:.3f} [{r['val_p_at_1_ci_low']:.3f}, "
            f"{r['val_p_at_1_ci_high']:.3f}]" + (f"  run {r['run_id']}" if "run_id" in r else "")
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    force_utf8()
    parser = argparse.ArgumentParser(prog="triage")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train a model")
    train_sub = train.add_subparsers(dest="model", required=True)
    b = train_sub.add_parser("baseline", help="Phase 1 classical baselines")
    b.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    b.add_argument(
        "--only-start",
        action="append",
        metavar="YYYY-MM-DD",
        help="run only this training start (repeatable); use one process per start to go faster",
    )
    b.add_argument(
        "--no-mlflow",
        action="store_true",
        help="do not log to MLflow; still save predictions and a results JSON",
    )
    b.add_argument(
        "--dry-run",
        action="store_true",
        help="print class counts per training window and exit (reads data, logs nothing)",
    )
    a = train_sub.add_parser("area", help="Phase 1 area task (multi-label)")
    a.add_argument("--config", type=Path, default=Path("configs/area.yaml"))
    a.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    f = train_sub.add_parser(
        "flags", help="flag baselines (regression, crash, usability, performance)"
    )
    f.add_argument("--config", type=Path, default=Path("configs/flags.yaml"))
    f.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    rp = sub.add_parser("replay", help="log a notebook's run record into the local MLflow")
    rp.add_argument("folder", type=Path, help="folder with record.json and predictions.parquet")
    rp.add_argument(
        "--accept-dirty",
        metavar="REASON",
        help="record a run whose tree was dirty anyway; the reason is stored as a tag",
    )
    eval_cli.add_parser(sub)
    args = parser.parse_args(argv)

    if args.command == "eval":
        return eval_cli.run(args)

    if args.command == "replay":
        from triage.nn.record import RecordError
        from triage.train.replay import replay

        try:
            replayed = replay(args.folder, accept_dirty=args.accept_dirty)
        except RecordError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        m = replayed["metrics"]
        parts = [f"run {replayed['run_id']}"]
        for head in ("area", "type", "flags"):
            for prefix in ("test_", "val_"):  # final runs log test_*, search runs val_*
                name = f"{prefix}{head}_macro_f1"
                if name in m:
                    parts.append(f"{head} macro-F1 {m[name]:.3f}")
                    break
        print("  ".join(parts))
        return 0

    from triage.train import (
        area,
        baseline,
        flags,
    )  # heavy (MLflow, scikit-learn): only for training

    if args.command == "train" and args.model == "flags":
        results = flags.run(
            args.config,
            log_to_mlflow=not args.no_mlflow,
            predictions_dir=Path("data/interim/predictions/flags"),
        )
        for m, r in results.items():
            print(
                f"{m:12s} macro-F1 {r['val_macro_f1']:.3f} [{r['val_macro_f1_ci_low']:.3f}, "
                f"{r['val_macro_f1_ci_high']:.3f}]  micro-F1 {r['val_micro_f1']:.3f}"
                + (f"  run {r['run_id']}" if "run_id" in r else "")
            )
        return 0

    if args.command == "train" and args.model == "area":
        results = area.run(
            args.config,
            log_to_mlflow=not args.no_mlflow,
            predictions_dir=Path("data/interim/predictions/area"),
        )
        print(area_summary(results))
        return 0

    if args.command == "train" and args.model == "baseline":
        if args.dry_run:
            print(baseline.dry_run(args.config).to_string(index=False))
            return 0
        try:
            tag = "_" + "_".join(args.only_start) if args.only_start else ""
            out = Path(f"data/interim/{args.config.stem}{tag}_results.json")
            rows = baseline.run(
                args.config,
                results_path=out,
                only_starts=args.only_start,
                log_to_mlflow=not args.no_mlflow,
                predictions_dir=Path("data/interim/predictions") / args.config.stem,
            )
            print(summary(rows))
        except NotImplementedError as e:
            print(f"not implemented yet: {e}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
