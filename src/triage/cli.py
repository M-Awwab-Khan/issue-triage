"""Command line entry point: `triage train baseline --config configs/baseline.yaml`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from triage.train import baseline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="triage")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train a model")
    train_sub = train.add_subparsers(dest="model", required=True)
    b = train_sub.add_parser("baseline", help="Phase 1 classical baselines")
    b.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    b.add_argument(
        "--dry-run",
        action="store_true",
        help="print class counts per training window and exit (reads data, logs nothing)",
    )
    args = parser.parse_args(argv)

    if args.command == "train" and args.model == "baseline":
        if args.dry_run:
            print(baseline.dry_run(args.config).to_string(index=False))
            return 0
        try:
            baseline.run(args.config)
        except NotImplementedError as e:
            print(f"not implemented yet: {e}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
