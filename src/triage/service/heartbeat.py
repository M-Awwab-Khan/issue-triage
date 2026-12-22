"""Phase 6.5: a liveness heartbeat for the processes that have no HTTP port (worker, poller).

The loop calls `beat()` every iteration; the container health check runs
`python -m triage.service.heartbeat check 120` and fails when the file is older than 120 s, so a
hung loop is reported (a Redis ping would only say that Redis is up). The file holds nothing.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def _path() -> Path:
    return Path(os.environ.get("HEARTBEAT_FILE", "/tmp/heartbeat"))  # noqa: S108 (container tmpfs)


def beat() -> None:
    try:
        _path().touch()
    except OSError:  # a read-only or missing directory must never stop the worker
        pass


def age_seconds() -> float:
    try:
        return time.time() - _path().stat().st_mtime
    except OSError:
        return float("inf")


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "check":
        return 0 if age_seconds() <= float(argv[1]) else 1
    print("usage: python -m triage.service.heartbeat check <max_age_seconds>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
