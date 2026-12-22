"""Phase 6.5: the worker and poller liveness heartbeat used by the container health check."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from triage.service import heartbeat


def test_a_fresh_beat_passes_and_a_stale_or_missing_one_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "hb"
    monkeypatch.setenv("HEARTBEAT_FILE", str(f))
    assert heartbeat.main(["check", "120"]) == 1  # no file yet: not healthy
    heartbeat.beat()
    assert heartbeat.main(["check", "120"]) == 0
    old = time.time() - 600
    os.utime(f, (old, old))
    assert heartbeat.main(["check", "120"]) == 1  # a hung loop stops touching the file
    assert heartbeat.main(["nonsense"]) == 2


def test_beat_never_raises_when_the_directory_is_unwritable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HEARTBEAT_FILE", str(tmp_path / "missing-dir" / "hb"))
    heartbeat.beat()  # must not stop the worker
