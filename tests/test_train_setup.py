from datetime import date
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pytest
import requests
import yaml
from mlflow import MlflowClient
from pydantic import ValidationError

from triage import cli
from triage.train import baseline
from triage.train.config import BaselineConfig, load_config
from triage.train.data import describe_windows
from triage.train.splits import make_time_split
from triage.train.tracking import dvc_hashes, flatten, git_info, tracked_run

CONFIG = Path("configs/baseline.yaml")


def cfg_with(**window: Any) -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["window"].update(window)
    return raw


def test_shipped_config_loads() -> None:
    cfg = load_config(CONFIG)
    w = cfg.window
    assert cfg.task == "type" and w.train_starts[0] == date(2016, 1, 1)
    assert len(w.folds) == 4 and w.test_start == date(2025, 1, 1) and w.test_end is None
    assert w.folds[-1].val_end == w.test_start  # last fold ends where the test period begins


def fold(a: str, b: str) -> dict[str, str]:
    return {"val_start": a, "val_end": b}


@pytest.mark.parametrize(
    "bad",
    [
        {"train_starts": []},
        {"train_starts": [date(2023, 3, 1)]},  # not before the first fold
        {"folds": []},
        {"folds": [fold("2024-01-01", "2023-07-01")]},  # fold ends before it starts
        {"folds": [fold("2023-01-01", "2023-07-01"), fold("2023-06-01", "2024-01-01")]},  # overlap
        {
            "folds": [fold("2023-07-01", "2024-01-01"), fold("2023-01-01", "2023-07-01")]
        },  # unordered
        {"test_start": date(2024, 12, 1)},  # last fold runs past the start of the test period
        {"test_start": date(2025, 1, 1), "test_end": date(2024, 12, 1)},
    ],
)
def test_misordered_windows_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        BaselineConfig.model_validate(cfg_with(**bad))


def test_unknown_task_is_rejected() -> None:
    raw = cfg_with()
    raw["task"] = "area"
    with pytest.raises(ValidationError):
        BaselineConfig.model_validate(raw)


def issues() -> pd.DataFrame:
    created = pd.date_range("2024-06-01", "2026-01-01", freq="1D", tz="UTC")
    types = ["bug", "bug", "bug", "enhancement"]
    return pd.DataFrame(
        {
            "issue_number": range(1, len(created) + 1),
            "created_at": created,
            "cutoff_at": created + pd.Timedelta(days=3),
            "type": [types[i % 4] for i in range(len(created))],
        }
    )


def test_describe_windows_counts_folds_and_applies_the_purge_gap() -> None:
    cfg = BaselineConfig.model_validate(
        cfg_with(
            train_starts=[date(2024, 6, 1)],
            folds=[fold("2025-01-01", "2025-04-01"), fold("2025-04-01", "2025-07-01")],
            test_start=date(2025, 7, 1),
        )
    )
    out = describe_windows(issues(), cfg).set_index(["period", "fold"])
    f1, f2 = "2025-01-01..2025-04-01", "2025-04-01..2025-07-01"
    # Train for fold 1: created 2024-06-01 .. 2024-12-29 inclusive. An issue created at
    # 2024-12-29 00:00 has its cutoff exactly at the fold start, which is allowed; later ones
    # are purged.
    assert (
        out.loc[("train", f1), "n"]
        == (pd.Timestamp("2024-12-29") - pd.Timestamp("2024-06-01")).days + 1
    )
    assert (
        out.loc[("train", f2), "n"]
        == (pd.Timestamp("2025-03-29") - pd.Timestamp("2024-06-01")).days + 1
    )
    # Fold 1 ends before the test period starts, so nothing is purged: Jan 1 .. Mar 31 = 90 days.
    # Fold 2 ends exactly at test_start, so the issues created in its last two days (Jun 29, 30)
    # are purged: their labels settle after the test period starts. Apr 1 .. Jun 28 = 89 days.
    assert out.loc[("val", f1), "n"] == 90 and out.loc[("val", f2), "n"] == 89
    assert (
        out.loc[("test", "-"), "n"]
        == (pd.Timestamp("2026-01-01") - pd.Timestamp("2025-07-01")).days + 1
    )
    assert out.loc[("train", f1), ["bug", "enhancement"]].sum() == out.loc[("train", f1), "n"]


def test_flatten_makes_dotted_keys() -> None:
    assert flatten({"a": 1, "b": {"c": 2, "d": {"e": 3}}}) == {"a": 1, "b.c": 2, "b.d.e": 3}


def test_dvc_hashes_read_from_the_lock_file(tmp_path: Path) -> None:
    lock = {
        "stages": {
            "export_raw": {"outs": [{"path": "data/raw/issues.parquet", "md5": "aaa"}]},
            "clean": {
                "outs": [
                    {"path": "data/processed/issues.parquet", "md5": "bbb"},
                    {"path": "data/processed/report.json", "md5": "ccc"},
                ]
            },
        }
    }
    p = tmp_path / "dvc.lock"
    p.write_text(yaml.safe_dump(lock), encoding="utf-8")
    assert dvc_hashes(p) == {"dvc_raw_md5": "aaa", "dvc_processed_md5": "bbb"}


def test_git_info_outside_a_repository_is_unknown(tmp_path: Path) -> None:
    assert git_info(tmp_path) == {"git_commit": "unknown", "git_dirty": "unknown"}


def test_git_info_in_this_repository_has_a_commit() -> None:
    info = git_info(Path("."))
    assert len(info["git_commit"]) == 40 and info["git_dirty"] in ("true", "false")


def check_run_recorded(client: MlflowClient, run_id: str) -> None:
    run = client.get_run(run_id)
    tags = run.data.tags
    assert len(tags["git_commit"]) == 40 and tags["git_dirty"] in ("true", "false")
    assert len(tags["dvc_raw_md5"]) == 32 and len(tags["dvc_processed_md5"]) == 32
    assert tags["label_mapping_version"] == "1"
    assert run.data.params["task"] == "type" and run.data.params["train_start"] == "2016-01-01"
    assert run.data.params["window.test_start"] == "2025-01-01"
    assert "config.json" in [a.path for a in client.list_artifacts(run_id)]


def test_tracked_run_records_code_and_data_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uses a throwaway file store, so it needs no server. MLflow 3 puts the file store in
    maintenance mode, so opt in for this test only (the real runs use the server)."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    uri = tmp_path.as_uri()
    with tracked_run(
        load_config(CONFIG),
        run_name="unit",
        extra_params={"train_start": "2016-01-01"},
        mapping_version=1,
        tracking_uri=uri,
    ) as run:
        run_id = run.info.run_id
    check_run_recorded(MlflowClient(uri), run_id)


def server_up() -> bool:
    try:
        return requests.get("http://127.0.0.1:5000/health", timeout=2).ok
    except requests.RequestException:
        return False


@pytest.mark.integration
def test_run_is_recorded_on_the_real_mlflow_server() -> None:
    if not server_up():
        pytest.skip("MLflow server not running")
    cfg = load_config(CONFIG).model_copy(update={"experiment": "issue-triage/test-scratch"})
    with tracked_run(
        cfg,
        run_name="integration",
        extra_params={"train_start": "2016-01-01"},
        mapping_version=1,
        tracking_uri="http://127.0.0.1:5000",
    ) as run:
        run_id = run.info.run_id
    client = MlflowClient("http://127.0.0.1:5000")
    try:
        check_run_recorded(client, run_id)
    finally:
        client.delete_run(run_id)  # leave no scratch runs behind


def test_cli_reports_unimplemented_split_with_exit_code_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(_: Path, results_path: Path | None = None) -> None:
        raise NotImplementedError("Implement make_time_split")

    monkeypatch.setattr(baseline, "run", boom)
    assert cli.main(["train", "baseline"]) == 2
    assert "not implemented yet" in capsys.readouterr().err


def test_cli_dry_run_prints_counts_and_logs_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        baseline, "dry_run", lambda _: pd.DataFrame({"period": ["train"], "n": [5]})
    )
    called: list[str] = []
    monkeypatch.setattr(mlflow, "start_run", lambda *a, **k: called.append("start_run"))
    assert cli.main(["train", "baseline", "--dry-run"]) == 0
    assert "train" in capsys.readouterr().out and called == []


def test_planning_counts_are_exactly_what_the_split_returns() -> None:
    """describe_windows must use make_time_split, not a second copy of the rules."""
    cfg = load_config(CONFIG)
    df = issues().assign(created_at=lambda d: d["created_at"] + pd.DateOffset(years=1))
    df["cutoff_at"] = df["created_at"] + pd.Timedelta(days=3)
    w = cfg.window
    out = describe_windows(df, cfg).set_index(["train_start", "period", "fold"])
    fold = w.folds[-1]
    split = make_time_split(
        df,
        train_start=w.train_starts[0],
        val_start=fold.val_start,
        val_end=fold.val_end,
        test_start=w.test_start,
        test_end=w.test_end,
    )
    label = f"{fold.val_start}..{fold.val_end}"
    assert out.loc[(w.train_starts[0], "train", label), "n"] == len(split.train)
    assert out.loc[(w.train_starts[0], "val", label), "n"] == len(split.val)
    assert out.loc[(w.train_starts[0], "test", "-"), "n"] == len(split.test)


def test_force_utf8_lets_a_cp1252_console_print_mlflows_emoji(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: on Windows, MLflow's end-of-run emoji crashed with a UnicodeEncodeError."""
    import io
    import sys

    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252", write_through=True)
    with pytest.raises(UnicodeEncodeError):
        console.write("🏃 View run")  # the failure we are guarding against
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
    monkeypatch.setattr(sys, "stdout", console)
    cli.force_utf8()
    sys.stdout.write("🏃 View run")  # must not raise now
