import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from nn_toy import AREAS, TinyEncoder, toy_data  # noqa: E402

from triage.nn.encode import FLAGS, TYPES, EncodedSet  # noqa: E402
from triage.nn.loop import TrainSettings, fit, score  # noqa: E402
from triage.nn.model import MultiHeadModel  # noqa: E402
from triage.nn.record import (  # noqa: E402
    RecordError,
    build_record,
    ensure_no_secrets,
    evaluate_predictions,
    predictions_frame,
    read_run_record,
    write_run_record,
)

CPU = torch.device("cpu")


def _trained() -> tuple[EncodedSet, dict[str, Any], dict[str, np.ndarray]]:
    torch.manual_seed(0)
    model = MultiHeadModel(TinyEncoder(), 16, len(AREAS), pooling="mean", dropout=0.0)
    s = TrainSettings(epochs=3, batch_size=8, lr_encoder=1e-2, lr_head=1e-2, patience=3)
    val = toy_data(40, 1)
    res = fit(model, toy_data(64, 0), val, 0, s, CPU)
    record = build_record(
        run_name="toy-run",
        experiment="issue-triage/test-record",
        kind="search",
        model_name="tiny",
        params=s.as_params(),
        history=res.history,
        best_epoch=res.best_epoch,
        stopped_early=res.stopped_early,
        seed=s.seed,
        areas=AREAS,
        n_train={"type": 1, "area": 1, "flags": 1},
        n_val=len(val),
        split={"train_start": "2016-01-01", "val_start": "2024-07-01"},
    )
    record["git_dirty"] = "false"  # the test tree may have uncommitted changes
    return val, record, res.best_logits


# --- writing and reading ------------------------------------------------------------------------


def test_round_trip_keeps_truth_and_logits_in_row_order(tmp_path: Path) -> None:
    val, record, logits = _trained()
    write_run_record(tmp_path, record, val, logits)
    rec, preds, sha = read_run_record(tmp_path)
    assert rec["run_name"] == "toy-run" and len(sha) == 64
    assert preds["issue_number"].tolist() == val.issue_numbers.tolist()
    assert preds["type_true"].isna().tolist() == (~val.type_mask).tolist()
    assert preds["area_labeled"].tolist() == val.area_mask.tolist()
    np.testing.assert_allclose(
        preds[[f"logit_type::{t}" for t in TYPES]].to_numpy(), logits["type"]
    )
    np.testing.assert_allclose(
        preds[[f"logit_area::{a}" for a in AREAS]].to_numpy(), logits["area"]
    )
    flag_true = preds[[f"flag_true::{f}" for f in FLAGS]].to_numpy()
    assert (flag_true == (val.flag_labels > 0.5)).all()


def test_the_record_holds_versions_and_no_issue_text(tmp_path: Path) -> None:
    val, record, logits = _trained()
    write_run_record(tmp_path, record, val, logits)
    rec, preds, _ = read_run_record(tmp_path)
    assert len(rec["dvc_processed_md5"]) == 32 and len(rec["dvc_raw_md5"]) == 32
    assert isinstance(rec["label_mapping_version"], int)
    assert rec["git_commit"] == "unknown" or len(rec["git_commit"]) == 40
    assert not {"title", "body", "text"} & set(preds.columns)
    assert "aaa" not in (tmp_path / "record.json").read_text()  # the toy titles are "aaa"/"bbb"


def test_a_secret_value_in_the_record_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    val, record, logits = _trained()
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "s3cr3t-value-123")
    record["params"]["note"] = "debug s3cr3t-value-123"
    with pytest.raises(RecordError, match="R2_SECRET_ACCESS_KEY"):
        write_run_record(tmp_path / "out", record, val, logits)
    assert not (tmp_path / "out" / "record.json").exists()


def test_secret_check_ignores_empty_and_very_short_values() -> None:
    ensure_no_secrets("a harmless ab string", {"GITHUB_TOKEN": "", "R2_ACCOUNT_ID": "ab"})
    with pytest.raises(RecordError):
        ensure_no_secrets("x ghp_abcdef y", {"GITHUB_TOKEN": "ghp_abcdef"})


def test_writing_checks_size_and_area_list(tmp_path: Path) -> None:
    val, record, logits = _trained()
    with pytest.raises(RecordError, match="n_val"):
        write_run_record(tmp_path, record | {"n_val": 3}, val, logits)
    with pytest.raises(RecordError, match="area list"):
        write_run_record(tmp_path, record | {"areas": ["topic:other"]}, val, logits)
    with pytest.raises(RecordError, match="missing"):
        write_run_record(tmp_path, {k: v for k, v in record.items() if k != "seed"}, val, logits)
    with pytest.raises(RecordError, match="shape"):
        predictions_frame(val, logits | {"type": logits["type"][:5]})


def test_reading_rejects_broken_records(tmp_path: Path) -> None:
    val, record, logits = _trained()
    write_run_record(tmp_path, record, val, logits)
    path = tmp_path / "record.json"
    good = json.loads(path.read_text())
    for change, message in (
        ({"schema_version": 99}, "schema_version"),
        ({"n_val": 5}, "n_val"),
    ):
        path.write_text(json.dumps(good | change))
        with pytest.raises(RecordError, match=message):
            read_run_record(tmp_path)
    path.write_text(json.dumps({k: v for k, v in good.items() if k != "git_commit"}))
    with pytest.raises(RecordError, match="missing"):
        read_run_record(tmp_path)
    path.write_text(json.dumps(good))
    preds = pd.read_parquet(tmp_path / "predictions.parquet")
    preds.loc[1, "issue_number"] = preds.loc[0, "issue_number"]
    preds.to_parquet(tmp_path / "predictions.parquet", index=False)
    with pytest.raises(RecordError, match="duplicate"):
        read_run_record(tmp_path)


# --- recomputing the metrics ----------------------------------------------------------------------


def test_local_recomputation_equals_the_training_time_scores() -> None:
    val, _, logits = _trained()
    live = score(logits, val)
    type_ev, area_ev, flag_ev = evaluate_predictions(
        predictions_frame(val, logits), AREAS, n_boot=100
    )
    assert type_ev.macro_f1 == pytest.approx(live["type_macro_f1"])
    assert type_ev.accuracy == pytest.approx(live["type_accuracy"])
    assert area_ev.macro_f1 == pytest.approx(live["area_macro_f1"])
    assert area_ev.micro_f1 == pytest.approx(live["area_micro_f1"])
    assert area_ev.p_at_1 == pytest.approx(live["area_p_at_1"])
    assert flag_ev.macro_f1 == pytest.approx(live["flags_macro_f1"])


def test_each_head_is_scored_on_its_own_labelled_rows() -> None:
    val, _, logits = _trained()
    type_ev, area_ev, flag_ev = evaluate_predictions(
        predictions_frame(val, logits), AREAS, n_boot=100
    )
    assert int(type_ev.confusion.sum()) == int(val.type_mask.sum())
    assert area_ev.n == int(val.area_mask.sum())
    assert flag_ev.n == len(val)


# --- replay into MLflow ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _file_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests log into a throw-away folder (the file store; the real server is never touched)."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")


def _replay_setup(tmp_path: Path) -> tuple[Path, str]:
    val, record, logits = _trained()
    folder = write_run_record(tmp_path / "rec", record, val, logits)
    return folder, (tmp_path / "mlruns").as_uri()


def test_replay_logs_one_run_with_tags_recomputed_metrics_and_artifacts(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from triage.train.replay import replay

    folder, uri = _replay_setup(tmp_path)
    out = replay(folder, tracking_uri=uri, n_boot=100)
    rec, preds, sha = read_run_record(folder)
    run = mlflow.get_run(out["run_id"])
    assert run.data.tags["record_sha256"] == sha and run.data.tags["source"] == "run_record"
    assert run.data.tags["git_commit"] == rec["git_commit"]
    assert run.data.tags["dvc_processed_md5"] == rec["dvc_processed_md5"]
    assert run.data.tags["git_dirty"] == "false"
    _, area_ev, _ = evaluate_predictions(preds, rec["areas"], n_boot=100)
    assert run.data.metrics["val_area_macro_f1"] == pytest.approx(area_ev.macro_f1)
    assert "val_area_macro_f1_ci_low" in run.data.metrics
    assert "nb_area_macro_f1" in run.data.metrics  # the notebook's own numbers, kept apart
    names = {a.path for a in mlflow.MlflowClient(uri).list_artifacts(out["run_id"])}
    assert {"record.json", "predictions.parquet", "per_class_type.csv"} <= names


def test_replay_refuses_a_dirty_tree_other_data_and_a_second_replay(tmp_path: Path) -> None:
    pytest.importorskip("mlflow")
    from triage.train.replay import replay

    folder, uri = _replay_setup(tmp_path)
    path = folder / "record.json"
    good = json.loads(path.read_text())
    path.write_text(json.dumps(good | {"git_dirty": "true"}))
    with pytest.raises(RecordError, match="dirty"):
        replay(folder, tracking_uri=uri, n_boot=100)
    path.write_text(json.dumps(good | {"dvc_processed_md5": "0" * 32}))
    with pytest.raises(RecordError, match="dvc_processed_md5"):
        replay(folder, tracking_uri=uri, n_boot=100)
    path.write_text(json.dumps(good))
    replay(folder, tracking_uri=uri, n_boot=100)
    with pytest.raises(RecordError, match="already replayed"):
        replay(folder, tracking_uri=uri, n_boot=100)


def test_replay_refuses_when_the_notebook_numbers_do_not_match_the_predictions(
    tmp_path: Path,
) -> None:
    pytest.importorskip("mlflow")
    from triage.train.replay import replay

    folder, uri = _replay_setup(tmp_path)
    path = folder / "record.json"
    rec = json.loads(path.read_text())
    rec["history"][rec["best_epoch"] - 1]["area_macro_f1"] += 0.05
    path.write_text(json.dumps(rec))
    with pytest.raises(RecordError, match="area_macro_f1"):
        replay(folder, tracking_uri=uri, n_boot=100)


def test_the_history_records_seconds_per_epoch() -> None:
    _, record, _ = _trained()
    secs = [h["elapsed_s"] for h in record["history"]]
    assert secs == sorted(secs) and secs[0] > 0


def test_a_dirty_record_needs_a_stated_reason_and_keeps_the_dirty_flag(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from triage.train.replay import replay

    folder, uri = _replay_setup(tmp_path)
    path = folder / "record.json"
    good = json.loads(path.read_text())
    path.write_text(json.dumps(good | {"git_dirty": "true"}))
    with pytest.raises(RecordError, match="--accept-dirty"):
        replay(folder, tracking_uri=uri, n_boot=100)
    with pytest.raises(RecordError, match="needs a reason"):
        replay(folder, tracking_uri=uri, n_boot=100, accept_dirty="  ")
    out = replay(folder, tracking_uri=uri, n_boot=100, accept_dirty="untracked folders on Kaggle")
    tags = mlflow.get_run(out["run_id"]).data.tags
    assert tags["git_dirty"] == "true"  # what the notebook reported is not rewritten
    assert tags["dirty_override"] == "untracked folders on Kaggle"


def test_a_clean_record_gets_no_override_tag_even_if_a_reason_is_given(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from triage.train.replay import replay

    folder, uri = _replay_setup(tmp_path)
    out = replay(folder, tracking_uri=uri, n_boot=100, accept_dirty="not needed")
    assert "dirty_override" not in mlflow.get_run(out["run_id"]).data.tags


def test_the_record_lists_what_made_the_tree_dirty() -> None:
    _, record, _ = _trained()
    assert isinstance(record["git_changes"], list)
    assert len(record["git_changes"]) <= 50


def test_replay_refuses_a_smoke_run_and_names_final_metrics_test(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from triage.train.replay import replay

    val, record, logits = _trained()
    smoke = write_run_record(tmp_path / "smoke", record | {"kind": "smoke"}, val, logits)
    uri = (tmp_path / "mlruns").as_uri()
    with pytest.raises(RecordError, match="smoke"):
        replay(smoke, tracking_uri=uri, n_boot=100)
    final = write_run_record(tmp_path / "final", record | {"kind": "final"}, val, logits)
    out = replay(final, tracking_uri=uri, n_boot=100)
    metrics = mlflow.get_run(out["run_id"]).data.metrics
    assert "test_area_macro_f1" in metrics and "val_area_macro_f1" not in metrics
    assert mlflow.get_run(out["run_id"]).data.tags["kind"] == "final"
