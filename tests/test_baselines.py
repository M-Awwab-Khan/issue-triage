from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient

from triage.data.mapping import load_mapping
from triage.models.baselines import DEFAULT_LABEL, RULES, KeywordRules, MajorityClass
from triage.train import baseline
from triage.train.config import BaselineConfig, load_config
from triage.train.splits import make_time_split

CONFIG = Path("configs/baseline.yaml")
CLASSES = ["bug", "discussion", "documentation", "enhancement"]


def issues(titles: list[str], bodies: list[str] | None = None) -> pd.DataFrame:
    return pd.DataFrame({"title": titles, "body": bodies or [""] * len(titles)})


# --- MajorityClass ---------------------------------------------------------------------------


def test_majority_predicts_the_most_common_training_class() -> None:
    m = MajorityClass().fit(pd.DataFrame({"type": ["bug", "bug", "enhancement"]}))
    assert m.predict(issues(["a", "b", "c", "d"])).tolist() == ["bug"] * 4


def test_majority_breaks_ties_alphabetically_so_runs_are_reproducible() -> None:
    m = MajorityClass().fit(pd.DataFrame({"type": ["enhancement", "bug", "enhancement", "bug"]}))
    assert m.label_ == "bug"


def test_majority_needs_fit_and_data() -> None:
    with pytest.raises(RuntimeError):
        MajorityClass().predict(issues(["x"]))
    with pytest.raises(ValueError):
        MajorityClass().fit(pd.DataFrame({"type": []}))


# --- KeywordRules ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "body", "expected"),
    [
        ("Editor crashes on startup", "", "bug"),
        ("Improve the inspector layout", "", "enhancement"),
        ("Fix the documentation for Node", "", "documentation"),
        ("Question: how do I move a node", "", "discussion"),
        ("Something about layouts", "It would be nice to have this.", "enhancement"),  # body cue
        ("Something about layouts", "Opening a discussion about it.", "discussion"),
        ("Plain title", "plain body", DEFAULT_LABEL),  # no cue: the default
        ("EDITOR CRASH", "", "bug"),  # case-insensitive
    ],
)
def test_keyword_rules(title: str, body: str, expected: str) -> None:
    assert KeywordRules().predict(issues([title], [body])).tolist() == [expected]


def test_first_matching_rule_wins_so_bug_cues_beat_later_cues() -> None:
    # "improve" is an enhancement cue, but "crash" is a stronger, earlier bug cue
    assert KeywordRules().predict(issues(["Improve handling of crash reports"])).tolist() == ["bug"]


def test_a_cue_with_a_trailing_space_does_not_match_inside_a_longer_word() -> None:
    # the rule is "allow " (with a space): "allow the user" matches, "allowing" does not
    assert KeywordRules().predict(issues(["Allow the user to rename"])).tolist() == ["enhancement"]
    assert KeywordRules().predict(issues(["Allowing nothing in particular"])).tolist() == ["bug"]


def test_missing_text_is_treated_as_empty() -> None:
    df = pd.DataFrame({"title": [None, "crash"], "body": ["improve", None]})
    labels, fired = KeywordRules().predict_with_rule(df)
    assert labels.tolist() == ["bug", "bug"]
    assert fired.tolist() == [-1, 0]  # first: default (the "improve" body cue is not a body rule)


def test_predict_with_rule_reports_which_rule_fired() -> None:
    labels, fired = KeywordRules().predict_with_rule(issues(["crash", "docs", "nothing"]))
    assert labels.tolist() == ["bug", "documentation", "bug"]
    assert fired.tolist() == [0, 2, -1]


def test_every_rule_predicts_a_real_class_and_the_default_is_one_too() -> None:
    mapping = load_mapping(Path("configs/label_mapping.yaml"))
    assert {label for label, _, _ in RULES} <= set(mapping.types)
    assert DEFAULT_LABEL in mapping.types


# --- the runner (pure parts) -----------------------------------------------------------------


def synthetic(poison_test: bool = True) -> pd.DataFrame:
    created = pd.date_range("2022-01-01", "2025-06-30", freq="1D", tz="UTC")
    n = len(created)
    kinds = np.array(["bug", "bug", "bug", "bug", "enhancement", "discussion"] * (n // 6 + 1))[:n]
    titles = np.where(
        kinds == "enhancement",
        "Improve something",
        np.where(kinds == "bug", "It crashes", "A thing"),
    )
    df = pd.DataFrame(
        {
            "issue_number": np.arange(1, n + 1),
            "created_at": created,
            "cutoff_at": created + pd.Timedelta(days=3),
            "type": kinds,
            "title": titles,
            "body": "",
        }
    )
    if poison_test:  # an impossible label in the test period: touching test data would blow up
        df.loc[df["created_at"] >= pd.Timestamp("2025-01-01", tz="UTC"), "type"] = "POISON"
    return df


def small_config(**over: Any) -> BaselineConfig:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["models"] = ["majority", "keywords"]  # independent of the shipped config
    raw["window"] = {
        "train_starts": ["2022-01-01", "2023-01-01"],
        "folds": [
            {"val_start": "2024-01-01", "val_end": "2024-07-01"},
            {"val_start": "2024-07-01", "val_end": "2025-01-01"},
        ],
        "test_start": "2025-01-01",
        "test_end": None,
    }
    raw["evaluation"] = {"n_boot": 100, "ci_level": 0.95}
    raw.update(over)
    return BaselineConfig.model_validate(raw)


def test_the_test_period_is_never_read() -> None:
    cfg = small_config()
    preds = baseline.predict_folds(synthetic(poison_test=True), cfg)
    assert preds  # 2 models x 2 starts x 2 folds
    assert all("POISON" not in set(p.y_true) for p in preds)
    assert all("POISON" not in set(p.y_pred) for p in preds)


def test_majority_is_fit_on_training_rows_only() -> None:
    """Validation rows are all discussion, training rows mostly bug: the prediction must be bug."""
    df = synthetic(poison_test=False)
    val = (df["created_at"] >= "2024-01-01") & (df["created_at"] < "2024-07-01")
    df.loc[val, "type"] = "discussion"
    cfg = small_config(models=["majority"])
    p = baseline.predict_folds(df, cfg)[0]
    assert set(p.y_true) == {"discussion"} and set(p.y_pred) == {"bug"}


def test_predict_folds_sizes_match_the_split() -> None:
    df = synthetic(poison_test=False)
    cfg = small_config()
    w = cfg.window
    p = next(
        x
        for x in baseline.predict_folds(df, cfg)
        if x.model == "keywords" and x.train_start == "2022-01-01"
    )
    split = make_time_split(
        df,
        train_start=w.train_starts[0],
        val_start=w.folds[0].val_start,
        val_end=w.folds[0].val_end,
        test_start=w.test_start,
    )
    assert len(p.y_true) == len(split.val) and p.n_train == len(split.train)


def test_week_groups_use_iso_weeks() -> None:
    s = pd.Series(pd.to_datetime(["2026-01-01", "2026-01-04", "2026-01-05"], utc=True))
    assert baseline.week_groups(s).tolist() == ["2026-W01", "2026-W01", "2026-W02"]


def test_pool_concatenates_folds_in_order() -> None:
    preds = [
        p
        for p in baseline.predict_folds(synthetic(False), small_config())
        if p.model == "majority" and p.train_start == "2022-01-01"
    ]
    pooled = baseline.pool(preds)
    assert pooled.fold == "pooled" and len(pooled.y_true) == sum(len(p.y_true) for p in preds)


# --- end to end against a throwaway tracking store -------------------------------------------


def test_run_logs_every_fold_and_the_pooled_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "MLFLOW_ALLOW_FILE_STORE", "true"
    )  # throwaway store; real runs use the server
    mapping = load_mapping(Path("configs/label_mapping.yaml"))
    cfg = small_config()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setattr(
        baseline, "load_task_frame", lambda c: (synthetic(poison_test=False), mapping)
    )
    uri = (tmp_path / "mlruns").as_uri()

    rows = baseline.run(cfg_path, results_path=tmp_path / "out.json", tracking_uri=uri)

    # 2 models x 2 training starts x (2 folds + 1 pooled)
    assert len(rows) == 12 and len({r["run_id"] for r in rows}) == 12
    pooled = [r for r in rows if r["fold"] == "pooled"]
    assert len(pooled) == 4
    one = next(r for r in pooled if r["model"] == "keywords" and r["train_start"] == "2022-01-01")
    folds = [
        r
        for r in rows
        if r["model"] == "keywords" and r["train_start"] == "2022-01-01" and r["fold"] != "pooled"
    ]
    assert one["n_val"] == sum(r["n_val"] for r in folds)

    client = MlflowClient(uri)
    run = client.get_run(one["run_id"])
    assert run.data.params["model"] == "keywords" and run.data.params["fold"] == "pooled"
    assert run.data.metrics["val_macro_f1"] == pytest.approx(one["macro_f1"])
    assert "val_macro_f1_ci_low" in run.data.metrics and "val_f1_discussion" in run.data.metrics
    assert len(run.data.tags["git_commit"]) == 40
    assert {"confusion_matrix.csv", "per_class.csv", "config.json"} <= {
        a.path for a in client.list_artifacts(one["run_id"])
    }
    assert (tmp_path / "out.json").exists()


def test_config_requires_known_models() -> None:
    with pytest.raises(ValueError):
        BaselineConfig.model_validate(
            {**yaml.safe_load(CONFIG.read_text(encoding="utf-8")), "models": ["gpt"]}
        )
    assert load_config(CONFIG).models == ["majority", "keywords", "tfidf_lr", "tfidf_lr_balanced"]
    assert load_config(Path("configs/baseline_lgbm.yaml")).models == ["lgbm", "lgbm_balanced"]
    _ = mlflow  # imported so the tracking dependency is exercised by this module


# --- saved predictions, no-MLflow mode, start filter, progress -------------------------------


def run_small(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> list[dict[str, Any]]:
    mapping = load_mapping(Path("configs/label_mapping.yaml"))
    cfg = small_config()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setattr(
        baseline, "load_task_frame", lambda c: (synthetic(poison_test=False), mapping)
    )
    return baseline.run(cfg_path, **kwargs)


def test_no_mlflow_mode_saves_predictions_and_never_touches_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbidden(*a: Any, **k: Any) -> None:
        raise AssertionError("MLflow must not be used with log_to_mlflow=False")

    monkeypatch.setattr(baseline, "tracked_run", forbidden)
    pred_dir = tmp_path / "pred"
    rows = run_small(tmp_path, monkeypatch, log_to_mlflow=False, predictions_dir=pred_dir)
    assert len(rows) == 12 and all(r["run_id"] is None for r in rows)
    assert len(list(pred_dir.glob("*.parquet"))) == 2 * 2 * 2  # 2 models x 2 starts x 2 folds
    out = capsys.readouterr().out
    assert "split 4/4" in out and "majority" in out  # progress is printed as splits finish


def test_saved_predictions_reproduce_the_pooled_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pred_dir = tmp_path / "pred"
    rows = run_small(tmp_path, monkeypatch, log_to_mlflow=False, predictions_dir=pred_dir)
    cfg = small_config()
    pooled = baseline.load_pooled_predictions(pred_dir, "keywords", "2022-01-01", cfg.window.folds)
    expected = next(
        r
        for r in rows
        if r["model"] == "keywords" and r["train_start"] == "2022-01-01" and r["fold"] == "pooled"
    )
    ev = baseline.score(pooled, ["bug", "discussion", "enhancement"], cfg)
    assert ev.macro_f1 == pytest.approx(expected["macro_f1"])
    assert len(pooled.issue_numbers) == expected["n_val"] == len(set(pooled.issue_numbers))


def test_only_starts_runs_a_single_training_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = run_small(tmp_path, monkeypatch, log_to_mlflow=False, only_starts=["2023-01-01"])
    assert {r["train_start"] for r in rows} == {"2023-01-01"}
    assert len(rows) == 2 * (2 + 1)  # 2 models x (2 folds + pooled)
