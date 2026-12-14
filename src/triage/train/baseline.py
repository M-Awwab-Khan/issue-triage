"""Phase 1 baselines: fit on each fold's training set, score the validation fold, log to MLflow.

Flow, for every training start x fold x model:
    split (make_time_split) -> fit on the training rows -> predict the validation rows -> metrics.
Then, per training start x model, all four folds are POOLED into one larger validation set
(about 10k issues) for model selection, because a single fold has only about 50 documentation
issues and its per-class numbers are very noisy.

Each split is logged as soon as it finishes (so progress is visible and partial results survive),
and every prediction is saved to Parquet so paired comparisons between models can be computed later
without retraining. Training starts can be run in separate processes (`only_starts`).

THE TEST PERIOD IS NEVER USED HERE. `split.test` is deliberately not touched: the test set is
scored once, for the chosen configuration, after model selection on the folds.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from triage.eval.metrics import Evaluation, evaluate
from triage.features.text import TextFeatureConfig, TextFeaturizer
from triage.models.registry import FACTORIES
from triage.train.config import BaselineConfig, Fold, load_config
from triage.train.data import describe_windows, load_task_frame
from triage.train.splits import make_time_split
from triage.train.tracking import tracked_run


@dataclass(frozen=True)
class FoldPrediction:
    model: str
    train_start: str
    fold: str  # validation block, e.g. "2023-01-01..2023-07-01"
    n_train: int
    y_true: np.ndarray
    y_pred: np.ndarray
    groups: np.ndarray  # ISO week of each validation issue, resampled as a unit by the bootstrap
    issue_numbers: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    fit_seconds: float = 0.0  # model.fit only
    featurize_seconds: float = 0.0  # TF-IDF fit + transform for this model's feature set
    predict_seconds: float = 0.0
    n_features: int = 0
    params: dict[str, object] = field(default_factory=dict)  # hyperparameters, logged to MLflow


def week_groups(created_at: pd.Series) -> np.ndarray:
    """ISO year-week label per issue. Issues in one week are not independent (releases bring
    bursts of similar reports), so the bootstrap resamples whole weeks."""
    return np.asarray(created_at.dt.strftime("%G-W%V").to_numpy())


def fit_split(
    df: pd.DataFrame, cfg: BaselineConfig, start: date, fold: Fold
) -> list[FoldPrediction]:
    """Fit every configured model on one split's training rows and predict its validation rows.

    Pure (no MLflow). Never reads the test period. Models that want TF-IDF features get a
    featurizer FITTED ON THE TRAINING ROWS ONLY; models that ask for the same feature configuration
    share one featurizer, so the expensive step runs once.
    """
    w = cfg.window
    split = make_time_split(
        df,
        train_start=start,
        val_start=fold.val_start,
        val_end=fold.val_end,
        test_start=w.test_start,
        test_end=w.test_end,
    )
    models = {name: FACTORIES[name]() for name in cfg.models}
    wanted = {m.text_features for m in models.values() if m.text_features is not None}
    feats: dict[TextFeatureConfig, tuple[TextFeaturizer, object, object, float]] = {}
    for tf_cfg in wanted:
        t0 = time.perf_counter()
        featurizer = TextFeaturizer(tf_cfg)
        x_train = featurizer.fit_transform(split.train)  # one tokenization pass over the train text
        x_val = featurizer.transform(split.val)
        feats[tf_cfg] = (featurizer, x_train, x_val, time.perf_counter() - t0)
    groups = week_groups(split.val["created_at"])
    out: list[FoldPrediction] = []
    for name, model in models.items():
        tf = feats.get(model.text_features) if model.text_features is not None else None
        t0 = time.perf_counter()
        model.fit(split.train, tf[1] if tf else None)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred = model.predict(split.val, tf[2] if tf else None)
        pred_s = time.perf_counter() - t0
        out.append(
            FoldPrediction(
                model=name,
                train_start=str(start),
                fold=f"{fold.val_start}..{fold.val_end}",
                n_train=len(split.train),
                y_true=split.val["type"].to_numpy(),
                y_pred=y_pred,
                groups=groups,
                issue_numbers=split.val["issue_number"].to_numpy(),
                fit_seconds=fit_s,
                featurize_seconds=tf[3] if tf else 0.0,
                predict_seconds=pred_s,
                n_features=tf[0].n_features if tf else 0,
                params=model.params() | (tf[0].params() if tf else {}),
            )
        )
    return out


def predict_folds(
    df: pd.DataFrame, cfg: BaselineConfig, only_starts: list[str] | None = None
) -> list[FoldPrediction]:
    """All splits, in memory (no MLflow). Used by tests and analysis scripts."""
    w = cfg.window
    out: list[FoldPrediction] = []
    for start in w.train_starts:
        if only_starts is not None and str(start) not in only_starts:
            continue
        for fold in w.folds:
            out.extend(fit_split(df, cfg, start, fold))
    return out


def pool(preds: list[FoldPrediction]) -> FoldPrediction:
    """Concatenate the folds of one (model, train start) into a single evaluation set."""
    first = preds[0]
    return FoldPrediction(
        model=first.model,
        train_start=first.train_start,
        fold="pooled",
        n_train=0,
        y_true=np.concatenate([p.y_true for p in preds]),
        y_pred=np.concatenate([p.y_pred for p in preds]),
        groups=np.concatenate([p.groups for p in preds]),
        issue_numbers=np.concatenate([p.issue_numbers for p in preds]),
        fit_seconds=sum(p.fit_seconds for p in preds),
        featurize_seconds=sum(p.featurize_seconds for p in preds),
        predict_seconds=sum(p.predict_seconds for p in preds),
        n_features=max(p.n_features for p in preds),
        params=first.params,
    )


def score(p: FoldPrediction, classes: list[str], cfg: BaselineConfig) -> Evaluation:
    return evaluate(
        p.y_true,
        p.y_pred,
        classes,
        groups=p.groups,
        n_boot=cfg.evaluation.n_boot,
        ci_level=cfg.evaluation.ci_level,
        seed=cfg.seed,
    )


# --- saved predictions -----------------------------------------------------------------------


def prediction_path(root: Path, p: FoldPrediction) -> Path:
    return root / f"{p.model}__{p.train_start}__{p.fold.split('..')[0]}.parquet"


def save_predictions(root: Path, p: FoldPrediction) -> Path:
    """One Parquet per (model, training start, fold): issue number, truth, prediction, week."""
    path = prediction_path(root, p)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "issue_number": p.issue_numbers,
            "y_true": p.y_true,
            "y_pred": p.y_pred,
            "week": p.groups,
        }
    ).to_parquet(path, index=False)
    return path


def load_pooled_predictions(
    root: Path, model: str, train_start: str, folds: list[Fold]
) -> FoldPrediction:
    """Rebuild a pooled FoldPrediction from the saved per-fold files, in fold order."""
    parts = []
    for fold in folds:
        label = f"{fold.val_start}..{fold.val_end}"
        path = root / f"{model}__{train_start}__{label.split('..')[0]}.parquet"
        d = pd.read_parquet(path)
        parts.append(
            FoldPrediction(
                model=model,
                train_start=train_start,
                fold=label,
                n_train=0,
                y_true=d["y_true"].to_numpy(),
                y_pred=d["y_pred"].to_numpy(),
                groups=d["week"].to_numpy(),
                issue_numbers=d["issue_number"].to_numpy(),
            )
        )
    return pool(parts)


# --- logging ---------------------------------------------------------------------------------


def log_evaluation(ev: Evaluation, p: FoldPrediction | None = None) -> None:
    """Metrics, per-class table and confusion matrix for the active MLflow run."""
    mlflow.log_metrics(ev.to_metrics("val_"))
    if p is not None:
        mlflow.log_params({f"model.{k}": v for k, v in p.params.items()})
        mlflow.log_metrics(
            {
                "fit_seconds": p.fit_seconds,
                "featurize_seconds": p.featurize_seconds,
                "predict_seconds": p.predict_seconds,
                "n_features": float(p.n_features),
            }
        )
    conf = pd.DataFrame(ev.confusion, index=list(ev.classes), columns=list(ev.classes))
    mlflow.log_text(conf.to_csv(), "confusion_matrix.csv")  # rows = true, columns = predicted
    mlflow.log_text(ev.per_class.round(4).to_csv(), "per_class.csv")


def dry_run(config_path: Path) -> pd.DataFrame:
    """Class counts per window for the configured ablation. Reads data, logs nothing."""
    cfg = load_config(config_path)
    df, _ = load_task_frame(cfg)
    return describe_windows(df, cfg)


def summary_row(
    p: FoldPrediction, ev: Evaluation, classes: list[str], run_id: str | None
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model": p.model,
        "train_start": p.train_start,
        "fold": p.fold,
        "n_val": len(p.y_true),
        "macro_f1": ev.macro_f1,
        "macro_f1_ci": [ev.ci["macro_f1"].low, ev.ci["macro_f1"].high],
        "accuracy": ev.accuracy,
        "per_class_f1": dict(zip(classes, map(float, ev.per_class["f1"].to_numpy()), strict=True)),
        "per_class_f1_ci": {c: [ev.ci[f"f1_{c}"].low, ev.ci[f"f1_{c}"].high] for c in classes},
        "fit_seconds": p.fit_seconds,
        "featurize_seconds": p.featurize_seconds,
    }


def run(
    config_path: Path,
    results_path: Path | None = None,
    tracking_uri: str | None = None,
    *,
    only_starts: list[str] | None = None,
    log_to_mlflow: bool = True,
    predictions_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run the configured models split by split; one summary row per fold and per pooled run.

    Each split is logged (if `log_to_mlflow`) and its predictions saved as soon as it is done.
    """
    cfg = load_config(config_path)
    df, mapping = load_task_frame(cfg)
    classes = sorted(df["type"].unique())
    w = cfg.window
    starts = [s for s in w.train_starts if only_starts is None or str(s) in only_starts]
    total = len(starts) * len(w.folds)
    rows: list[dict[str, Any]] = []
    by_model: dict[tuple[str, str], list[FoldPrediction]] = {}

    def emit(p: FoldPrediction) -> None:
        ev = score(p, classes, cfg)
        run_id: str | None = None
        if log_to_mlflow:
            pooled = p.fold == "pooled"
            with tracked_run(
                cfg,
                run_name=f"{p.model}-from-{p.train_start}-{'pooled' if pooled else p.fold}",
                extra_params={
                    "model": p.model,
                    "train_start": p.train_start,
                    "fold": p.fold,
                    "n_train": p.n_train,
                    "n_val": len(p.y_true),
                },
                mapping_version=mapping.version,
                tracking_uri=tracking_uri,
            ) as active:
                log_evaluation(ev, p)
                run_id = active.info.run_id
        rows.append(summary_row(p, ev, classes, run_id))

    done = 0
    for start in starts:
        for fold in w.folds:
            t0 = time.perf_counter()
            preds = fit_split(df, cfg, start, fold)
            done += 1
            for p in preds:
                if predictions_dir is not None:
                    save_predictions(predictions_dir, p)
                by_model.setdefault((p.model, p.train_start), []).append(p)
                emit(p)
            scores = ", ".join(f"{r['model']} {r['macro_f1']:.3f}" for r in rows[-len(preds) :])
            stamp = time.strftime("%H:%M:%S")
            print(
                f"[{stamp}] split {done}/{total} start {start} fold {fold.val_start}: {scores} "
                f"({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
    for group in by_model.values():
        emit(pool(group))
    if results_path is not None:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows
