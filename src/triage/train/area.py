"""Phase 1 area task: three models on rolling-origin validation folds, logged to MLflow.

Flow, per fold: split (make_time_split) -> fit on the training rows -> predict the validation rows.
Then the four folds are POOLED (about 10k issues) and scored once with bootstrap intervals, the same
design as the type task (see baseline.py). Each model gets one MLflow run with the pooled numbers,
the
per-fold point values, the per-area F1 table, and its paired difference to the other models.

Models (areas are multi-label; every model returns a predicted SET of areas and one TOP area):
- majority:    always the training set's most frequent area (editor). The floor.
- keywords:    areas whose name appears in the title or body ("physics", "gdscript", ...); if none
appears,
               the most frequent area. Top = the matched area that is most frequent in training.
- lr_balanced: one logistic regression per area (one-vs-rest, balanced class weights) on word
1-2-gram
               TF-IDF of the title plus the first 5,000 body characters. An area is predicted when
               its
               probability is at least 0.5, and the top-scored area is always included.

Only creation-time text is used (title, original body); the TF-IDF vocabulary is fitted on the
training rows of each fold.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from triage.data.mapping import load_mapping
from triage.data.schemas import load_processed
from triage.eval.multilabel import (
    MultiLabelEvaluation,
    evaluate_multilabel,
    paired_difference_multilabel,
)
from triage.train.baseline import week_groups
from triage.train.config import AreaConfig, load_area_config
from triage.train.splits import make_time_split
from triage.train.tracking import tracked_run

BODY_CHARS = 5000
LR_PARAMS: dict[str, Any] = {"alpha": 0.1, "class_weight": "balanced", "max_iter": 300}
MIN_POSITIVES = (
    5  # an area with fewer training examples is never predicted by the logistic regression
)


@dataclass(frozen=True)
class AreaPrediction:
    model: str
    fold: str
    issue_numbers: np.ndarray
    groups: np.ndarray  # ISO week per issue
    y_true: np.ndarray  # (issues, areas) bool
    y_pred: np.ndarray  # (issues, areas) bool
    top: np.ndarray  # (issues,) index of the single suggested area
    n_train: int = 0
    fit_seconds: float = 0.0


def load_area_frame(cfg: AreaConfig, root: Path = Path(".")) -> tuple[pd.DataFrame, list[str]]:
    """Issues with settled labels and at least one area label, oldest first, and the area names."""
    mapping = load_mapping(root / cfg.dataset.mapping)
    df = load_processed(root / cfg.dataset.processed, mapping)
    df = df[df["labels_settled"] & df["areas"].apply(lambda a: a is not None and len(a) > 0)]
    areas = sorted({a for xs in df["areas"] for a in xs})
    return df.sort_values("created_at").reset_index(drop=True), areas


def _text(d: pd.DataFrame) -> pd.Series:
    return d["title"].fillna("") + " . " + d["body"].fillna("").str.slice(0, BODY_CHARS)


def _indicator(d: pd.DataFrame, areas: list[str]) -> np.ndarray:
    return np.array([[a in xs for a in areas] for xs in d["areas"]], dtype=bool)


def _one_hot(index: np.ndarray, n_areas: int) -> np.ndarray:
    out = np.zeros((len(index), n_areas), dtype=bool)
    out[np.arange(len(index)), index] = True
    return out


def fit_fold(
    df: pd.DataFrame, areas: list[str], cfg: AreaConfig, fold_idx: int
) -> list[AreaPrediction]:
    w = cfg.window
    fold = w.folds[fold_idx]
    s = make_time_split(
        df,
        train_start=cfg.train_start,
        val_start=fold.val_start,
        val_end=fold.val_end,
        test_start=w.test_start,
    )
    return fit_predict(s.train, s.val, areas, cfg, f"{fold.val_start}..{fold.val_end}")


def fit_predict(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    areas: list[str],
    cfg: AreaConfig,
    label: str,
    *,
    alpha: float = LR_PARAMS["alpha"],
    threshold: float = 0.5,
) -> list[AreaPrediction]:
    """Fit every configured model on `tr` and predict `va` (a validation fold, or the final test).

    `alpha` (= 1 / C) and `threshold` are the logistic regression's settings; the defaults are the
    untuned ones used for the first logged runs.
    """
    y_tr, y_va = _indicator(tr, areas), _indicator(va, areas)
    n_areas = len(areas)
    freq = y_tr.sum(axis=0)
    most_frequent = int(freq.argmax())
    issue_numbers = va["issue_number"].to_numpy()
    groups = week_groups(va["created_at"])
    out: list[AreaPrediction] = []
    for model in cfg.models:
        t0 = time.perf_counter()
        if model == "majority":
            top = np.full(len(va), most_frequent)
            pred = _one_hot(top, n_areas)
        elif model == "keywords":
            text = _text(va).str.lower()
            hit = np.array([[a.split(":", 1)[1] in t for a in areas] for t in text])
            ranked = np.where(
                hit, freq[None, :], -1
            )  # among matched areas, the most frequent in training
            top = np.where(hit.any(axis=1), ranked.argmax(axis=1), most_frequent)
            pred = np.where(hit.any(axis=1, keepdims=True), hit, _one_hot(top, n_areas))
        else:
            vec = TfidfVectorizer(
                ngram_range=(1, 2), min_df=5, max_features=100_000, sublinear_tf=True
            )
            x_tr, x_va = vec.fit_transform(_text(tr)), vec.transform(_text(va))
            prob = np.zeros(y_va.shape)
            with threadpool_limits(
                limits=1
            ):  # fixed BLAS thread count, results do not drift between runs
                for j in range(n_areas):
                    if y_tr[:, j].sum() >= MIN_POSITIVES:
                        m = LogisticRegression(**(LR_PARAMS | {"alpha": alpha})).fit(
                            x_tr, y_tr[:, j]
                        )
                        prob[:, j] = m.predict_proba(x_va)[:, 1]
            top = prob.argmax(axis=1)
            pred = prob >= threshold
            pred[np.arange(len(pred)), top] = True
        out.append(
            AreaPrediction(
                model=model,
                fold=label,
                issue_numbers=issue_numbers,
                groups=groups,
                y_true=y_va,
                y_pred=pred,
                top=top,
                n_train=len(tr),
                fit_seconds=time.perf_counter() - t0,
            )
        )
    return out


def pool(parts: list[AreaPrediction]) -> AreaPrediction:
    return AreaPrediction(
        model=parts[0].model,
        fold="pooled",
        issue_numbers=np.concatenate([p.issue_numbers for p in parts]),
        groups=np.concatenate([p.groups for p in parts]),
        y_true=np.vstack([p.y_true for p in parts]),
        y_pred=np.vstack([p.y_pred for p in parts]),
        top=np.concatenate([p.top for p in parts]),
        n_train=parts[-1].n_train,
        fit_seconds=sum(p.fit_seconds for p in parts),
    )


def score(p: AreaPrediction, areas: list[str], cfg: AreaConfig) -> MultiLabelEvaluation:
    e = cfg.evaluation
    return evaluate_multilabel(
        p.y_true,
        p.y_pred,
        p.top,
        areas,
        groups=p.groups,
        n_boot=e.n_boot,
        ci_level=e.ci_level,
        seed=cfg.seed,
    )


def save_predictions(root: Path, p: AreaPrediction, areas: list[str], start: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{p.model}__{start}__{p.fold.split('..')[0]}.parquet"
    pd.DataFrame(
        {
            "issue_number": p.issue_numbers,
            "week": p.groups,
            "true": [[areas[j] for j in np.flatnonzero(r)] for r in p.y_true],
            "pred": [[areas[j] for j in np.flatnonzero(r)] for r in p.y_pred],
            "top": [areas[j] for j in p.top],
        }
    ).to_parquet(path)
    return path


def run(
    config_path: Path,
    *,
    log_to_mlflow: bool = True,
    predictions_dir: Path | None = None,
    tracking_uri: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit every configured model on every fold, pool, score, compare, log. Returns pooled
    metrics."""
    cfg = load_area_config(config_path)
    df, areas = load_area_frame(cfg)
    folds = cfg.window.folds
    by_model: dict[str, list[AreaPrediction]] = {m: [] for m in cfg.models}
    for i, fold in enumerate(folds):
        t0 = time.perf_counter()
        for p in fit_fold(df, areas, cfg, i):
            by_model[p.model].append(p)
            if predictions_dir is not None:
                save_predictions(predictions_dir, p, areas, str(cfg.train_start))
        print(
            f"[{time.strftime('%H:%M:%S')}] fold {i + 1}/{len(folds)} {fold.val_start} "
            f"({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )
    pooled = {m: pool(parts) for m, parts in by_model.items()}
    evals = {m: score(p, areas, cfg) for m, p in pooled.items()}
    e = cfg.evaluation
    results: dict[str, dict[str, Any]] = {}
    mapping_version = load_mapping(Path(cfg.dataset.mapping)).version
    for m, p in pooled.items():
        metrics = evals[m].to_metrics("val_")
        for other, q in pooled.items():
            if other == m:
                continue
            d = paired_difference_multilabel(
                p.y_true,
                p.y_pred,
                p.top,
                q.y_pred,
                q.top,
                groups=p.groups,
                n_boot=e.n_boot,
                ci_level=e.ci_level,
                seed=cfg.seed,
            )
            for k in ("macro_f1", "micro_f1", "p_at_1"):
                metrics[f"diff_vs_{other}_{k}"] = float(getattr(d, k))
                metrics[f"diff_vs_{other}_{k}_ci_low"] = d.ci[k].low
                metrics[f"diff_vs_{other}_{k}_ci_high"] = d.ci[k].high
        for fp in by_model[m]:  # per-fold point values, to see stability
            fe = evaluate_multilabel(
                fp.y_true, fp.y_pred, fp.top, areas, groups=fp.groups, n_boot=100, seed=cfg.seed
            )
            start = fp.fold.split("..")[0]
            metrics[f"fold_{start}_macro_f1"] = fe.macro_f1
            metrics[f"fold_{start}_p_at_1"] = fe.p_at_1
        metrics["fit_seconds"] = p.fit_seconds
        results[m] = metrics
        if log_to_mlflow:
            with tracked_run(
                cfg,
                run_name=f"area-{m}-from-{cfg.train_start}-pooled",
                extra_params={
                    "model": m,
                    "task": "area",
                    "train_start": str(cfg.train_start),
                    "n_val": len(p.y_true),
                    "n_areas": len(areas),
                    "n_train_last_fold": p.n_train,
                }
                | ({f"model.{k}": v for k, v in LR_PARAMS.items()} if m == "lr_balanced" else {}),
                mapping_version=mapping_version,
                tracking_uri=tracking_uri,
            ) as active:
                mlflow.log_metrics(metrics)
                mlflow.log_text(evals[m].per_label.round(4).to_csv(), "per_area.csv")
                results[m]["run_id"] = active.info.run_id
    return results
