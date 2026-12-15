"""Flag baselines: four independent yes/no questions about an issue, on rolling-origin folds.

Flags: regression ("it worked in an earlier version"), crash, usability, performance. They come
from the
repository's labels (label mapping v1) and are read at the same time as the other labels. A flag is
a
binary label per issue, so this is the multi-label setting of the area task with four labels and no
"top area": an issue may have no flag at all.

Models:
- none:        predicts no flag for every issue. The floor (F1 is 0 for every flag).
- keywords:    fixed word lists, written from general knowledge of these terms, not from the data.
- lr_balanced: one logistic regression per flag (balanced class weights) on word 1-2-gram TF-IDF of
the
               title plus the first 5,000 body characters; predicted when the probability is at
               least 0.5.
               Untuned (flags are report-only), the same settings as the area default.

Metrics (src/triage/eval/multilabel.py, whole ISO weeks resampled): macro-F1 over the four flags
(headline), micro-F1 and per-flag F1. Precision@1 is not meaningful for flags and is not reported.
Only creation-time text is used; the TF-IDF vocabulary is fitted on the training rows of each fold.
"""

from __future__ import annotations

import re
import time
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
from triage.train.config import FlagsConfig, load_flags_config
from triage.train.splits import make_time_split
from triage.train.tracking import tracked_run

FLAGS = ["flag_regression", "flag_crash", "flag_usability", "flag_performance"]
BODY_CHARS = 5000
LR_PARAMS: dict[str, Any] = {"alpha": 0.1, "class_weight": "balanced", "max_iter": 300}
MIN_POSITIVES = 5

# Word lists chosen before looking at any flag results. Matched on lowercase title + body start.
KEYWORDS: dict[str, re.Pattern[str]] = {
    "flag_regression": re.compile(
        r"regression|used to work|worked (fine )?(in|before|on)|no longer work|stopped working|"
        r"broke(n)? (in|since|after)|worked in (3|4)\.|since (3|4)\.\d|works in (3|4)\.\d"
    ),
    "flag_crash": re.compile(
        r"crash|segfault|segmentation fault|fatal error|core dumped|sigsegv|freez|\bhang(s|ing)?\b"
    ),
    "flag_usability": re.compile(
        r"usabilit|\bux\b|unintuitive|confusing|inconvenient|annoying|hard to (find|use)"
    ),
    "flag_performance": re.compile(
        r"\bslow|\blag(s|gy|ging)?\b|performance|\bfps\b|memory leak|high cpu|stutter|bottleneck"
    ),
}


class FlagPrediction:
    """Predictions of one model on one block of issues (a fold, or the pooled folds)."""

    def __init__(
        self,
        model: str,
        fold: str,
        issue_numbers: np.ndarray,
        groups: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        prob: np.ndarray,
        n_train: int = 0,
        fit_seconds: float = 0.0,
    ) -> None:
        self.model, self.fold = model, fold
        self.issue_numbers, self.groups = issue_numbers, groups
        self.y_true, self.y_pred, self.prob = y_true, y_pred, prob
        self.n_train, self.fit_seconds = n_train, fit_seconds

    @property
    def top(self) -> np.ndarray:
        """The multi-label metrics need a 'top' index; flags do not use precision@1, so it is a
        dummy."""
        return np.zeros(len(self.y_true), dtype=np.int64)


def load_flags_frame(cfg: FlagsConfig, root: Path = Path(".")) -> pd.DataFrame:
    mapping = load_mapping(root / cfg.dataset.mapping)
    df = load_processed(root / cfg.dataset.processed, mapping)
    df = df[df["labels_settled"]]
    return df.sort_values("created_at").reset_index(drop=True)


def _text(d: pd.DataFrame) -> pd.Series:
    return d["title"].fillna("") + " . " + d["body"].fillna("").str.slice(0, BODY_CHARS)


def _flags(d: pd.DataFrame) -> np.ndarray:
    return np.column_stack([d[f].to_numpy(dtype=bool) for f in FLAGS])


def fit_predict(
    tr: pd.DataFrame, va: pd.DataFrame, cfg: FlagsConfig, label: str, *, alpha: float = 0.1
) -> list[FlagPrediction]:
    """Fit every configured model on `tr` and predict `va` (a validation fold, or the final
    test)."""
    y_tr, y_va = _flags(tr), _flags(va)
    issue_numbers = va["issue_number"].to_numpy()
    groups = week_groups(va["created_at"])
    out: list[FlagPrediction] = []
    for model in cfg.models:
        t0 = time.perf_counter()
        prob = np.zeros(y_va.shape)
        if model == "none":
            pred = np.zeros_like(y_va)
        elif model == "keywords":
            text = _text(va).str.lower()
            pred = np.column_stack([text.str.contains(KEYWORDS[f]).to_numpy() for f in FLAGS])
            prob = pred.astype(float)
        else:
            vec = TfidfVectorizer(
                ngram_range=(1, 2), min_df=5, max_features=100_000, sublinear_tf=True
            )
            x_tr, x_va = vec.fit_transform(_text(tr)), vec.transform(_text(va))
            with threadpool_limits(limits=1):  # fixed BLAS thread count: results do not drift
                for j in range(len(FLAGS)):
                    if y_tr[:, j].sum() >= MIN_POSITIVES:
                        m = LogisticRegression(**(LR_PARAMS | {"alpha": alpha})).fit(
                            x_tr, y_tr[:, j]
                        )
                        prob[:, j] = m.predict_proba(x_va)[:, 1]
            pred = prob >= 0.5
        out.append(
            FlagPrediction(
                model=model,
                fold=label,
                issue_numbers=issue_numbers,
                groups=groups,
                y_true=y_va,
                y_pred=pred,
                prob=prob,
                n_train=len(tr),
                fit_seconds=time.perf_counter() - t0,
            )
        )
    return out


def pool(parts: list[FlagPrediction]) -> FlagPrediction:
    return FlagPrediction(
        model=parts[0].model,
        fold="pooled",
        issue_numbers=np.concatenate([p.issue_numbers for p in parts]),
        groups=np.concatenate([p.groups for p in parts]),
        y_true=np.vstack([p.y_true for p in parts]),
        y_pred=np.vstack([p.y_pred for p in parts]),
        prob=np.vstack([p.prob for p in parts]),
        n_train=parts[-1].n_train,
        fit_seconds=sum(p.fit_seconds for p in parts),
    )


def score(p: FlagPrediction, cfg: FlagsConfig, n_boot: int | None = None) -> MultiLabelEvaluation:
    return evaluate_multilabel(
        p.y_true,
        p.y_pred,
        p.top,
        FLAGS,
        groups=p.groups,
        n_boot=n_boot or cfg.evaluation.n_boot,
        ci_level=cfg.evaluation.ci_level,
        seed=cfg.seed,
    )


def metrics_without_p_at_1(ev: MultiLabelEvaluation, prefix: str) -> dict[str, float]:
    return {k: v for k, v in ev.to_metrics(prefix).items() if "p_at_1" not in k}


def save_predictions(root: Path, p: FlagPrediction, start: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{p.model}__{start}__{p.fold.split('..')[0]}.parquet"
    frame = {"issue_number": p.issue_numbers, "week": p.groups}
    for j, f in enumerate(FLAGS):
        frame[f"true_{f}"] = p.y_true[:, j]
        frame[f"pred_{f}"] = p.y_pred[:, j]
        frame[f"prob_{f}"] = p.prob[:, j]
    pd.DataFrame(frame).to_parquet(path, index=False)
    return path


def run(
    config_path: Path,
    *,
    log_to_mlflow: bool = True,
    predictions_dir: Path | None = None,
    tracking_uri: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit every model on every fold, pool, score, compare, log. Returns pooled metrics per
    model."""
    cfg = load_flags_config(config_path)
    df = load_flags_frame(cfg)
    folds = cfg.window.folds
    by_model: dict[str, list[FlagPrediction]] = {m: [] for m in cfg.models}
    for i, fold in enumerate(folds):
        t0 = time.perf_counter()
        s = make_time_split(
            df,
            train_start=cfg.train_start,
            val_start=fold.val_start,
            val_end=fold.val_end,
            test_start=cfg.window.test_start,
        )
        for p in fit_predict(s.train, s.val, cfg, f"{fold.val_start}..{fold.val_end}"):
            by_model[p.model].append(p)
            if predictions_dir is not None:
                save_predictions(predictions_dir, p, str(cfg.train_start))
        print(
            f"[{time.strftime('%H:%M:%S')}] fold {i + 1}/{len(folds)} {fold.val_start} "
            f"({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )
    pooled = {m: pool(parts) for m, parts in by_model.items()}
    evals = {m: score(p, cfg) for m, p in pooled.items()}
    e = cfg.evaluation
    mapping_version = load_mapping(Path(cfg.dataset.mapping)).version
    results: dict[str, dict[str, Any]] = {}
    for m, p in pooled.items():
        metrics = metrics_without_p_at_1(evals[m], "val_")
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
            for k in ("macro_f1", "micro_f1"):
                metrics[f"diff_vs_{other}_{k}"] = float(getattr(d, k))
                metrics[f"diff_vs_{other}_{k}_ci_low"] = d.ci[k].low
                metrics[f"diff_vs_{other}_{k}_ci_high"] = d.ci[k].high
        for fp in by_model[m]:
            fe = score(fp, cfg, n_boot=100)
            metrics[f"fold_{fp.fold.split('..')[0]}_macro_f1"] = fe.macro_f1
        metrics["fit_seconds"] = p.fit_seconds
        results[m] = metrics
        if log_to_mlflow:
            with tracked_run(
                cfg,
                run_name=f"flags-{m}-from-{cfg.train_start}-pooled",
                extra_params={
                    "model": m,
                    "task": "flags",
                    "train_start": str(cfg.train_start),
                    "n_val": len(p.y_true),
                }
                | ({f"model.{k}": v for k, v in LR_PARAMS.items()} if m == "lr_balanced" else {}),
                mapping_version=mapping_version,
                tracking_uri=tracking_uri,
            ) as active:
                mlflow.log_metrics(metrics)
                mlflow.log_text(evals[m].per_label.round(4).to_csv(), "per_flag.csv")
                results[m]["run_id"] = active.info.run_id
    return results
