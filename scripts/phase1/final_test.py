"""Phase 1 "done when": score the chosen baselines ONCE on the test period and log them.

Run this only after every setting is fixed on the validation folds (scripts/phase1/tune.py). Nothing
here chooses anything: the logistic regression settings come from the command line, the models train
on all labelled history before the test period (`make_final_split`: created in [train_start,
test_start), label arrived by test_start), and the test period (test_start onward, from
configs/baseline.yaml) is scored once. A results file under data/interim/ records that it was done
and the script refuses to run again for the same task unless --force is given, so a second look at
the test set cannot happen by accident.

Scored, per task: majority, keyword rules and the balanced logistic regression, with 95% intervals
(whole ISO weeks resampled) and paired differences. The type task also reports bug vs non-bug.

Usage:
  python scripts/phase1/final_test.py type --c 10
  python scripts/phase1/final_test.py area --c 10 --threshold 0.5
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import mlflow
import numpy as np

from triage.eval.metrics import evaluate, paired_difference
from triage.eval.multilabel import evaluate_multilabel, paired_difference_multilabel
from triage.features.text import TextFeaturizer
from triage.models.fitted import TfidfLogReg
from triage.models.registry import FACTORIES
from triage.train import area as A
from triage.train.baseline import week_groups
from triage.train.config import load_area_config, load_config
from triage.train.data import load_task_frame
from triage.train.splits import make_final_split
from triage.train.tracking import tracked_run

EXPERIMENT = "issue-triage/phase1-test"
TRAIN_START = date(2016, 1, 1)


def binary(a: np.ndarray) -> np.ndarray:
    return np.where(a == "bug", "bug", "non-bug")


def final_type(c: float) -> dict[str, Any]:
    cfg = load_config(Path("configs/baseline.yaml"))
    df, mapping = load_task_frame(cfg)
    train, test = make_final_split(
        df, train_start=TRAIN_START, test_start=cfg.window.test_start, test_end=cfg.window.test_end
    )
    classes = sorted(df["type"].unique())
    y, groups = test["type"].to_numpy(), week_groups(test["created_at"])
    print(f"type: train {len(train):,} test {len(test):,} {test['type'].value_counts().to_dict()}")
    preds: dict[str, np.ndarray] = {}
    for name in ("majority", "keywords"):
        preds[name] = FACTORIES[name]().fit(train, None).predict(test, None)
    fz = TextFeaturizer()
    x_tr = fz.fit_transform(train)  # vocabulary from the training rows only
    lr = TfidfLogReg(class_weight="balanced", C=c).fit(train, x_tr)
    preds["tfidf_lr_balanced"] = lr.predict(test, fz.transform(test))
    n_boot, seed = cfg.evaluation.n_boot, cfg.seed
    out: dict[str, Any] = {"n_train": len(train), "n_test": len(test), "C": c}
    run_cfg = cfg.model_copy(update={"experiment": EXPERIMENT})
    for name, p in preds.items():
        ev = evaluate(y, p, classes, groups=groups, n_boot=n_boot, seed=seed)
        evb = evaluate(
            binary(y), binary(p), ["bug", "non-bug"], groups=groups, n_boot=n_boot, seed=seed
        )
        metrics = ev.to_metrics("test_") | evb.to_metrics("test_binary_")
        for other in ("majority", "keywords"):
            if other == name:
                continue
            d = paired_difference(
                y, p, preds[other], classes, groups=groups, n_boot=n_boot, seed=seed
            )
            db = paired_difference(
                binary(y),
                binary(p),
                binary(preds[other]),
                ["bug", "non-bug"],
                groups=groups,
                n_boot=n_boot,
                seed=seed,
            )
            metrics |= {
                f"diff_vs_{other}_macro_f1": d.macro_f1,
                f"diff_vs_{other}_macro_f1_ci_low": d.macro_f1_ci.low,
                f"diff_vs_{other}_macro_f1_ci_high": d.macro_f1_ci.high,
                f"diff_vs_{other}_binary_macro_f1": db.macro_f1,
                f"diff_vs_{other}_binary_macro_f1_ci_low": db.macro_f1_ci.low,
                f"diff_vs_{other}_binary_macro_f1_ci_high": db.macro_f1_ci.high,
            }
        params = {
            "model": name,
            "task": "type",
            "split": "test",
            "train_start": str(TRAIN_START),
            "n_train": len(train),
            "n_test": len(test),
        }
        if name == "tfidf_lr_balanced":
            params |= {f"model.{k}": v for k, v in lr.params().items()}
        with tracked_run(
            run_cfg,
            run_name=f"test-type-{name}",
            extra_params=params,
            mapping_version=mapping.version,
        ) as active:
            mlflow.log_metrics(metrics)
            mlflow.log_text(ev.per_class.round(4).to_csv(), "per_class.csv")
            out[name] = metrics | {"run_id": active.info.run_id}
    return out


def final_area(c: float, threshold: float) -> dict[str, Any]:
    cfg = load_area_config(Path("configs/area.yaml"))
    df, areas = A.load_area_frame(cfg)
    train, test = make_final_split(
        df, train_start=TRAIN_START, test_start=cfg.window.test_start, test_end=cfg.window.test_end
    )
    print(f"area: train {len(train):,} test {len(test):,}")
    preds = {
        p.model: p
        for p in A.fit_predict(train, test, areas, cfg, "test", alpha=1.0 / c, threshold=threshold)
    }
    n_boot, seed = cfg.evaluation.n_boot, cfg.seed
    out: dict[str, Any] = {
        "n_train": len(train),
        "n_test": len(test),
        "C": c,
        "threshold": threshold,
    }
    mapping_version = A.load_mapping(Path(cfg.dataset.mapping)).version
    for name, p in preds.items():
        ev = evaluate_multilabel(
            p.y_true, p.y_pred, p.top, areas, groups=p.groups, n_boot=n_boot, seed=seed
        )
        metrics = ev.to_metrics("test_")
        for other, q in preds.items():
            if other == name:
                continue
            d = paired_difference_multilabel(
                p.y_true,
                p.y_pred,
                p.top,
                q.y_pred,
                q.top,
                groups=p.groups,
                n_boot=n_boot,
                seed=seed,
            )
            for k in ("macro_f1", "micro_f1", "p_at_1"):
                metrics[f"diff_vs_{other}_{k}"] = float(getattr(d, k))
                metrics[f"diff_vs_{other}_{k}_ci_low"] = d.ci[k].low
                metrics[f"diff_vs_{other}_{k}_ci_high"] = d.ci[k].high
        params = {
            "model": name,
            "task": "area",
            "split": "test",
            "train_start": str(TRAIN_START),
            "n_train": len(train),
            "n_test": len(test),
        }
        if name == "lr_balanced":
            params |= {"model.C": c, "model.alpha": 1.0 / c, "model.threshold": threshold}
        with tracked_run(
            cfg.model_copy(update={"experiment": EXPERIMENT}),
            run_name=f"test-area-{name}",
            extra_params=params,
            mapping_version=mapping_version,
        ) as active:
            mlflow.log_metrics(metrics)
            mlflow.log_text(ev.per_label.round(4).to_csv(), "per_area.csv")
            out[name] = metrics | {"run_id": active.info.run_id}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["type", "area"])
    ap.add_argument(
        "--c", type=float, required=True, help="logistic regression C, fixed on validation"
    )
    ap.add_argument("--threshold", type=float, default=0.5, help="area probability threshold")
    ap.add_argument("--force", action="store_true", help="allow a second scoring of the test set")
    a = ap.parse_args()
    done = Path(f"data/interim/final_test_{a.task}.json")
    if done.exists() and not a.force:
        raise SystemExit(
            f"{done} exists: the {a.task} test set was already scored. Not scoring again."
        )
    result = final_type(a.c) if a.task == "type" else final_area(a.c, a.threshold)
    done.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for k, v in result.items():
        if isinstance(v, dict):
            print(
                f"{k:20s} macro-F1 {v['test_macro_f1']:.3f} [{v['test_macro_f1_ci_low']:.3f}, {v['test_macro_f1_ci_high']:.3f}]  run {v['run_id']}"
            )


if __name__ == "__main__":
    main()
