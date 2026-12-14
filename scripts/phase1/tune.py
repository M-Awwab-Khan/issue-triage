"""Phase 1: tune the logistic regressions on the validation folds only (the test period is never read).

Selection rule, fixed before running: among the trials, take the highest pooled validation macro-F1,
and adopt it only if its paired macro-F1 difference to the current default has an interval entirely
above 0 (same paired bootstrap as every other comparison). Otherwise the default stays. The test set
is the clean check on the choice, because picking the best of several trials on the same folds is
mildly optimistic.

  type: balanced TF-IDF logistic regression, C in {1, 3, 10 (default), 30}, 2016 start.
  area: one-vs-rest balanced logistic regression, C in {1, 3, 10 (default), 30, 100} and the
        probability threshold in {0.3, 0.4, 0.5 (default), 0.6, 0.7} (the top area is always kept).

Every trial is one MLflow run in the experiment `issue-triage/phase1-tuning`. Results are also written
to data/interim/tuning_<task>.json.

Usage: python scripts/phase1/tune.py type|area
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from triage.eval.metrics import evaluate, paired_difference
from triage.eval.multilabel import evaluate_multilabel, paired_difference_multilabel
from triage.features.text import TextFeaturizer
from triage.train import area as A
from triage.train.baseline import week_groups
from triage.train.config import load_area_config, load_config
from triage.train.data import load_task_frame
from triage.train.splits import make_time_split
from triage.train.tracking import tracked_run

EXPERIMENT = "issue-triage/phase1-tuning"
TYPE_C = [1.0, 3.0, 10.0, 30.0]
AREA_C = [1.0, 3.0, 10.0, 30.0, 100.0]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
DEFAULT_C, DEFAULT_THR = 10.0, 0.5


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tune_type() -> list[dict[str, Any]]:
    cfg = load_config(Path("configs/baseline.yaml"))
    df, mapping = load_task_frame(cfg)
    classes = sorted(df["type"].unique())
    start = next(s for s in cfg.window.train_starts if str(s) == "2016-01-01")
    preds: dict[float, list[np.ndarray]] = {c: [] for c in TYPE_C}
    y_true, groups = [], []
    for i, fold in enumerate(cfg.window.folds):
        s = make_time_split(
            df,
            train_start=start,
            val_start=fold.val_start,
            val_end=fold.val_end,
            test_start=cfg.window.test_start,
        )
        t0 = time.perf_counter()
        fz = TextFeaturizer()
        x_tr, x_va = fz.fit_transform(s.train), fz.transform(s.val)
        say(f"fold {i + 1}: features {x_tr.shape} in {time.perf_counter() - t0:.0f}s")
        y_true.append(s.val["type"].to_numpy())
        groups.append(week_groups(s.val["created_at"]))
        for c in TYPE_C:
            t0 = time.perf_counter()
            with threadpool_limits(limits=1), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = LogisticRegression(
                    alpha=1.0 / c, max_iter=300, class_weight="balanced", random_state=cfg.seed
                ).fit(x_tr, s.train["type"].to_numpy())
            preds[c].append(np.asarray(m.predict(x_va), dtype=object))
            say(f"  C={c:g}: fit+predict {time.perf_counter() - t0:.0f}s")
    yt, g = np.concatenate(y_true), np.concatenate(groups)
    pooled = {c: np.concatenate(p) for c, p in preds.items()}
    base = pooled[DEFAULT_C]
    rows = []
    for c in TYPE_C:
        ev = evaluate(yt, pooled[c], classes, groups=g, n_boot=cfg.evaluation.n_boot, seed=cfg.seed)
        d = paired_difference(
            yt, pooled[c], base, classes, groups=g, n_boot=cfg.evaluation.n_boot, seed=cfg.seed
        )
        metrics = ev.to_metrics("val_") | {
            "diff_vs_default_macro_f1": d.macro_f1,
            "diff_vs_default_macro_f1_ci_low": d.macro_f1_ci.low,
            "diff_vs_default_macro_f1_ci_high": d.macro_f1_ci.high,
        }
        rows.append(
            {
                "C": c,
                "macro_f1": ev.macro_f1,
                "ci": [ev.ci["macro_f1"].low, ev.ci["macro_f1"].high],
                "accuracy": ev.accuracy,
                "diff": d.macro_f1,
                "diff_ci": [d.macro_f1_ci.low, d.macro_f1_ci.high],
                "adopt": bool(d.a_beats_b),
            }
        )
        log_trial(
            cfg.model_copy(update={"experiment": EXPERIMENT}),
            f"type-lr-C{c:g}",
            {"task": "type", "C": c},
            metrics,
        )
    return rows


def tune_area() -> list[dict[str, Any]]:
    cfg = load_area_config(Path("configs/area.yaml"))
    df, areas = A.load_area_frame(cfg)
    n_areas = len(areas)
    probs: dict[float, list[np.ndarray]] = {c: [] for c in AREA_C}
    y_true, groups = [], []
    for i, fold in enumerate(cfg.window.folds):
        s = make_time_split(
            df,
            train_start=cfg.train_start,
            val_start=fold.val_start,
            val_end=fold.val_end,
            test_start=cfg.window.test_start,
        )
        tr, va = s.train, s.val
        y_tr, y_va = A._indicator(tr, areas), A._indicator(va, areas)
        y_true.append(y_va)
        groups.append(week_groups(va["created_at"]))
        t0 = time.perf_counter()
        vec = A.TfidfVectorizer(
            ngram_range=(1, 2), min_df=5, max_features=100_000, sublinear_tf=True
        )
        x_tr, x_va = vec.fit_transform(A._text(tr)), vec.transform(A._text(va))
        say(f"fold {i + 1}: features {x_tr.shape} in {time.perf_counter() - t0:.0f}s")
        for c in AREA_C:
            t0 = time.perf_counter()
            p = np.zeros(y_va.shape)
            with threadpool_limits(limits=1), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for j in range(n_areas):
                    if y_tr[:, j].sum() >= A.MIN_POSITIVES:
                        m = LogisticRegression(
                            alpha=1.0 / c, max_iter=300, class_weight="balanced"
                        ).fit(x_tr, y_tr[:, j])
                        p[:, j] = m.predict_proba(x_va)[:, 1]
            probs[c].append(p)
            say(f"  C={c:g}: {time.perf_counter() - t0:.0f}s")
    y, g = np.vstack(y_true), np.concatenate(groups)
    pooled = {c: np.vstack(p) for c, p in probs.items()}

    def predict(c: float, thr: float) -> tuple[np.ndarray, np.ndarray]:
        p = pooled[c]
        top = p.argmax(axis=1)
        pred = p >= thr
        pred[np.arange(len(pred)), top] = True
        return pred, top

    base_pred, base_top = predict(DEFAULT_C, DEFAULT_THR)
    rows = []
    n_boot = cfg.evaluation.n_boot
    for c in AREA_C:
        for thr in THRESHOLDS:
            pred, top = predict(c, thr)
            ev = evaluate_multilabel(y, pred, top, areas, groups=g, n_boot=n_boot, seed=cfg.seed)
            d = paired_difference_multilabel(
                y, pred, top, base_pred, base_top, groups=g, n_boot=n_boot, seed=cfg.seed
            )
            metrics = ev.to_metrics("val_") | {
                f"diff_vs_default_{k}{suffix}": v
                for k in ("macro_f1", "micro_f1", "p_at_1")
                for suffix, v in (
                    ("", getattr(d, k)),
                    ("_ci_low", d.ci[k].low),
                    ("_ci_high", d.ci[k].high),
                )
            }
            rows.append(
                {
                    "C": c,
                    "threshold": thr,
                    "macro_f1": ev.macro_f1,
                    "ci": [ev.ci["macro_f1"].low, ev.ci["macro_f1"].high],
                    "micro_f1": ev.micro_f1,
                    "p_at_1": ev.p_at_1,
                    "diff": d.macro_f1,
                    "diff_ci": [d.ci["macro_f1"].low, d.ci["macro_f1"].high],
                    "adopt": bool(d.a_beats_b),
                }
            )
            log_trial(
                cfg.model_copy(update={"experiment": EXPERIMENT}),
                f"area-lr-C{c:g}-thr{thr:g}",
                {"task": "area", "C": c, "threshold": thr},
                metrics,
            )
    return rows


def log_trial(cfg: Any, name: str, params: dict[str, Any], metrics: dict[str, float]) -> None:
    with tracked_run(cfg, run_name=name, extra_params=params | {"split": "validation-pooled"}):
        mlflow.log_metrics(metrics)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    task = sys.argv[1] if len(sys.argv) > 1 else ""
    if task not in ("type", "area"):
        raise SystemExit("usage: tune.py type|area")
    rows = tune_type() if task == "type" else tune_area()
    out = Path(f"data/interim/tuning_{task}.json")
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    best = max(rows, key=lambda r: r["macro_f1"])
    say("trials (macro-F1 [interval]; diff to default [interval]; adopt):")
    for r in rows:
        key = f"C={r['C']:g}" + (f" thr={r['threshold']:g}" if "threshold" in r else "")
        mark = " <- best" if r is best else ""
        print(
            f"  {key:16s} {r['macro_f1']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]  "
            f"diff {r['diff']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]  "
            f"{'ADOPT' if r['adopt'] else '-'}{mark}"
        )
    chosen = best if best["adopt"] else None
    print("\nselected:", chosen if chosen else f"default (C={DEFAULT_C:g}); best did not beat it")


if __name__ == "__main__":
    main()
