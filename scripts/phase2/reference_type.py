"""Phase 2 reference: the tuned type logistic regression (balanced, C = 1) on the last two folds.

Phase 2 searches on the last validation fold and checks the winner on the fold before it (decisions.md,
2026-12-15). The Phase 1 tuning runs did not keep predictions, so this re-fits the adopted setting on
those two folds and saves its predictions for paired comparisons against fine-tuned models. Validation
only; the test period is never read. One MLflow run per fold in `issue-triage/phase2-reference`.

Usage: python scripts/phase2/reference_type.py
"""

from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

from triage.features.text import TextFeaturizer
from triage.models.fitted import TfidfLogReg
from triage.train.baseline import (
    FoldPrediction,
    log_evaluation,
    save_predictions,
    score,
    week_groups,
)
from triage.train.config import load_config
from triage.train.data import load_task_frame
from triage.train.splits import make_time_split
from triage.train.tracking import tracked_run

MODEL = "tfidf_lr_balanced_c1"
C = 1.0
FOLD_STARTS = (date(2024, 1, 1), date(2024, 7, 1))  # the check fold, then the search fold
OUT = Path("data/interim/predictions/phase2_reference")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    cfg = load_config(Path("configs/baseline.yaml"))
    df, mapping = load_task_frame(cfg)
    classes = sorted(df["type"].unique())
    start = date(2016, 1, 1)
    run_cfg = cfg.model_copy(update={"experiment": "issue-triage/phase2-reference"})
    for fold in (f for f in cfg.window.folds if f.val_start in FOLD_STARTS):
        s = make_time_split(
            df,
            train_start=start,
            val_start=fold.val_start,
            val_end=fold.val_end,
            test_start=cfg.window.test_start,
        )
        t0 = time.perf_counter()
        fz = TextFeaturizer()
        x_tr, x_va = (
            fz.fit_transform(s.train),
            fz.transform(s.val),
        )  # vocabulary from training rows only
        model = TfidfLogReg(class_weight="balanced", C=C).fit(s.train, x_tr)
        p = FoldPrediction(
            model=MODEL,
            train_start=str(start),
            fold=f"{fold.val_start}..{fold.val_end}",
            n_train=len(s.train),
            y_true=s.val["type"].to_numpy(),
            y_pred=model.predict(s.val, x_va),
            groups=week_groups(s.val["created_at"]),
            issue_numbers=s.val["issue_number"].to_numpy(),
            fit_seconds=time.perf_counter() - t0,
            n_features=fz.n_features,
            params=model.params() | fz.params(),
        )
        ev = score(p, classes, cfg)
        save_predictions(OUT, p)
        with tracked_run(
            run_cfg,
            run_name=f"{MODEL}-{p.fold}",
            extra_params={
                "model": MODEL,
                "train_start": str(start),
                "fold": p.fold,
                "n_val": len(p.y_true),
            },
            mapping_version=mapping.version,
        ) as active:
            log_evaluation(ev, p)
            run_id = active.info.run_id
        lo, hi = ev.ci["macro_f1"].low, ev.ci["macro_f1"].high
        print(
            f"fold {p.fold}: n={len(p.y_true):,} macro-F1 {ev.macro_f1:.3f} [{lo:.3f}, {hi:.3f}] "
            f"acc {ev.accuracy:.3f} run {run_id} ({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
