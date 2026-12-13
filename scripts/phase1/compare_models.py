"""Phase 1: paired comparisons between models on the pooled validation folds (test period unused).

Reads the saved per-fold predictions (data/interim/predictions/<config>/), so nothing is retrained.
Every comparison uses the paired bootstrap from triage.eval.metrics: both models are scored on the
same resampled ISO weeks, and "A beats B" needs the whole macro-F1 interval above 0.

Usage: python scripts/phase1/compare_models.py
"""

from pathlib import Path

import numpy as np

from triage.eval.metrics import evaluate, paired_difference
from triage.train.baseline import FoldPrediction, load_pooled_predictions
from triage.train.config import load_config

ROOT = Path("data/interim/predictions")
cfg = load_config(Path("configs/baseline.yaml"))
folds = cfg.window.folds
CLASSES = ["bug", "discussion", "documentation", "enhancement"]
N_BOOT, SEED = 1000, cfg.seed


def load(config: str, model: str, start: str) -> FoldPrediction | None:
    try:
        return load_pooled_predictions(ROOT / config, model, start, folds)
    except FileNotFoundError:
        return None


models: dict[str, FoldPrediction | None] = {
    "majority": load("baseline", "majority", "2019-01-01"),
    "keywords": load("baseline", "keywords", "2019-01-01"),
    "lr 2016": load("baseline", "tfidf_lr", "2016-01-01"),
    "lr 2019": load("baseline", "tfidf_lr", "2019-01-01"),
    "lr 2022": load("baseline", "tfidf_lr", "2022-01-01"),
    "lr_bal 2016": load("baseline", "tfidf_lr_balanced", "2016-01-01"),
    "lr_bal 2019": load("baseline", "tfidf_lr_balanced", "2019-01-01"),
    "lr_bal 2022": load("baseline", "tfidf_lr_balanced", "2022-01-01"),
    "lgbm 2019": load("baseline_lgbm", "lgbm", "2019-01-01"),
    "lgbm_bal 2019": load("baseline_lgbm", "lgbm_balanced", "2019-01-01"),
}
available = {k: v for k, v in models.items() if v is not None}
reference = next(iter(available.values()))
for name, p in available.items():
    if not np.array_equal(p.issue_numbers, reference.issue_numbers):
        raise SystemExit(f"{name}: validation rows differ from the others; cannot pair")
print(f"pooled validation issues: {len(reference.y_true):,}\n")

print("per model (pooled):")
for name, p in available.items():
    ev = evaluate(p.y_true, p.y_pred, CLASSES, groups=p.groups, n_boot=N_BOOT, seed=SEED)
    f1 = " ".join(f"{c[:4]} {ev.per_class.loc[c, 'f1']:.3f}" for c in CLASSES)
    print(
        f"  {name:14s} macro-F1 {ev.macro_f1:.3f} [{ev.ci['macro_f1'].low:.3f}, "
        f"{ev.ci['macro_f1'].high:.3f}]  acc {ev.accuracy:.3f}  F1: {f1}"
    )

pairs = [
    ("lr_bal 2016", "keywords", "best linear model vs the keyword bar"),
    ("lr_bal 2016", "majority", "best linear model vs always-bug"),
    ("lr_bal 2016", "lr 2016", "class weights (2016 start)"),
    ("lr_bal 2019", "lr 2019", "class weights (2019 start)"),
    ("lr_bal 2022", "lr 2022", "class weights (2022 start)"),
    ("lr_bal 2016", "lr_bal 2019", "training window 2016 vs 2019"),
    ("lr_bal 2019", "lr_bal 2022", "training window 2019 vs 2022"),
    ("lr_bal 2016", "lr_bal 2022", "training window 2016 vs 2022"),
    ("lgbm 2019", "keywords", "LightGBM vs the keyword bar"),
    ("lgbm_bal 2019", "lgbm 2019", "class weights (LightGBM)"),
    ("lgbm_bal 2019", "lr_bal 2019", "LightGBM balanced vs logistic regression balanced"),
]
print("\npaired differences (A minus B), macro-F1 and accuracy, 95% interval:")
for a, b, why in pairs:
    if a not in available or b not in available:
        continue
    pa, pb = available[a], available[b]
    d = paired_difference(
        pa.y_true, pa.y_pred, pb.y_pred, CLASSES, groups=pa.groups, n_boot=N_BOOT, seed=SEED
    )
    verdict = (
        "A better"
        if d.a_beats_b
        else ("B better" if d.macro_f1_ci.high < 0 else "no clear difference")
    )
    print(
        f"  {a:14s} - {b:14s} macro-F1 {d.macro_f1:+.3f} [{d.macro_f1_ci.low:+.3f}, "
        f"{d.macro_f1_ci.high:+.3f}]  acc {d.accuracy:+.3f} [{d.accuracy_ci.low:+.3f}, "
        f"{d.accuracy_ci.high:+.3f}]  -> {verdict}   ({why})"
    )
