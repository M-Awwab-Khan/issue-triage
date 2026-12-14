"""Phase 1: macro-F1 of the saved baseline predictions under alternative label schemes.

Post-hoc collapse of the 4-class predictions (nothing is retrained; validation folds only). Macro-F1 is
NOT comparable across schemes: fewer classes raise it mechanically, so compare each model to the
majority and keyword baselines inside the same scheme.

Usage: python scripts/phase1/label_schemes.py
"""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from triage.eval.metrics import evaluate
from triage.train.baseline import load_pooled_predictions
from triage.train.config import load_config

sys.stdout.reconfigure(encoding="utf-8")
cfg = load_config(Path("configs/baseline.yaml"))
ROOT = Path("data/interim/predictions/baseline")
MODELS = {
    "majority": ("majority", "2019-01-01"),
    "keywords": ("keywords", "2019-01-01"),
    "LR unweighted": ("tfidf_lr", "2016-01-01"),
    "LR balanced": ("tfidf_lr_balanced", "2016-01-01"),
}


def run(name: str, collapse: Callable[[np.ndarray], np.ndarray], classes: list[str]) -> None:
    print(f"\n{name}  classes={classes}")
    for label, (model, start) in MODELS.items():
        p = load_pooled_predictions(ROOT, model, start, cfg.window.folds)
        ev = evaluate(
            collapse(p.y_true),
            collapse(p.y_pred),
            classes,
            groups=p.groups,
            n_boot=1000,
            seed=cfg.seed,
        )
        per = " ".join(f"{c[:4]} {ev.per_class.loc[c, 'f1']:.2f}" for c in classes)
        print(
            f"  {label:14s} n={len(p.y_true):5d} macro-F1 {ev.macro_f1:.3f} "
            f"[{ev.ci['macro_f1'].low:.3f},{ev.ci['macro_f1'].high:.3f}] "
            f"acc {ev.accuracy:.3f}  {per}"
        )


run("A  keep 4 classes", lambda a: a, ["bug", "discussion", "documentation", "enhancement"])
run(
    "B  3 classes: discussion and documentation merged into 'other'",
    lambda a: np.where(np.isin(a, ["discussion", "documentation"]), "other", a),
    ["bug", "enhancement", "other"],
)
run(
    "C  binary bug vs non-bug",
    lambda a: np.where(a == "bug", "bug", "non-bug"),
    ["bug", "non-bug"],
)
