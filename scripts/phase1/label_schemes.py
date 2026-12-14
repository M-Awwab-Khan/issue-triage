"""Phase 1: macro-F1 of the saved baseline predictions under alternative label schemes.

Post-hoc collapse of the 4-class predictions (nothing is retrained; validation folds only). Macro-F1 is NOT
comparable across schemes: fewer classes raise it mechanically, so compare each model to the majority and
keyword baselines inside the same scheme.

Usage: python scripts/phase1/label_schemes.py
"""
import sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
from triage.eval.metrics import evaluate
from triage.train.baseline import load_pooled_predictions
from triage.train.config import load_config
cfg = load_config(Path("configs/baseline.yaml")); R = Path("data/interim/predictions/baseline")
M = {"majority": ("majority","2019-01-01"), "keywords": ("keywords","2019-01-01"), "LR unweighted": ("tfidf_lr","2016-01-01"), "LR balanced": ("tfidf_lr_balanced","2016-01-01")}
def run(name, mapf, classes, keep=None):
    print(f"\n{name}  classes={classes}")
    for lab,(m,s) in M.items():
        p = load_pooled_predictions(R, m, s, cfg.window.folds)
        t, q = mapf(p.y_true), mapf(p.y_pred); g = p.groups
        k = np.ones(len(t), bool) if keep is None else keep(p.y_true)
        ev = evaluate(t[k], q[k], classes, groups=g[k], n_boot=1000, seed=cfg.seed)
        pc = " ".join(f"{c[:4]} {ev.per_class.loc[c,'f1']:.2f}" for c in classes)
        print(f"  {lab:14s} n={k.sum():5d} macro-F1 {ev.macro_f1:.3f} [{ev.ci['macro_f1'].low:.3f},{ev.ci['macro_f1'].high:.3f}] acc {ev.accuracy:.3f}  {pc}")
ident = lambda a: a
run("A  keep 4 classes", ident, ["bug","discussion","documentation","enhancement"])
run("B  3 classes: discussion merged into 'other' with documentation", lambda a: np.where(np.isin(a,["discussion","documentation"]),"other",a), ["bug","enhancement","other"])
run("C  binary bug vs non-bug", lambda a: np.where(a=="bug","bug","non-bug"), ["bug","non-bug"])
