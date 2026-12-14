"""Phase 1: quick check of the area (topic:*) labels as a possible primary target. Validation folds only.

Same rows, folds and 2016 training start as the type task. Areas are multi-label, so the model is one
logistic regression per area (one-vs-rest) on word 1-2-gram TF-IDF of title + first 5,000 body characters.
Rows with no area label are left out (a missing area label is not the same as "no area"). This is a quick
look, not the final area model: no tuning, one feature view.

Metrics: precision@1 (is the top-scored area one of the true areas), micro-F1 and macro-F1 over areas at
threshold 0.5 (with the top-scored area always kept), against two baselines: the most frequent area for
every issue, and an area-name keyword match.

Predictions are saved to data/interim/predictions/area_check/ (local, not committed).

Usage: python scripts/phase1/area_check.py
"""

import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from triage.train.config import load_config
from triage.train.data import load_task_frame
from triage.train.splits import make_time_split

sys.stdout.reconfigure(encoding="utf-8")
cfg = load_config(Path("configs/baseline.yaml"))
df, _ = load_task_frame(cfg)
df = df[df.areas.apply(lambda a: a is not None and len(a) > 0)].reset_index(drop=True)
AREAS = sorted({a for xs in df.areas for a in xs})
START, w = datetime.date(2016, 1, 1), cfg.window


def text(d: pd.DataFrame) -> pd.Series:
    return d.title.fillna("") + " . " + d.body.fillna("").str.slice(0, 5000)


def indicator(d: pd.DataFrame) -> np.ndarray:
    return np.array([[a in xs for a in AREAS] for xs in d.areas])


def f1(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def score(Y: np.ndarray, P: np.ndarray, top: np.ndarray) -> dict[str, float]:
    tp, fp, fn = (Y & P).sum(0), (~Y & P).sum(0), (Y & ~P).sum(0)
    present = Y.sum(0) > 0
    return {
        "p@1": float(Y[np.arange(len(Y)), top].mean()),
        "micro_f1": f1(tp.sum(), fp.sum(), fn.sum()),
        "macro_f1": float(
            np.mean([f1(*t) for t in zip(tp[present], fp[present], fn[present], strict=True)])
        ),
    }


Ys, Ps, tops, Fs, Ks = [], [], [], [], []
issue_ids: list[np.ndarray] = []
for fold in w.folds:
    s = make_time_split(
        df,
        train_start=START,
        val_start=fold.val_start,
        val_end=fold.val_end,
        test_start=w.test_start,
    )
    tr, va = s.train, s.val
    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=5, max_features=100_000, sublinear_tf=True, lowercase=True
    )
    X, Xv = (
        vec.fit_transform(text(tr)),
        vec.transform(text(va)),
    )  # vocabulary from training rows only
    Ytr, Yv = indicator(tr), indicator(va)
    prob = np.zeros(Yv.shape)
    with threadpool_limits(limits=1):
        for j in range(len(AREAS)):
            if Ytr[:, j].sum() < 5:
                continue
            m = LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=300).fit(
                X, Ytr[:, j]
            )
            prob[:, j] = m.predict_proba(Xv)[:, 1]
    top = prob.argmax(1)
    pred = prob >= 0.5
    pred[np.arange(len(pred)), top] = True
    freq = Ytr.sum(0).argmax()
    Pf = np.zeros_like(Yv)
    Pf[:, freq] = True
    Pk = np.array([[a.split(":")[1] in t for a in AREAS] for t in text(va).str.lower()])
    issue_ids.append(va.issue_number.to_numpy())
    Ys.append(Yv)
    Ps.append(pred)
    tops.append(top)
    Fs.append(Pf)
    Ks.append(Pk)
    print(
        f"fold {fold.val_start}: train {len(tr):,} val {len(va):,}  p@1 {score(Yv, pred, top)['p@1']:.3f}",
        flush=True,
    )

Y, P = np.vstack(Ys), np.vstack(Ps)
# Save the predictions (local only, data/ is gitignored) so errors can be read without retraining.
OUT = Path("data/interim/predictions/area_check")
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(
    {
        "issue_number": np.concatenate(issue_ids),
        "true": [[AREAS[j] for j in np.flatnonzero(r)] for r in Y],
        "pred": [[AREAS[j] for j in np.flatnonzero(r)] for r in P],
        "top": [AREAS[j] for j in np.concatenate(tops)],
    }
).to_parquet(OUT / "lr_balanced__2016-01-01.parquet")
top = np.concatenate(tops)
Pf, Pk = np.vstack(Fs), np.vstack(Ks)
print(f"\npooled validation issues with an area label: {len(Y):,}; areas: {len(AREAS)}")
for name, pp, tt in [
    ("most-frequent-area", Pf, np.full(len(Y), Pf[0].argmax())),
    ("area-name keyword", Pk, np.where(Pk.any(1), Pk.argmax(1), Pf[0].argmax())),
    ("logistic regression (balanced, OvR)", P, top),
]:
    r = score(Y, pp, tt)
    print(
        f"  {name:36s} p@1 {r['p@1']:.3f}  micro-F1 {r['micro_f1']:.3f}  macro-F1 {r['macro_f1']:.3f}"
    )
print("\nper-area F1 (logistic regression), support in pooled validation:")
tp, fp, fn = (Y & P).sum(0), (~Y & P).sum(0), (Y & ~P).sum(0)
for j in np.argsort(-Y.sum(0)):
    if Y[:, j].sum():
        print(f"  {AREAS[j]:20s} n={int(Y[:, j].sum()):5d}  F1 {f1(tp[j], fp[j], fn[j]):.2f}")
