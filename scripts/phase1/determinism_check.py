"""Phase 1: is the class-weighted logistic regression deterministic? (see docs/results.md)

Refits the same model on the same features (2019 start, first fold) with default BLAS threads and
with one thread, and counts how many predictions differ. Takes about 6 minutes.
"""

import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from triage.features.text import TextFeaturizer
from triage.train.config import load_config
from triage.train.data import load_task_frame
from triage.train.splits import make_time_split

cfg = load_config(Path("configs/baseline.yaml"))
df, _ = load_task_frame(cfg)
w = cfg.window
f = w.folds[0]
s = make_time_split(
    df,
    train_start=w.train_starts[1],
    val_start=f.val_start,
    val_end=f.val_end,
    test_start=w.test_start,
)
t = time.time()
fz = TextFeaturizer()
X = fz.fit_transform(s.train)
Xv = fz.transform(s.val)
print(f"features ready in {time.time() - t:.0f}s: train {X.shape}", flush=True)
y = s.train["type"].to_numpy()


def fit(label, **kw):
    t = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = LogisticRegression(
            alpha=0.1, class_weight="balanced", max_iter=300, random_state=42, **kw
        ).fit(X, y)
    conv = [str(c.message)[:60] for c in caught if "converge" in str(c.message).lower()]
    pred = m.predict(Xv)
    print(
        f"{label}: {time.time() - t:.0f}s iters={m.n_iter_[0]} converged_warning={bool(conv)}",
        flush=True,
    )
    return m, pred


m1, p1 = fit("fit A (default threads)")
m2, p2 = fit("fit B (default threads)")
print(
    "A vs B: coefficients identical:",
    np.array_equal(m1.coef_, m2.coef_),
    "| max |diff|:",
    float(np.abs(m1.coef_ - m2.coef_).max()),
    "| predictions differing:",
    int((p1 != p2).sum()),
    "of",
    len(p1),
    flush=True,
)
with threadpool_limits(limits=1):
    m3, p3 = fit("fit C (1 thread)")
    m4, p4 = fit("fit D (1 thread)")
print(
    "C vs D: coefficients identical:",
    np.array_equal(m3.coef_, m4.coef_),
    "| predictions differing:",
    int((p3 != p4).sum()),
    flush=True,
)
print("A vs C (threads vs 1 thread): predictions differing:", int((p1 != p3).sum()), flush=True)
