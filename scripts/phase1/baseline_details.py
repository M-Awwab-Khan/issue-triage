"""Phase 1: detail behind the trivial-baseline numbers (aggregates only, validation folds only).

Prints, for the pooled validation folds: per-class precision/recall/F1 with bootstrap intervals for
both baselines, how often each keyword rule fires and how often it is right, and the paired
bootstrap interval for (keywords - majority). The test period is never read.
"""

from pathlib import Path

import pandas as pd

from triage.eval.metrics import evaluate, paired_difference
from triage.models.baselines import RULES, KeywordRules
from triage.train import baseline
from triage.train.config import load_config
from triage.train.data import load_task_frame
from triage.train.splits import make_time_split

cfg = load_config(Path("configs/baseline.yaml"))
df, _ = load_task_frame(cfg)
classes = sorted(df["type"].unique())
START = "2019-01-01"  # both baselines give identical validation numbers for every training start

preds = [p for p in baseline.predict_folds(df, cfg) if p.train_start == START]
pooled = {m: baseline.pool([p for p in preds if p.model == m]) for m in ("majority", "keywords")}
mj, kw = pooled["majority"], pooled["keywords"]
if not (mj.y_true == kw.y_true).all():
    raise SystemExit("the two baselines must be scored on identical validation rows")
print(f"pooled validation issues: {len(mj.y_true):,}")

for name, p in pooled.items():
    ev = evaluate(p.y_true, p.y_pred, classes, groups=p.groups, n_boot=1000, seed=cfg.seed)
    print(
        f"\n{name}: macro-F1 {ev.macro_f1:.3f} [{ev.ci['macro_f1'].low:.3f}, {ev.ci['macro_f1'].high:.3f}]"
        f"  accuracy {ev.accuracy:.3f} [{ev.ci['accuracy'].low:.3f}, {ev.ci['accuracy'].high:.3f}]"
    )
    for c in classes:
        r = ev.per_class.loc[c]
        print(
            f"   {c:14s} precision {r['precision']:.3f}  recall {r['recall']:.3f}  "
            f"F1 {r['f1']:.3f} [{ev.ci[f'f1_{c}'].low:.3f}, {ev.ci[f'f1_{c}'].high:.3f}]  "
            f"support {int(r['support'])}  predicted {int(r['n_predicted'])}"
        )

d = paired_difference(
    kw.y_true, kw.y_pred, mj.y_pred, classes, groups=kw.groups, n_boot=1000, seed=cfg.seed
)
print(
    f"\nkeywords - majority: macro-F1 {d.macro_f1:+.3f} [{d.macro_f1_ci.low:+.3f}, {d.macro_f1_ci.high:+.3f}]"
    f"  accuracy {d.accuracy:+.3f} [{d.accuracy_ci.low:+.3f}, {d.accuracy_ci.high:+.3f}]  keywords beat majority on macro-F1: {d.a_beats_b}"
)

# rule firing statistics on the same pooled validation rows
w = cfg.window
rows = []
for fold in w.folds:
    split = make_time_split(
        df,
        train_start=w.train_starts[1],
        val_start=fold.val_start,
        val_end=fold.val_end,
        test_start=w.test_start,
        test_end=w.test_end,
    )
    rows.append(split.val)
v = pd.concat(rows)
labels, fired = KeywordRules().predict_with_rule(v)
truth = v["type"].to_numpy()
print("\nkeyword rule firing on the pooled validation rows:")
for i, (label, where, cues) in enumerate(RULES):
    m = fired == i
    n = int(m.sum())
    prec = float((truth[m] == label).mean()) if n else float("nan")
    print(
        f"   rule {i} -> {label:13s} ({where:5s}, {len(cues)} cues): fires on {n:5d} issues "
        f"({n / len(v):.1%}), right {prec:.1%}"
    )
m = fired == -1
print(
    f"   default -> {KeywordRules().default}: {int(m.sum())} issues ({m.mean():.1%}), "
    f"right {(truth[m] == KeywordRules().default).mean():.1%}"
)
