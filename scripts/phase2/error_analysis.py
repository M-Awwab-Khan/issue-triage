"""Phase 2 error analysis of the final ModernBERT runs on the test period (aggregates only).

Usage: python scripts/phase2/error_analysis.py <seed 42 folder> <seed 43 folder> <seed 44 folder>

The first folder is the model analysed; the other two only show which errors are stable across seeds.
The test period is already spent (decisions.md), so this is diagnostic: nothing here selects or tunes
a model, and any fix would have to be judged on data this analysis has not seen. Only counts and rates
are printed or written (data/interim/error_analysis/report.json and sample.csv with issue numbers);
no issue text is read by this script.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.calibration import sigmoid_probs, softmax_probs
from triage.nn.decode import area_prediction, flag_prediction

OUT = Path("data/interim/error_analysis")
TYPES = ["bug", "discussion", "documentation", "enhancement"]
FLAGS = ["flag_regression", "flag_crash", "flag_usability", "flag_performance"]


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def load(folder: Path) -> pd.DataFrame:
    return (
        pd.read_parquet(folder / "predictions.parquet")
        .sort_values("issue_number")
        .reset_index(drop=True)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", nargs=3, type=Path)
    a = ap.parse_args()
    runs = [load(f) for f in a.seeds]
    base = runs[0]
    for r in runs[1:]:
        if not (r["issue_number"].to_numpy() == base["issue_number"].to_numpy()).all():
            raise SystemExit("the runs do not cover the same issues")
    meta = pd.read_parquet(
        "data/processed/issues.parquet",
        columns=[
            "issue_number",
            "created_at",
            "body",
            "author_association",
            "areas",
            "labels_settled",
        ],
    )
    base = base.merge(meta, on="issue_number", how="left", validate="one_to_one")
    base["body_len"] = base["body"].fillna("").str.len()
    base["month"] = pd.to_datetime(base["created_at"]).dt.strftime("%Y-%m")
    report: dict = {}

    # ---------------- type ----------------
    tcols = [f"logit_type::{t}" for t in TYPES]
    has_t = base["type_true"].isin(TYPES).to_numpy()
    tl = [r[tcols].to_numpy(np.float64) for r in runs]
    true_t = base["type_true"].map({t: i for i, t in enumerate(TYPES)}).to_numpy()
    pred_t = [x.argmax(1) for x in tl]
    cm = np.zeros((4, 4), int)
    for yt, yp in zip(true_t[has_t].astype(int), pred_t[0][has_t], strict=True):
        cm[yt, yp] += 1
    err = has_t & (pred_t[0] != true_t)
    n_t, n_err = int(has_t.sum()), int(err.sum())
    print(f"TYPE (seed 42): n = {n_t}, errors = {n_err} ({n_err / n_t:.1%})")
    print("confusion (rows true, cols predicted):", TYPES)
    for i, t in enumerate(TYPES):
        p, r, f = prf(cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum() - cm[i, i])
        print(f"  {t:14s} {cm[i].tolist()}  recall {r:.3f} precision {p:.3f} f1 {f:.3f}")
    pairs = sorted(
        ((cm[i, j], TYPES[i], TYPES[j]) for i in range(4) for j in range(4) if i != j), reverse=True
    )
    print(
        "  biggest confusions:",
        [(f"{a_}>{b_}", int(c), f"{c / n_err:.0%}") for c, a_, b_ in pairs[:4]],
    )
    all_wrong = has_t & np.all([p_ != true_t for p_ in pred_t], axis=0)
    same_wrong = all_wrong & (pred_t[0] == pred_t[1]) & (pred_t[1] == pred_t[2])
    print(
        f"  errors made by all 3 seeds: {int(all_wrong.sum())} of seed 42's {n_err} "
        f"({all_wrong.sum() / n_err:.0%}); same wrong label in all 3: {int(same_wrong.sum())}"
    )
    conf = softmax_probs(tl[0], 1.0).max(1)
    for c in (0.9, 0.99):
        m = has_t & (conf >= c)
        print(
            f"  raw confidence >= {c}: {int(m.sum())} issues, error rate {(err & m).sum() / m.sum():.1%}"
        )
    print(
        "  seed 42 errors of bug-true issues are",
        int((err & (true_t == 0)).sum()),
        "; of non-bug-true issues",
        int((err & (true_t != 0)).sum()),
    )
    report["type"] = {
        "n": n_t,
        "errors": n_err,
        "confusion": cm.tolist(),
        "all_three_wrong": int(all_wrong.sum()),
    }

    slices = {}
    for name, col in (
        ("author_association", base["author_association"].fillna("NONE")),
        (
            "body_length",
            pd.cut(
                base["body_len"],
                [-1, 200, 1000, 3000, 10**9],
                labels=["<=200", "201-1000", "1001-3000", ">3000"],
            ),
        ),
        ("month", base["month"]),
    ):
        g = pd.DataFrame({"s": col[has_t].to_numpy(), "e": err[has_t]}).groupby("s", observed=True)[
            "e"
        ]
        slices[name] = {str(k): [int(len(v)), round(float(v.mean()), 3)] for k, v in g}
    print("  type error rate by slice [n, rate]:")
    for k, v in slices.items():
        print(f"    {k}: {v}")
    report["type"]["slices"] = slices

    # ---------------- area ----------------
    ar = base[base["area_labeled"]].reset_index(drop=True)
    areas = [c.split("::", 1)[1] for c in ar.columns if c.startswith("area_true::")]
    y = ar[[f"area_true::{x}" for x in areas]].to_numpy(bool)
    al = [
        r[r["area_labeled"]][[f"logit_area::{x}" for x in areas]].to_numpy(np.float64) for r in runs
    ]
    # train support per area (pre-2025 issues with settled labels)
    train = meta[
        (pd.to_datetime(meta["created_at"]) < pd.Timestamp("2025-01-01", tz="UTC"))
        & meta["labels_settled"].fillna(False)
    ]
    tr = Counter(x for lst in train["areas"].dropna() for x in lst)
    pred, top = area_prediction(al[0].astype(np.float32))
    pred = np.asarray(pred, bool)
    top = np.asarray(top)
    n = len(y)
    top_hit = y[np.arange(n), top]
    print(
        f"\nAREA (seed 42): n = {n}, top-1 misses {int((~top_hit).sum())} ({(~top_hit).mean():.1%}); "
        f"mean true areas {y.sum(1).mean():.2f}, mean predicted {pred.sum(1).mean():.2f}"
    )
    rows = []
    for j, x in enumerate(areas):
        tp = int((pred[:, j] & y[:, j]).sum())
        fp = int((pred[:, j] & ~y[:, j]).sum())
        fn = int((~pred[:, j] & y[:, j]).sum())
        p, r, f = prf(tp, fp, fn)
        rows.append(
            {
                "area": x,
                "support": int(y[:, j].sum()),
                "train": tr.get(x, 0),
                "precision": round(p, 3),
                "recall": round(r, 3),
                "f1": round(f, 3),
            }
        )
    tab = pd.DataFrame(rows).sort_values("f1")
    print(tab.to_string(index=False))
    print(
        "  correlation of per-area F1 with log training support:",
        round(float(np.corrcoef(np.log1p(tab["train"]), tab["f1"])[0, 1]), 2),
    )
    report["area_table"] = rows

    # top-1 confusions: for each miss, (true area, predicted area) pairs
    cnt: Counter = Counter()
    for i in np.where(~top_hit)[0]:
        for t in np.where(y[i])[0]:
            cnt[(areas[t], areas[top[i]])] += 1
    print("  top-1 misses, most common (true area > predicted area):")
    co = y.T.astype(int) @ y.astype(int)
    idx = {x: i for i, x in enumerate(areas)}
    pair_rows = []
    for (t, p_), c in cnt.most_common(12):
        both = co[idx[t], idx[p_]] / max(1, y[:, idx[t]].sum())
        pair_rows.append(
            {"true": t, "predicted": p_, "n": c, "true_with_both": round(float(both), 3)}
        )
        print(
            f"    {t:12s} > {p_:12s} {c:4d}   (share of {t} issues that also carry {p_}: {both:.0%})"
        )
    report["area_pairs"] = pair_rows
    print(
        f"  extra predicted areas beyond the top-1: {int((pred.sum(1) - 1).clip(0).sum())} "
        f"(precision of those extras: "
        f"{(pred & y).sum() - top_hit.sum()} right of {int(pred.sum() - n)})"
    )
    top3 = [np.argsort(-lg, 1)[:, :3] for lg in al[:1]][0]
    hit3 = np.take_along_axis(y, top3, 1).any(1)
    print(f"  top-3 contains a true area: {hit3.mean():.3f}  (top-1 {top_hit.mean():.3f})")
    all_top_wrong = ~top_hit.copy()
    for lg in al[1:]:
        all_top_wrong &= ~y[np.arange(n), lg.argmax(1)]
    print(
        f"  top-1 misses that all three seeds make: {int(all_top_wrong.sum())} of {int((~top_hit).sum())}"
    )
    pa = sigmoid_probs(al[0].max(1))
    for c in (0.9, 0.99):
        m = pa >= c
        print(
            f"  raw top-area confidence >= {c}: {int(m.sum())} issues, top-1 miss rate {(~top_hit[m]).mean():.1%}"
        )
    am = ar["month"].to_numpy()
    mo = pd.DataFrame({"m": am, "hit": top_hit}).groupby("m")["hit"].agg(["size", "mean"]).round(3)
    print(
        "  top-1 hit rate by month:",
        {k: [int(v["size"]), float(v["mean"])] for k, v in mo.iterrows()},
    )
    report["area"] = {
        "n": n,
        "top1_miss": int((~top_hit).sum()),
        "all_three_top1_miss": int(all_top_wrong.sum()),
    }

    # ---------------- flags ----------------
    fcols = [f"logit_flag::{f}" for f in FLAGS]
    fy = base[[f"flag_true::{f}" for f in FLAGS]].to_numpy(bool)
    fp_, _ = flag_prediction(base[fcols].to_numpy(np.float32))
    fp_ = np.asarray(fp_, bool)
    print("\nFLAGS (seed 42): n =", len(fy))
    for j, f in enumerate(FLAGS):
        tp = int((fp_[:, j] & fy[:, j]).sum())
        fpn = int((fp_[:, j] & ~fy[:, j]).sum())
        fn = int((~fp_[:, j] & fy[:, j]).sum())
        p, r, f1 = prf(tp, fpn, fn)
        print(
            f"  {f:18s} positives {int(fy[:, j].sum()):5d} ({fy[:, j].mean():.1%}), predicted {int(fp_[:, j].sum()):5d} "
            f"precision {p:.3f} recall {r:.3f} f1 {f1:.3f}"
        )

    # ---------------- samples for hand reading (issue numbers only) ----------------
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    cand = np.where(same_wrong & (conf >= 0.9))[0]
    n_type_pop = len(cand)
    for i in rng.choice(cand, size=min(40, len(cand)), replace=False):
        rows.append(
            {
                "group": "type_confident_all_seeds",
                "issue_number": int(base.loc[i, "issue_number"]),
                "true": base.loc[i, "type_true"],
                "pred": TYPES[pred_t[0][i]],
            }
        )
    cand = np.where(all_top_wrong & (pa >= 0.9))[0]
    n_area_pop = len(cand)
    print(
        f"\nsample populations: type errors with the same wrong label in all 3 seeds and raw "
        f"confidence >= 0.9: {n_type_pop} of {n_err}; area top-1 misses in all 3 seeds with raw "
        f"top-area confidence >= 0.9: {n_area_pop} of {int((~top_hit).sum())}"
    )
    for i in rng.choice(cand, size=min(30, len(cand)), replace=False):
        rows.append(
            {
                "group": "area_confident_all_seeds",
                "issue_number": int(ar.loc[i, "issue_number"]),
                "true": "|".join(a_ for a_, v in zip(areas, y[i], strict=True) if v),
                "pred": areas[top[i]],
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "sample.csv", index=False)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(
        f"\nsample: {len(rows)} issue numbers -> {OUT / 'sample.csv'} ; report -> {OUT / 'report.json'}"
    )


if __name__ == "__main__":
    main()
