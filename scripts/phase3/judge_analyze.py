"""Phase 3.11: numbers from the stored judge runs (and, if present, the owner's ratings).

Usage: python scripts/phase3/judge_analyze.py [--human data/interim/ratings/ratings.csv]

Pass rules N1 and J1 are in docs/decisions.md ("Summary judge: design and pass rules"). Scores per
item are the mean of the (up to) 3 judge runs; failed requests are ignored. 95% intervals are
percentile bootstrap over items, 1,000 resamples, seed 42.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from triage.threads import judge as jd

J = Path("data/interim/judge")
CRIT = list(jd.CRITERIA)
RNG = np.random.default_rng(42)


def ci(x: np.ndarray, fn=np.mean, b: int = 1000) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    idx = RNG.integers(0, len(x), size=(b, len(x)))
    v = [fn(x[i]) for i in idx]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def rubric_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for line in (J / "rubric.jsonl").read_text("utf-8").splitlines():
        r = json.loads(line)
        s = jd.parse_rubric((r["reply"] or {}).get("content"))
        if s:
            rows.append({"target": r["target"], "issue": r["issue"], "run": r["run"], **s})
    runs = pd.DataFrame(rows).drop_duplicates(["target", "issue", "run"])
    mean = runs.groupby(["target", "issue"])[CRIT].mean().reset_index()
    return runs, mean


def main() -> None:
    runs, mean = rubric_table()
    print("runs per target:", runs.groupby("target").size().to_dict())
    for t, g in mean.groupby("target"):
        parts = []
        for c in CRIT:
            lo, hi = ci(g[c].to_numpy())
            parts.append(f"{c} {g[c].mean():.2f} [{lo:.2f},{hi:.2f}]")
        print(f"{t:6s} n={len(g)}  " + "  ".join(parts))
    sd = runs.groupby(["target", "issue"])[CRIT].std(ddof=0).mean()
    print("judge run-to-run SD (mean over items, per criterion):", sd.round(2).to_dict())
    agree = runs.groupby(["target", "issue"])[CRIT].agg(lambda s: s.nunique() == 1).mean()
    print("share of items where all runs gave the same score:", agree.round(2).to_dict())

    neg = mean[mean.target == "neg"]
    model = mean[mean.target == "model"]
    share = float((neg.faithfulness <= 2.5).mean())
    print(
        f"N1: {share:.0%} of negative controls have mean faithfulness <= 2.5 "
        f"(mean {neg.faithfulness.mean():.2f} vs model {model.faithfulness.mean():.2f}) -> "
        f"{'MET' if share >= 0.9 and neg.faithfulness.mean() < model.faithfulness.mean() else 'NOT MET'}"
    )
    m, lead = model.set_index("issue"), mean[mean.target == "lead"].set_index("issue")
    both = m.index.intersection(lead.index)
    for c in CRIT:
        d = (m.loc[both, c] - lead.loc[both, c]).to_numpy()
        lo, hi = ci(d)
        print(f"model minus lead, {c}: {d.mean():+.2f} [{lo:+.2f},{hi:+.2f}] (n={len(d)})")

    cl = []
    for line in (J / "claims.jsonl").read_text("utf-8").splitlines():
        r = json.loads(line)
        v = jd.parse_claim((r["reply"] or {}).get("content"))
        cl.append({"issue": r["issue"], "k": r["k"], "verdict": v or "none"})
    c = pd.DataFrame(cl).drop_duplicates(["issue", "k"], keep="last")
    cnt = Counter(c.verdict)
    n = len(c)
    print(
        f"claims: {n} checked; " + ", ".join(f"{k} {v} ({v / n:.1%})" for k, v in cnt.most_common())
    )
    per = c.groupby("issue").verdict.apply(lambda s: (s == "unsupported").any())
    print(f"summaries with at least one unsupported claim: {per.sum()} of {len(per)}")

    if "--human" in sys.argv:
        h = pd.read_csv(sys.argv[sys.argv.index("--human") + 1])
        key = pd.DataFrame(json.loads(Path("data/interim/ratings/key.json").read_text("utf-8")))
        h = h.merge(key, on="item")
        # the judge's scores for the exact (summary, thread) pair shown to the owner
        jm = mean.set_index(["target", "issue"])
        out = []
        for _, r in h.iterrows():
            tgt = r["kind"]
            idx = ("neg_sheet", r["summary_of"]) if tgt == "neg" else (tgt, r["issue"])
            if idx in jm.index:
                out.append(
                    {
                        "item": r["item"],
                        "kind": tgt,
                        **{f"h_{c}": r[c] for c in CRIT},
                        **{f"j_{c}": jm.loc[idx, c] for c in CRIT},
                    }
                )
        d = pd.DataFrame(out)
        d["h_mean"] = d[[f"h_{c}" for c in CRIT]].mean(axis=1)
        d["j_mean"] = d[[f"j_{c}" for c in CRIT]].mean(axis=1)
        print(
            f"\njudge vs owner on {len(d)} items (its 10 negative controls were judged on the same pairs)"
        )
        for name in [*CRIT, "mean"]:
            a, b = d[f"h_{name}"].to_numpy(), d[f"j_{name}"].to_numpy()
            ra, rb = np.floor(a + 0.5).astype(int), np.floor(b + 0.5).astype(int)
            k = cohen_kappa_score(ra, rb, weights="quadratic", labels=[1, 2, 3, 4, 5])
            rho = spearmanr(a, b).statistic
            pair = np.arange(len(a))
            lo, hi = ci(
                pair,
                lambda i, a=a, b=b: spearmanr(a[i], b[i]).statistic,  # type: ignore[misc]
            )
            print(f"  {name:12s} QWK {k:.2f}  Spearman {rho:.2f} [{lo:.2f},{hi:.2f}]")
        print("  mean owner / judge by kind:")
        print(d.groupby("kind")[["h_mean", "j_mean"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
