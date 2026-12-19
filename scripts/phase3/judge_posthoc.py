"""Phase 3.11, post-hoc (run AFTER the J1 numbers were seen; not part of the pass rules).

Usage: python scripts/phase3/judge_posthoc.py

(1) Judge-owner agreement among the 40 items that are not negative controls (negative controls are
easy and may carry the correlation). (2) The owner's own mean ratings by kind and criterion, which
do not depend on the judge. 95% intervals: percentile bootstrap over items, 1,000, seed 42.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from triage.threads import judge as jd

CRIT = list(jd.CRITERIA)
rng = np.random.default_rng(42)


def main() -> None:
    runs = []
    for line in Path("data/interim/judge/rubric.jsonl").read_text("utf-8").splitlines():
        r = json.loads(line)
        s = jd.parse_rubric((r["reply"] or {}).get("content"))
        if s:
            runs.append({"target": r["target"], "issue": r["issue"], "run": r["run"], **s})
    jm = (
        pd.DataFrame(runs)
        .drop_duplicates(["target", "issue", "run"])
        .groupby(["target", "issue"])[CRIT]
        .mean()
    )
    h = pd.read_csv("data/interim/ratings/ratings.csv")
    key = pd.DataFrame(json.loads(Path("data/interim/ratings/key.json").read_text("utf-8")))
    h = h.merge(key, on="item")
    rows = []
    for _, r in h.iterrows():
        idx = ("neg_sheet", r.summary_of) if r.kind == "neg" else (r.kind, r.issue)
        rows.append(
            {
                "kind": r.kind,
                **{f"h_{c}": r[c] for c in CRIT},
                **{f"j_{c}": jm.loc[idx, c] for c in CRIT},
            }
        )
    d = pd.DataFrame(rows)
    print("owner mean rating by kind (n):", d.kind.value_counts().to_dict())
    print(d.groupby("kind")[[f"h_{c}" for c in CRIT]].mean().round(2).to_string())
    print("judge mean on the same items:")
    print(d.groupby("kind")[[f"j_{c}" for c in CRIT]].mean().round(2).to_string())
    x = d[d.kind != "neg"].reset_index(drop=True)
    print(f"\nSpearman judge vs owner, the {len(x)} non-negative items:")
    for c in CRIT:
        a, b = x[f"h_{c}"].to_numpy(), x[f"j_{c}"].to_numpy()
        idx = rng.integers(0, len(a), size=(1000, len(a)))
        v = [spearmanr(a[i], b[i]).statistic for i in idx]
        v = [t for t in v if t == t]
        print(
            f"  {c:12s} {spearmanr(a, b).statistic:.2f} [{np.percentile(v, 2.5):.2f}, {np.percentile(v, 97.5):.2f}]"
        )
    m = x[x.kind == "model"]
    print(
        "model summaries only (n=%d), faithfulness owner/judge means: %.2f / %.2f"
        % (len(m), m.h_faithfulness.mean(), m.j_faithfulness.mean())
    )


if __name__ == "__main__":
    main()
