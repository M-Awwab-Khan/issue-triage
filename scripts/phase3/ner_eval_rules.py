"""NER round 2, rule R1: widened rules vs narrow rules on the fresh TEST set (150 issues).

Usage: python scripts/phase3/ner_eval_rules.py [--no-mlflow]

Reads (private): gold_spans/gold2_{1..4}.json (labels by model annotators), gold2_sample.parquet.
Pass rule R1 (decisions.md, 2026-12-19): paired difference in exact micro F1, widened minus narrow,
on the 150 test issues, 95% issue-bootstrap interval above 0. The rules were frozen at git tag
`ner-rules-wide-frozen` before this script was first run. Also prints the development-set scores
(round-1 gold; the rules were tuned on it, so they are not evidence) for reference.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from triage.ner import evaluate as ev
from triage.ner.gold import drop_value_types, normalize_text
from triage.ner.silver import Extractor, load_classes
from triage.train.tracking import DEFAULT_URI, dvc_hashes, git_info

ROOT = Path("data/interim/ner")
N_BOOT = 1000
METRICS: dict[str, float] = {}


def load_gold(files: list[str], sample: pd.DataFrame) -> dict[str, list[ev.Span]]:
    text = dict(zip(sample.issue_number.astype(str), sample.text, strict=True))
    out: dict[str, list[ev.Span]] = {}
    for f in files:
        for n, sp in json.load(open(ROOT / "gold_spans" / f"{f}.json", encoding="utf-8")).items():
            out[n] = [(s[0], int(s[1]), int(s[2])) for s in drop_value_types(text[n], sp)]
    return out


def run_rules(ids: list[str]) -> dict[str, dict[str, list[ev.Span]]]:
    cols = ["issue_number", "title", "body"]
    iss = pd.read_parquet("data/processed/issues.parquet", columns=cols).set_index("issue_number")
    classes = load_classes()
    exs = {"narrow": Extractor(classes), "wide": Extractor(classes, wide=True)}
    out: dict[str, dict[str, list[ev.Span]]] = {k: {} for k in exs}
    for n in ids:
        r = iss.loc[int(n)]
        t, b = (normalize_text("" if pd.isna(x) else str(x)) for x in (r.title, r.body))
        for k, ex in exs.items():
            out[k][n] = [(s.label, s.start, s.end) for s in ex.extract(t, b)]
    return out


def report(title: str, gold: dict[str, list[ev.Span]], strat: dict[str, str], key: str) -> None:
    pred = run_rules(sorted(gold))
    ids = sorted(gold)
    subsets = {
        "all": np.ones(len(ids), bool),
        "notemplate": np.array([strat[i] in "AB" for i in ids]),
        "template": np.array([strat[i] == "C" for i in ids]),
    }
    print(f"\n=== {title} ({len(ids)} issues, {sum(map(len, gold.values()))} gold spans) ===")
    _, an = ev.counts_table(gold, pred["narrow"], "exact")
    _, aw = ev.counts_table(gold, pred["wide"], "exact")
    for name, m in subsets.items():
        print(f" [{name}: {int(m.sum())}]")
        for lab, arr in (("narrow rules", an[m]), ("widened rules", aw[m])):
            p, r, f = ev.prf(*arr.sum(axis=(0, 1)))
            lo, hi = ev.bootstrap(lambda i, a=arr: ev.micro_f1(a[i]), len(arr), N_BOOT)
            print(f"  {lab:14s} P {p:.3f} R {r:.3f} F1 {f:.3f} [{lo:.3f}, {hi:.3f}]")
            tag = "narrow" if lab.startswith("narrow") else "wide"
            METRICS.update(
                {f"{key}_{name}_{tag}_{s}": v for s, v in zip("prf", (p, r, f), strict=True)}
            )
        d = ev.micro_f1(aw[m]) - ev.micro_f1(an[m])
        lo, hi = ev.bootstrap(
            lambda i, m=m: ev.micro_f1(aw[m][i]) - ev.micro_f1(an[m][i]), int(m.sum()), N_BOOT
        )
        print(f"  difference widened - narrow: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        METRICS.update(
            {f"{key}_{name}_diff": d, f"{key}_{name}_diff_lo": lo, f"{key}_{name}_diff_hi": hi}
        )
    print(" per label, all (P / R / F1, narrow | widened; n = gold spans):")
    for label in ev.LABELS:
        k = ev.LABELS.index(label)
        a, b = ev.prf(*an[:, k].sum(axis=0)), ev.prf(*aw[:, k].sum(axis=0))
        n = int(an[:, k, 0].sum() + an[:, k, 2].sum())
        print(
            f"  {label:14s} n={n:3d}  {a[0]:.2f}/{a[1]:.2f}/{a[2]:.2f} | {b[0]:.2f}/{b[1]:.2f}/{b[2]:.2f}"
        )
        METRICS.update({f"{key}_{label}_narrow_f1": a[2], f"{key}_{label}_wide_f1": b[2]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    s2 = pd.read_parquet(ROOT / "gold2_sample.parquet")
    s1 = pd.read_parquet(ROOT / "gold_sample.parquet")
    g2 = load_gold([f"gold2_{i}" for i in range(1, 5)], s2)
    st2 = dict(zip(s2.issue_number.astype(str), s2.stratum, strict=True))
    report("TEST set (fresh, round 2)", g2, st2, "test")
    g1 = {
        k: [(s[0], int(s[1]), int(s[2])) for s in v]
        for k, v in json.load(open(ROOT / "gold_spans_all.json", encoding="utf-8")).items()
    }
    st1 = dict(zip(s1.issue_number.astype(str), s1.stratum, strict=True))
    report("DEVELOPMENT set (round-1 gold; rules were tuned on it: not evidence)", g1, st1, "dev")
    if args.no_mlflow:
        return
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment("issue-triage/phase3-ner")
    with mlflow.start_run(run_name="ner-rules-wide-vs-narrow"):
        mlflow.set_tags(
            {**git_info(), **dvc_hashes(Path("dvc.lock")), "task": "ner", "split": "test-150"}
        )
        mlflow.log_params({"rules_frozen_tag": "ner-rules-wide-frozen", "test_issues": len(g2)})
        mlflow.log_metrics({k: float(v) for k, v in METRICS.items()})
        print("logged run", mlflow.active_run().info.run_id)


if __name__ == "__main__":
    main()
