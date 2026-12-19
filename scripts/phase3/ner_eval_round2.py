"""NER round 2, rule R2: the model trained on widened silver labels vs the widened rules, on the TEST set.

Usage: python scripts/phase3/ner_eval_round2.py [--no-mlflow]

Pass rule R2 (decisions.md, 2026-12-19): paired difference in exact micro F1, model (widened silver)
minus widened rules, on the 150 fresh test issues, 95% issue-bootstrap interval above 0. Also
reported (not decision rules): per label, no template / template, relaxed match, the model against
the round-1 model, and the development set (round-1 gold; the widened rules were tuned on it).
Reads kaggle38/pred_gold_wide.json (round-2 model), kaggle37/pred_test_round1.json (round-1 model
on the test texts, from `ner_predict_local.py`) and kaggle37/pred_gold.json (round-1 model on dev).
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


def spans(d: dict[str, list]) -> dict[str, list[ev.Span]]:
    return {str(k): [(s[0], int(s[1]), int(s[2])) for s in v] for k, v in d.items()}


def rules(ids: list[str], wide: bool) -> dict[str, list[ev.Span]]:
    cols = ["issue_number", "title", "body"]
    iss = pd.read_parquet("data/processed/issues.parquet", columns=cols).set_index("issue_number")
    ex = Extractor(load_classes(), wide=wide)
    out = {}
    for n in ids:
        r = iss.loc[int(n)]
        t, b = (normalize_text("" if pd.isna(x) else str(x)) for x in (r.title, r.body))
        out[n] = [(s.label, s.start, s.end) for s in ex.extract(t, b)]
    return out


def table(title: str, gold: dict, strat: dict, systems: dict[str, dict], key: str) -> None:
    ids = sorted(gold)
    print(f"\n=== {title} ({len(ids)} issues, {sum(map(len, gold.values()))} gold spans) ===")
    arrs = {k: ev.counts_table(gold, v, "exact")[1] for k, v in systems.items()}
    rel = {k: ev.counts_table(gold, v, "relaxed")[1] for k, v in systems.items()}
    subsets = {
        "all": np.ones(len(ids), bool),
        "notemplate": np.array([strat[i] in "AB" for i in ids]),
        "template": np.array([strat[i] == "C" for i in ids]),
    }
    for sname, m in subsets.items():
        print(f" [{sname}: {int(m.sum())}]")
        for k, a in arrs.items():
            p, r, f = ev.prf(*a[m].sum(axis=(0, 1)))
            lo, hi = ev.bootstrap(lambda i, a=a, m=m: ev.micro_f1(a[m][i]), int(m.sum()), N_BOOT)
            print(f"  {k:22s} P {p:.3f} R {r:.3f} F1 {f:.3f} [{lo:.3f}, {hi:.3f}]")
            METRICS.update(
                {f"{key}_{sname}_{k}_f1": f, f"{key}_{sname}_{k}_p": p, f"{key}_{sname}_{k}_r": r}
            )
        for a_name, b_name in (("model_wide", "rules_wide"), ("model_wide", "model_round1")):
            if a_name in arrs and b_name in arrs:
                d = ev.micro_f1(arrs[a_name][m]) - ev.micro_f1(arrs[b_name][m])
                lo, hi = ev.bootstrap(
                    lambda i, m=m, a=a_name, b=b_name: (
                        ev.micro_f1(arrs[a][m][i]) - ev.micro_f1(arrs[b][m][i])
                    ),
                    int(m.sum()),
                    N_BOOT,
                )
                print(f"  {a_name} - {b_name}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                METRICS.update(
                    {
                        f"{key}_{sname}_{a_name}_minus_{b_name}": d,
                        f"{key}_{sname}_{a_name}_minus_{b_name}_lo": lo,
                        f"{key}_{sname}_{a_name}_minus_{b_name}_hi": hi,
                    }
                )
    print(" relaxed micro F1 (all):", {k: round(ev.micro_f1(a), 3) for k, a in rel.items()})
    print(" per label, all (P / R / F1; n = gold spans):")
    for label in ev.LABELS:
        j = ev.LABELS.index(label)
        n = int(next(iter(arrs.values()))[:, j, 0].sum() + next(iter(arrs.values()))[:, j, 2].sum())
        cells = []
        for k, a in arrs.items():
            p, r, f = ev.prf(*a[:, j].sum(axis=0))
            cells.append(f"{k} {p:.2f}/{r:.2f}/{f:.2f}")
            METRICS[f"{key}_{label}_{k}_f1"] = f
        print(f"  {label:14s} n={n:3d}  " + " | ".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    s2 = pd.read_parquet(ROOT / "gold2_sample.parquet")
    s1 = pd.read_parquet(ROOT / "gold_sample.parquet")
    text2 = dict(zip(s2.issue_number.astype(str), s2.text, strict=True))
    g2 = {}
    for i in range(1, 5):
        for n, sp in json.load(
            open(ROOT / "gold_spans" / f"gold2_{i}.json", encoding="utf-8")
        ).items():
            g2[n] = [(x[0], int(x[1]), int(x[2])) for x in drop_value_types(text2[n], sp)]
    g1 = spans(json.load(open(ROOT / "gold_spans_all.json", encoding="utf-8")))
    new = spans(json.load(open(ROOT / "kaggle38" / "pred_gold_wide.json", encoding="utf-8")))
    old_test = spans(json.load(open(ROOT / "kaggle37" / "pred_test_round1.json", encoding="utf-8")))
    old_dev = spans(json.load(open(ROOT / "kaggle37" / "pred_gold.json", encoding="utf-8")))
    st2 = dict(zip(s2.issue_number.astype(str), s2.stratum, strict=True))
    st1 = dict(zip(s1.issue_number.astype(str), s1.stratum, strict=True))
    ids2, ids1 = sorted(g2), sorted(g1)
    table(
        "TEST set (fresh, 150)",
        g2,
        st2,
        {
            "rules_narrow": rules(ids2, False),
            "rules_wide": rules(ids2, True),
            "model_round1": {n: old_test[n] for n in ids2},
            "model_wide": {n: new[n] for n in ids2},
        },
        "test",
    )
    table(
        "DEVELOPMENT set (round-1 gold, 200; rules were tuned on it: not evidence)",
        g1,
        st1,
        {
            "rules_narrow": rules(ids1, False),
            "rules_wide": rules(ids1, True),
            "model_round1": {n: old_dev[n] for n in ids1},
            "model_wide": {n: new[n] for n in ids1},
        },
        "dev",
    )
    val = pd.read_parquet(ROOT / "kaggle38" / "ner_val.parquet")
    ref = {
        str(n): [tuple(s) for s in json.loads(x)]
        for n, x in zip(val.issue_number, val.spans, strict=True)
    }
    pv = spans(json.load(open(ROOT / "kaggle38" / "pred_val_wide.json", encoding="utf-8")))
    p, r, f = ev.prf(*ev.counts_table(ref, pv, "exact")[1].sum(axis=(0, 1)))
    METRICS["silver_val_f1"] = f
    print(f"\nsilver validation (widened silver, 1,500 issues): P {p:.3f} R {r:.3f} F1 {f:.3f}")
    if args.no_mlflow:
        return
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment("issue-triage/phase3-ner")
    with mlflow.start_run(run_name="ner-tokcls-wide-silver-vs-wide-rules"):
        mlflow.set_tags(
            {**git_info(), **dvc_hashes(Path("dvc.lock")), "task": "ner", "split": "test-150"}
        )
        mlflow.log_params(
            {
                "model": "answerdotai/ModernBERT-base",
                "labels": "silver (widened rules, tag ner-rules-wide-frozen)",
                "train_issues": 15000,
                "val_issues": 1500,
                "epochs": 2,
                "lr": 3e-5,
                "batch": 16,
                "window": "512/128",
                "seed": 42,
                "headings_dropped": "half of train",
                "train_seconds": 1675,
            }
        )
        mlflow.log_metrics({k: float(v) for k, v in METRICS.items()})
        mlflow.log_artifact(str(ROOT / "kaggle38" / "ner-modernbert-wide-fp16.pt"))
        print("logged run", mlflow.active_run().info.run_id)


if __name__ == "__main__":
    main()
