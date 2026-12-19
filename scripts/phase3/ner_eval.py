"""Phase 3.8: entity-level scores on the gold set, for the rule extractor and the token classifier.

Usage: python scripts/phase3/ner_eval.py [--no-mlflow]

Reads (private): data/interim/ner/gold_spans_all.json (gold), gold_sample.parquet (texts, strata),
kaggle37/pred_gold.json (model), kaggle37/pred_val.json and ner_val.parquet (silver validation).
The rule extractor is run on the gold texts here. Prints exact and relaxed micro F1 with 95% issue
bootstrap intervals overall, on the issues without a template (strata A and B) and with one (C),
per-label scores, and the paired model-minus-rules difference (the 3.7 pass rule is on exact micro
F1, all 200 issues). Logs the run in MLflow (experiment issue-triage/phase3-ner).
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
from triage.ner.gold import normalize_text
from triage.ner.silver import Extractor, load_classes
from triage.train.tracking import DEFAULT_URI, dvc_hashes, git_info

ROOT = Path("data/interim/ner")
N_BOOT = 1000
EXPERIMENT = "issue-triage/phase3-ner"
METRICS: dict[str, float] = {}


def spans(d: dict[str, list]) -> dict[str, list[ev.Span]]:
    return {str(k): [(s[0], int(s[1]), int(s[2])) for s in v] for k, v in d.items()}


def line(name: str, arr: np.ndarray, key: str) -> None:
    lo, hi = ev.bootstrap(lambda i: ev.micro_f1(arr[i]), len(arr), N_BOOT)
    p, r, f = ev.prf(*arr.sum(axis=(0, 1)))
    print(f"  {name:22s} P {p:.3f} R {r:.3f} F1 {f:.3f} [{lo:.3f}, {hi:.3f}]")
    METRICS.update(
        {f"{key}_p": p, f"{key}_r": r, f"{key}_f1": f, f"{key}_f1_lo": lo, f"{key}_f1_hi": hi}
    )


def paired(a_model: np.ndarray, a_rules: np.ndarray, key: str) -> None:
    pt = ev.micro_f1(a_model) - ev.micro_f1(a_rules)
    lo, hi = ev.bootstrap(
        lambda i: ev.micro_f1(a_model[i]) - ev.micro_f1(a_rules[i]), len(a_model), N_BOOT
    )
    print(f"  difference model - rules: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    METRICS.update({f"diff_{key}": pt, f"diff_{key}_lo": lo, f"diff_{key}_hi": hi})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    gold = spans(json.load(open(ROOT / "gold_spans_all.json", encoding="utf-8")))
    sample = pd.read_parquet(ROOT / "gold_sample.parquet")
    stratum = dict(zip(sample.issue_number.astype(str), sample.stratum, strict=True))
    model = spans(json.load(open(ROOT / "kaggle37" / "pred_gold.json", encoding="utf-8")))
    cols = ["issue_number", "title", "body"]
    iss = pd.read_parquet("data/processed/issues.parquet", columns=cols)
    iss = iss[iss.issue_number.isin(sample.issue_number)].set_index("issue_number")
    ex = Extractor(load_classes())
    rules: dict[str, list[ev.Span]] = {}
    for n in gold:
        r = iss.loc[int(n)]
        t, b = (normalize_text("" if pd.isna(x) else str(x)) for x in (r.title, r.body))
        rules[n] = [(s.label, s.start, s.end) for s in ex.extract(t, b)]
    ids = sorted(gold)
    subsets = {
        "all": ("all 200", np.ones(len(ids), bool)),
        "notemplate": ("no template (A+B, 130)", np.array([stratum[i] in "AB" for i in ids])),
        "template": ("template (C, 70)", np.array([stratum[i] == "C" for i in ids])),
    }
    for mode in ("exact", "relaxed"):
        _, a_rules = ev.counts_table(gold, rules, mode)
        _, a_model = ev.counts_table(gold, model, mode)
        print(f"\n== {mode} match ==")
        for key, (name, m) in subsets.items():
            print(f" [{name}]")
            line("rules (baseline)", a_rules[m], f"{mode}_{key}_rules")
            line("token classifier", a_model[m], f"{mode}_{key}_model")
            paired(a_model[m], a_rules[m], f"{mode}_{key}")
        if mode == "exact":
            print(" per label, all 200 (P / R / F1, rules | model):")
            for label in ev.LABELS:
                k = ev.LABELS.index(label)
                pr = ev.prf(*a_rules[:, k].sum(axis=0))
                pm = ev.prf(*a_model[:, k].sum(axis=0))
                n = int(a_rules[:, k, 0].sum() + a_rules[:, k, 2].sum())
                METRICS.update({f"exact_{label}_rules_f1": pr[2], f"exact_{label}_model_f1": pm[2]})
                print(
                    f"  {label:14s} n={n:3d}  rules {pr[0]:.2f}/{pr[1]:.2f}/{pr[2]:.2f} | "
                    f"model {pm[0]:.2f}/{pm[1]:.2f}/{pm[2]:.2f}"
                )

    val = pd.read_parquet(ROOT / "kaggle37" / "ner_val.parquet")
    ref = {
        str(n): [(s[0], s[1], s[2]) for s in json.loads(x)]
        for n, x in zip(val.issue_number, val.spans, strict=True)
    }
    pv = spans(json.load(open(ROOT / "kaggle37" / "pred_val.json", encoding="utf-8")))
    _, a = ev.counts_table(ref, pv, "exact")
    p, r, f = ev.prf(*a.sum(axis=(0, 1)))
    METRICS["silver_val_f1"] = f
    print(f"\nsilver validation (1,500 issues, vs silver, exact): P {p:.3f} R {r:.3f} F1 {f:.3f}")
    n_gold, n_model = sum(map(len, gold.values())), sum(map(len, model.values()))
    print(f"gold spans {n_gold}, model spans {n_model}, rule spans {sum(map(len, rules.values()))}")

    if args.no_mlflow:
        return
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="ner-tokcls-modernbert-vs-rules"):
        mlflow.set_tags(
            {**git_info(), **dvc_hashes(Path("dvc.lock")), "task": "ner", "split": "gold-200"}
        )
        mlflow.log_params(
            {
                "model": "answerdotai/ModernBERT-base",
                "labels": "silver (rules)",
                "train_issues": 15000,
                "val_issues": 1500,
                "epochs": 2,
                "lr": 3e-5,
                "batch": 16,
                "window": "512/128",
                "seed": 42,
                "headings_dropped": "half of train",
                "gold": "200 issues labelled by Claude Sonnet 5.5, reviewed by owner",
            }
        )
        mlflow.log_metrics({k: float(v) for k, v in METRICS.items()})
        mlflow.log_artifact(str(ROOT / "kaggle37" / "ner-modernbert-fp16.pt"))
        print("logged run", mlflow.active_run().info.run_id)


if __name__ == "__main__":
    main()
