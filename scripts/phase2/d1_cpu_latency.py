"""CPU latency of the System One arm (d1-omni-600M, two questions per issue), batch 1, real issues.

Usage: python scripts/phase2/d1_cpu_latency.py <f-d1-zeroshot folder> [--issues 40] [--threads 4 12]

Loads the pinned revision in float32 (float16 is very slow on CPU) with `trust_remote_code=True`, which
runs the model repository's Python code on this machine: only do this at the pinned revision whose code
was read (notebooks/12_d1_probe.ipynb) and with no secrets in the environment (checked). Times, per issue,
building the two questions with the model's own tokenizer plus the forward pass for both (area and type),
so it is the cost of answering one issue. It reads test-period issue text only to time it; nothing is
scored. It also compares the float32 CPU logits with the saved float16 Kaggle zero-shot logits on the
same issues. A LoRA model costs the same once the adapters are merged into the weights.
Writes data/interim/d1_cpu/report.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from triage.nn import d1

SEED = 42
OUT = Path("data/interim/d1_cpu")


def pct(ms: list[float]) -> dict[str, float]:
    a = np.array(ms)
    return {
        "n": len(a),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "mean": float(a.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="folder of the d1 zero-shot run (predictions.parquet)")
    ap.add_argument("--issues", type=int, default=40)
    ap.add_argument("--threads", type=int, nargs="+", default=[4, 12])
    a = ap.parse_args()

    record = json.loads((a.run / "record.json").read_text())
    areas = record["areas"]
    saved = pd.read_parquet(a.run / "predictions.parquet").set_index("issue_number")
    df = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "created_at", "title", "body"]
    )
    df = df[
        (pd.to_datetime(df["created_at"]) >= pd.Timestamp("2025-01-01", tz="UTC"))
        & df["issue_number"].isin(saved.index)
    ]
    df = df.sample(n=a.issues, random_state=SEED).reset_index(drop=True)

    d1.refuse_secrets_in_environment()
    from transformers import AutoModel

    t0 = time.time()
    model = AutoModel.from_pretrained(
        d1.D1_MODEL, revision=d1.D1_REVISION, trust_remote_code=True, dtype=torch.float32
    ).eval()
    mod = d1.remote_module(model)
    print(
        f"loaded in {time.time() - t0:.0f}s, parameters {sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )

    questions = d1.build_questions(areas)
    q_area, q_type = questions["area"], questions["type"]
    states = [d1.make_state(t, b) for t, b in zip(df["title"], df["body"], strict=True)]

    def one(i: int) -> tuple[np.ndarray, np.ndarray, float, int]:
        t = time.perf_counter()
        rows = d1.make_rows(model, mod, states[i], [q_area]) + d1.make_rows(
            model, mod, states[i], [q_type]
        )
        n_tokens = sum(len(r[1]) for r in rows)
        zs = d1.row_logits(model, mod, rows)
        area = torch.log_softmax(zs[0].float(), -1).numpy()
        typ = zs[1].float().numpy()
        return area, typ, (time.perf_counter() - t) * 1000, n_tokens

    report: dict = {
        "cpu": platform.processor(),
        "cores": __import__("os").cpu_count(),
        "torch": torch.__version__,
        "dtype": "float32",
        "issues": a.issues,
    }
    area_cols = [f"logit_area::{x}" for x in areas]
    type_cols = [c for c in saved.columns if c.startswith("logit_type::")]
    with torch.inference_mode():
        for th in a.threads:
            torch.set_num_threads(th)
            one(0)
            one(1)  # warm-up
            ms, toks, ta, aa = [], [], [], []
            for i in range(a.issues):
                area, typ, t, n_tok = one(i)
                ms.append(t)
                toks.append(n_tok)
                s = saved.loc[df.loc[i, "issue_number"]]
                ta.append(int(typ.argmax() == np.argmax(s[type_cols].to_numpy(float))))
                aa.append(int(area.argmax() == np.argmax(s[area_cols].to_numpy(float))))
            report[f"threads_{th}"] = {
                **pct(ms),
                "tokens_per_issue_mean": float(np.mean(toks)),
                "type_argmax_agrees_with_kaggle_fp16": float(np.mean(ta)),
                "area_top1_agrees_with_kaggle_fp16": float(np.mean(aa)),
            }
            print(f"threads {th}: {report[f'threads_{th}']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print("report written:", OUT / "report.json")


if __name__ == "__main__":
    main()
