"""Export a trained run to ONNX, quantize to int8, check it, and time it on this CPU.

Usage: python scripts/phase2/export_onnx.py <weights.pt> <run folder with predictions.parquet>
                                            [--sample 1000] [--latency-issues 200]

Checks (all on test-period issues, as a measurement of the serving artifact, nothing is selected):
1. ONNX fp32 against the logits the training notebook saved (max logit difference, decisions).
2. int8 against fp32 and the saved logits on the same random sample: agreement of the decisions and
   the area macro-F1 with a paired week-bootstrap interval.
3. CPU latency per issue at batch 1 and 16, inference only and with tokenization, for fp32 and int8 and
   1, 4 and all threads, on the real token lengths of the sampled issues.
Writes data/interim/onnx/{model_fp32.onnx, model_int8.onnx, report.json} (local, not committed).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.multilabel import evaluate_multilabel, paired_difference_multilabel
from triage.nn import export
from triage.nn.config import load_nn_config
from triage.nn.decode import area_prediction
from triage.nn.encode import area_names, encode_frame, final_frames, load_multitask_frame
from triage.nn.loop import score

OUT = Path("data/interim/onnx")
N_BOOT, SEED = 1000, 42


def cpu_name() -> str:
    try:
        out = subprocess.run(  # noqa: S603
            ["wmic", "cpu", "get", "name"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split("\n")
        return next(line.strip() for line in out[1:] if line.strip())
    except Exception:  # noqa: BLE001
        return platform.processor() or "unknown"


def logits_for(scorer: export.OnnxScorer, ids: list[np.ndarray], pad: int, batch: int = 8) -> dict:
    """Logits for every row, batching rows of similar length together (row order restored)."""
    order = np.argsort([len(x) for x in ids])
    out = {k: [None] * len(ids) for k in export.OUTPUTS}
    for s in range(0, len(ids), batch):
        idx = order[s : s + batch]
        res = scorer(*export.pad_batch([ids[i] for i in idx], pad))
        for k in export.OUTPUTS:
            for j, i in enumerate(idx):
                out[k][i] = res[k][j]
    return {k: np.stack(v).astype(np.float32) for k, v in out.items()}


def percentiles(ms: list[float]) -> dict[str, float]:
    a = np.asarray(ms)
    return {
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "mean": float(a.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("run", type=Path, help="folder with the run's predictions.parquet")
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--latency-issues", type=int, default=200)
    ap.add_argument("--force", action="store_true", help="export again even if the files exist")
    a = ap.parse_args()
    report: dict = {"cpu": cpu_name(), "cores": __import__("os").cpu_count()}

    fp32, int8 = OUT / "model_fp32.onnx", OUT / "model_int8.onnx"
    if a.force or not fp32.exists():
        model, meta = export.load_model(a.weights)
        export.export_onnx(model, fp32)
        del model
    if a.force or not int8.exists():
        export.quantize_int8(fp32, int8)
    report["size_mb"] = {"fp32": fp32.stat().st_size / 1e6, "int8": int8.stat().st_size / 1e6}
    print("sizes (MB):", {k: round(v) for k, v in report["size_mb"].items()}, flush=True)

    # test-period issues (the same ones the run scored), a random sample
    from transformers import AutoTokenizer

    cfg = load_nn_config(Path("configs/nn_data.yaml"))
    ckpt_meta = json.loads((a.run / "record.json").read_text())
    cfg = cfg.model_copy(update={"tokenizer": ckpt_meta["model_name"]})
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    df = load_multitask_frame(cfg)
    areas = area_names(df)
    _, test = final_frames(df, cfg)
    saved = pd.read_parquet(a.run / "predictions.parquet").set_index("issue_number")
    sample = test.sample(n=min(a.sample, len(test)), random_state=SEED).reset_index(drop=True)
    data = encode_frame(sample, tok, cfg, areas)
    ids = list(data.input_ids)
    pad = tok.pad_token_id
    lens = np.array([len(x) for x in ids])
    print(
        "sample",
        len(ids),
        "| tokens median",
        int(np.median(lens)),
        "p95",
        int(np.percentile(lens, 95)),
        flush=True,
    )
    report["tokens"] = {
        "median": float(np.median(lens)),
        "p95": float(np.percentile(lens, 95)),
        "max": int(lens.max()),
    }

    ref = {
        "type": saved.loc[
            data.issue_numbers, [c for c in saved.columns if c.startswith("logit_type::")]
        ].to_numpy(np.float32),
        "area": saved.loc[data.issue_numbers, [f"logit_area::{x}" for x in areas]].to_numpy(
            np.float32
        ),
        "flags": saved.loc[
            data.issue_numbers, [c for c in saved.columns if c.startswith("logit_flag::")]
        ].to_numpy(np.float32),
    }
    results = {"saved (GPU, fp16 autocast)": ref}
    for name, path in (("onnx fp32", fp32), ("onnx int8", int8)):
        t = time.time()
        results[name] = logits_for(export.OnnxScorer(path, threads=0), ids, pad)
        print(f"{name}: scored {len(ids)} issues in {time.time() - t:.0f}s", flush=True)

    # 1 and 2: parity and accuracy
    am = data.area_mask
    y = data.area_labels[am] > 0.5
    groups = data.groups[am]
    decisions = {k: area_prediction(v["area"][am]) for k, v in results.items()}
    report["max_abs_logit_diff_fp32_vs_saved"] = {
        k: float(np.abs(results["onnx fp32"][k] - ref[k]).max()) for k in export.OUTPUTS
    }
    report["agreement"] = {}
    for name in ("onnx fp32", "onnx int8"):
        pa, ta = decisions[name]
        pr, tr = decisions["saved (GPU, fp16 autocast)"]
        report["agreement"][name] = {
            "area_decisions_identical": float((pa == pr).all(axis=1).mean()),
            "area_top1_identical": float((ta == tr).mean()),
            "type_argmax_identical": float(
                (results[name]["type"].argmax(1) == ref["type"].argmax(1)).mean()
            ),
        }
    report["scores"] = {k: score(v, data) for k, v in results.items()}
    for name in ("onnx fp32", "onnx int8"):
        d = paired_difference_multilabel(
            y,
            *decisions[name],
            *decisions["saved (GPU, fp16 autocast)"],
            groups=groups,
            n_boot=N_BOOT,
            seed=SEED,
        )
        report.setdefault("paired_vs_saved", {})[name] = {
            "macro_f1": float(d.macro_f1),
            "ci": [d.ci["macro_f1"].low, d.ci["macro_f1"].high],
        }
    d = paired_difference_multilabel(
        y, *decisions["onnx int8"], *decisions["onnx fp32"], groups=groups, n_boot=N_BOOT, seed=SEED
    )
    report["paired_int8_vs_fp32"] = {
        "macro_f1": float(d.macro_f1),
        "ci": [d.ci["macro_f1"].low, d.ci["macro_f1"].high],
        "micro_f1": float(d.micro_f1),
        "p_at_1": float(d.p_at_1),
    }
    for name, e in (
        (n, evaluate_multilabel(y, *decisions[n], areas, groups=groups, n_boot=N_BOOT, seed=SEED))
        for n in decisions
    ):
        print(
            f"{name:28s} area macro-F1 {e.macro_f1:.3f}  micro {e.micro_f1:.3f}  p@1 {e.p_at_1:.3f}",
            flush=True,
        )
    print("agreement:", json.dumps(report["agreement"]), flush=True)
    print("paired int8 - fp32:", report["paired_int8_vs_fp32"], flush=True)

    # 3: latency on this CPU, real token lengths
    n_lat = min(a.latency_issues, len(ids))
    texts = (
        sample["title"].fillna("") + " " + sample["body"].fillna("").str.slice(0, 6000)
    ).tolist()[:n_lat]
    lat: dict = {}
    all_threads = report["cores"] or 8
    for name, path in (("fp32", fp32), ("int8", int8)):
        for threads in (1, 4, all_threads):
            sc = export.OnnxScorer(path, threads=threads)
            for _ in range(5):  # warm-up
                sc(*export.pad_batch([ids[0]], pad))
            one = []
            for r in range(n_lat):
                t = time.perf_counter()
                sc(*export.pad_batch([ids[r]], pad))
                one.append((time.perf_counter() - t) * 1000)
            tk = []
            for r in range(min(n_lat, 100)):
                t = time.perf_counter()
                tok(texts[r], truncation=True, max_length=cfg.max_len)
                tk.append((time.perf_counter() - t) * 1000)
            b16 = []
            for s in range(0, min(n_lat, 160), 16):
                t = time.perf_counter()
                sc(*export.pad_batch(ids[s : s + 16], pad))
                b16.append((time.perf_counter() - t) * 1000 / len(ids[s : s + 16]))
            lat[f"{name}, {threads} threads"] = {
                "batch1_ms": percentiles(one),
                "batch16_ms_per_issue": percentiles(b16),
                "tokenize_ms": percentiles(tk),
            }
            r = lat[f"{name}, {threads} threads"]
            print(
                f"{name:5s} {threads:2d} threads | batch 1 p50 {r['batch1_ms']['p50']:.0f} p95 {r['batch1_ms']['p95']:.0f} ms"
                f" | batch 16 per issue p50 {r['batch16_ms_per_issue']['p50']:.0f} p95 {r['batch16_ms_per_issue']['p95']:.0f} ms"
                f" | tokenize p95 {r['tokenize_ms']['p95']:.1f} ms",
                flush=True,
            )
    report["latency"] = lat
    # latency by length: the p95 is driven by the long issues
    sc = export.OnnxScorer(int8, threads=4)
    by_len = {}
    for lo, hi in ((0, 128), (128, 256), (256, 513)):
        sel = [i for i in range(len(ids)) if lo <= len(ids[i]) < hi][:40]
        if sel:
            ms = []
            for i in sel:
                t = time.perf_counter()
                sc(*export.pad_batch([ids[i]], pad))
                ms.append((time.perf_counter() - t) * 1000)
            by_len[f"{lo}-{hi - 1} tokens"] = {"n": len(sel), **percentiles(ms)}
    report["int8_4threads_by_length"] = by_len
    print("int8, 4 threads, batch 1 by length:", json.dumps(by_len), flush=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print("report written:", OUT / "report.json")


if __name__ == "__main__":
    main()
