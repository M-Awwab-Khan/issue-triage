"""Calibration of the final runs' probabilities on the test period (a measurement, nothing tuned).

Usage: python scripts/phase2/calibration.py <run folder> [<run folder> ...] [--figure PATH]

For each run, for the type head (softmax), the area head (28 sigmoids) and the flags head:
- expected calibration error (ECE, 10 equal-width bins), log-loss, before and after temperature scaling;
- the temperature is fitted out-of-block: the test weeks are cut into two consecutive blocks, T is fitted
  on one block and applied to the other, so no row is calibrated by a T that saw it. The fit uses
  labels from the test period, which is fine for a measurement of "what would calibration buy" but is
  not how a deployed T is chosen (that comes from validation or shadow-mode data);
- week-bootstrap intervals for the ECE difference (1,000 resamples of ISO weeks, paired);
- a coverage table for "answer automatically only above a confidence" on the top area and the type.
Temperature scaling leaves the sigmoid >= 0.5 rule and every argmax unchanged, so F1 and precision@1
do not move; this is checked, not assumed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.calibration import (
    bce_sigmoid,
    ece,
    fit_temperature,
    nll_softmax,
    reliability,
    sigmoid_probs,
    softmax_probs,
)
from triage.nn.decode import area_prediction
from triage.nn.encode import FLAGS, TYPES
from triage.nn.thresholds import block_of

N_BOOT, SEED, N_BLOCKS = 1000, 42, 2
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


def load(folder: Path) -> tuple[pd.DataFrame, list[str]]:
    rec = json.loads((folder / "record.json").read_text())
    return pd.read_parquet(folder / "predictions.parquet"), list(rec["areas"])


def crossfit_temperature(
    logits: np.ndarray, target: np.ndarray, weeks: np.ndarray, kind: str
) -> tuple[np.ndarray, list[float]]:
    """Per-row temperature: each block is scaled by the T fitted on the other blocks."""
    blk = block_of(weeks, N_BLOCKS)
    t_row = np.empty(len(logits))
    fitted = []
    for b in range(N_BLOCKS):
        t = fit_temperature(logits[blk != b], target[blk != b], kind)
        t_row[blk == b] = t
        fitted.append(t)
    return t_row, fitted


def week_bootstrap(weeks: np.ndarray, fn, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:  # type: ignore[no-untyped-def]
    """`fn(row_indices)` on `n_boot` resamples of whole weeks (with replacement)."""
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(weeks, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(uniq))]
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        out[i] = fn(np.concatenate([members[k] for k in pick]))
    return out


def interval(x: np.ndarray) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def head_report(
    name: str,
    p_before: np.ndarray,
    p_after: np.ndarray,
    correct: np.ndarray,
    weeks: np.ndarray,
    extra: dict,
) -> dict:
    """ECE before/after with a paired week-bootstrap interval for the difference."""
    pb, pa, c = p_before.ravel(), p_after.ravel(), correct.ravel().astype(float)
    per_row = pb.size // len(weeks)  # cases per issue: 1 for a top label, 28 for area pairs

    def diff(rows: np.ndarray) -> float:
        cases = (rows[:, None] * per_row + np.arange(per_row)[None, :]).ravel()
        return ece(pb[cases], c[cases]) - ece(pa[cases], c[cases])

    d = week_bootstrap(weeks, diff)
    out = {
        "n_cases": int(pb.size),
        "ece_before": ece(pb, c),
        "ece_after": ece(pa, c),
        "ece_drop": float(ece(pb, c) - ece(pa, c)),
        "ece_drop_ci": interval(d),
    } | extra
    print(
        f"  {name:20s} ECE {out['ece_before']:.3f} -> {out['ece_after']:.3f}"
        f" | drop {out['ece_drop']:+.3f} [{out['ece_drop_ci'][0]:+.3f}, {out['ece_drop_ci'][1]:+.3f}]"
        + "".join(f" | {k} {v:.3f}" if isinstance(v, float) else "" for k, v in extra.items()),
        flush=True,
    )
    return out


def analyse(folder: Path) -> dict:
    preds, areas = load(folder)
    report: dict = {"run": folder.name}

    # type: softmax over 4 classes, rows with a type label
    t = preds[preds["type_true"].notna()]
    z = t[[f"logit_type::{x}" for x in TYPES]].to_numpy(np.float64)
    lab = np.array([TYPES.index(x) for x in t["type_true"]])
    wk = t["week"].to_numpy()
    temp, fitted = crossfit_temperature(z, lab, wk, "softmax")
    p_b = softmax_probs(z)
    p_a = np.vstack([softmax_probs(z[i : i + 1], temp[i])[0] for i in range(len(z))])
    top_b, top_a = p_b.max(1), p_a.max(1)
    correct = z.argmax(1) == lab
    nll_b = nll_softmax(z, lab)
    nll_a = float(-np.log(p_a[np.arange(len(z)), lab]).mean())
    report["type"] = head_report(
        "type (top label)", top_b, top_a, correct, wk,
        {"nll_before": nll_b, "nll_after": nll_a, "T_block0": fitted[0], "T_block1": fitted[1]},
    )  # fmt: skip
    if not (p_a.argmax(1) == z.argmax(1)).all():
        raise RuntimeError("temperature scaling changed a type argmax")
    report["type"]["accuracy"] = float(correct.mean())
    report["type"]["_curves"] = (top_b, top_a, correct)

    # area: 28 independent sigmoids, rows with an area label
    a = preds[preds["area_labeled"]]
    za = a[[f"logit_area::{x}" for x in areas]].to_numpy(np.float64)
    ya = a[[f"area_true::{x}" for x in areas]].to_numpy(bool)
    wa = a["week"].to_numpy()
    temp_a, fitted_a = crossfit_temperature(za, ya.astype(float), wa, "sigmoid")
    pa_b = sigmoid_probs(za)
    pa_a = 1.0 / (1.0 + np.exp(-za / temp_a[:, None]))
    bce_b = bce_sigmoid(za, ya)
    bce_a = float(
        -(ya * np.log(np.clip(pa_a, 1e-12, 1)) + (~ya) * np.log(np.clip(1 - pa_a, 1e-12, 1))).mean()
    )
    report["area_pairs"] = head_report(
        "area (issue x area)", pa_b, pa_a, ya, wa,
        {"bce_before": bce_b, "bce_after": bce_a, "T_block0": fitted_a[0], "T_block1": fitted_a[1]},
    )  # fmt: skip
    top = za.argmax(1)
    hit = ya[np.arange(len(za)), top]
    ct_b, ct_a = pa_b[np.arange(len(za)), top], pa_a[np.arange(len(za)), top]
    report["area_top1"] = head_report(
        "area (top-1 area)", ct_b, ct_a, hit, wa, {"p_at_1": float(hit.mean())}
    )
    report["area_top1"]["_curves"] = (ct_b, ct_a, hit)
    # temperature does not move the decisions: same rule on scaled logits
    p0, t0 = area_prediction(za.astype(np.float32))
    p1, t1 = area_prediction((za / temp_a[:, None]).astype(np.float32))
    report["decisions_unchanged_by_temperature"] = bool((p0 == p1).all() and (t0 == t1).all())

    # flags: every row, 4 independent sigmoids
    zf = preds[[f"logit_flag::{x}" for x in FLAGS]].to_numpy(np.float64)
    yf = preds[[f"flag_true::{x}" for x in FLAGS]].to_numpy(bool)
    wf = preds["week"].to_numpy()
    temp_f, fitted_f = crossfit_temperature(zf, yf.astype(float), wf, "sigmoid")
    pf_b = sigmoid_probs(zf)
    pf_a = 1.0 / (1.0 + np.exp(-zf / temp_f[:, None]))
    report["flags_pairs"] = head_report(
        "flags (issue x flag)", pf_b, pf_a, yf, wf,
        {"bce_before": bce_sigmoid(zf, yf), "T_block0": fitted_f[0], "T_block1": fitted_f[1]},
    )  # fmt: skip
    report["flags_pairs"]["_curves"] = (pf_b.ravel(), pf_a.ravel(), yf.ravel())

    # selective answering: act automatically only when the (calibrated) confidence is high enough
    rows = []
    for thr in THRESHOLDS:
        m_area, m_type = ct_a >= thr, top_a >= thr
        rows.append(
            {
                "threshold": thr,
                "area_coverage": float(m_area.mean()),
                "area_p_at_1": float(hit[m_area].mean()) if m_area.any() else None,
                "type_coverage": float(m_type.mean()),
                "type_accuracy": float(correct[m_type].mean()) if m_type.any() else None,
            }
        )
    report["selective"] = rows
    for r in rows:
        print(
            f"  confidence >= {r['threshold']:.1f}: area covers {r['area_coverage']:.0%} at p@1 {r['area_p_at_1'] or float('nan'):.3f}"
            f" | type covers {r['type_coverage']:.0%} at accuracy {r['type_accuracy'] or float('nan'):.3f}",
            flush=True,
        )
    return report


def draw(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, grey = "#0072B2", "#D55E00", "#6b7280"  # colour-blind-safe pair
    panels = (("type", "Type: top-label confidence"), ("area_top1", "Area: top-area confidence"),
              ("flags_pairs", "Flags: each issue x flag"))  # fmt: skip
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), gridspec_kw={"height_ratios": [3, 1]})
    for col, (key, title) in enumerate(panels):
        before, after, correct = report[key]["_curves"]
        top, bottom = axes[0, col], axes[1, col]
        top.plot([0, 1], [0, 1], "--", color=grey, lw=1)
        for p, color, label in (
            (before, blue, "before"),
            (after, orange, "after (T fitted out-of-block)"),
        ):
            r = reliability(p, correct, 10)
            ok = r.count > 0
            top.plot(r.confidence[ok], r.accuracy[ok], "-o", color=color, lw=1.5, ms=4, label=label)
        top.set_title(
            f"{title}\nECE {report[key]['ece_before']:.3f} -> {report[key]['ece_after']:.3f}",
            fontsize=10,
        )
        top.set_xlim(0, 1)
        top.set_ylim(0, 1)
        top.set_ylabel("fraction correct" if col == 0 else "")
        top.grid(alpha=0.2)
        if col == 0:
            top.legend(frameon=False, fontsize=8, loc="upper left")
        r = reliability(before, correct, 10)
        bottom.bar((r.edges[:-1] + r.edges[1:]) / 2, r.count, width=0.085, color=blue, alpha=0.8)
        bottom.set_yscale("log")
        bottom.set_xlabel("predicted probability")
        bottom.set_ylabel("cases (log)" if col == 0 else "")
        bottom.set_xlim(0, 1)
    fig.suptitle(f"Calibration on the test period: {report['run']}", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument(
        "--figure", type=Path, default=None, help="reliability figure for the first run"
    )
    a = ap.parse_args()
    reports = []
    for folder in a.runs:
        print(folder.name, flush=True)
        reports.append(analyse(folder))
    if a.figure:
        draw(reports[0], a.figure)
        print("figure:", a.figure)
    clean = [
        {
            k: ({kk: vv for kk, vv in v.items() if kk != "_curves"} if isinstance(v, dict) else v)
            for k, v in r.items()
        }
        for r in reports
    ]
    out = Path("data/interim/calibration")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(clean, indent=1, default=float))
    print("report:", out / "report.json")


if __name__ == "__main__":
    main()
