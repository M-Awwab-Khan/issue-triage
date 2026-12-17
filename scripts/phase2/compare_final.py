"""Final-run summary on the test period: three seeds, their average, LoRA, all against the LR baseline.

Usage: python scripts/phase2/compare_final.py <seed folders..> --lora <folder>
Reads `predictions.parquet` of each recorded final run (truth and raw logits; no text) and the saved
logistic regression refit as in Phase 1 (`scripts/phase1/final_test.py`: C = 10, threshold 0.5).
Prints, for the area task: each seed's macro-F1, the mean and spread over seeds, the macro-F1 of the
seed-averaged logits, and paired differences (A - B, week bootstrap, 1,000 resamples, seed 42):
averaged model minus LR, LoRA minus LR, LoRA minus the full model of the same seed.
"A beats B" only when the whole paired macro-F1 interval is above 0. The test period is not selected on.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from triage.eval.multilabel import evaluate_multilabel, paired_difference_multilabel
from triage.nn.decode import area_prediction

N_BOOT, SEED = 1000, 42


def load(folder: Path) -> pd.DataFrame:
    p = pd.read_parquet(folder / "predictions.parquet")
    return p[p["area_labeled"]].sort_values("issue_number").reset_index(drop=True)


def lr_baseline(
    areas: list[str], issues: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Refit the Phase 1 area LR exactly as `scripts/phase1/final_test.py` did (C = 10, threshold 0.5,
    all labelled history before the test period) and return its decisions aligned to `issues`.

    Phase 1 did not save its test predictions, so this recomputes them: same code, same settings,
    nothing tuned. The macro-F1 printed for it should match results.md (0.635) as a check.
    """
    from triage.train import area as A
    from triage.train.config import load_area_config
    from triage.train.splits import make_final_split

    cfg = load_area_config(Path("configs/area.yaml"))
    df, lr_areas = A.load_area_frame(cfg)
    train, test = make_final_split(
        df,
        train_start=date(2016, 1, 1),
        test_start=cfg.window.test_start,
        test_end=cfg.window.test_end,
    )
    preds = {
        p.model: p
        for p in A.fit_predict(train, test, lr_areas, cfg, "test", alpha=1.0 / 10.0, threshold=0.5)
    }
    p = preds["lr_balanced"]
    order = pd.Series(np.arange(len(p.issue_numbers)), index=p.issue_numbers).loc[issues].to_numpy()
    cols = [lr_areas.index(x) for x in areas]
    pred = p.y_pred[order][:, cols]
    truth = p.y_true[order][:, cols]
    if not (truth == y).all():
        raise SystemExit("the LR run and the recorded runs disagree on the true areas")
    top = np.array([cols.index(t) for t in p.top[order]])
    return pred, top


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", nargs="+", type=Path)
    ap.add_argument("--lora", type=Path, required=True)
    a = ap.parse_args()

    runs = [load(f) for f in a.seeds]
    lora = load(a.lora)
    base = runs[0]
    for r in [*runs, lora]:
        if not (r["issue_number"].to_numpy() == base["issue_number"].to_numpy()).all():
            raise SystemExit("the runs do not cover the same issues")
    true_cols = [c for c in base.columns if c.startswith("area_true::")]
    areas = [c.split("::", 1)[1] for c in true_cols]
    y = base[true_cols].to_numpy(dtype=bool)
    cols = [f"logit_area::{x}" for x in areas]
    g = base["week"].to_numpy()

    pl, tl = lr_baseline(areas, base["issue_number"].to_numpy(), y)

    def logits(r: pd.DataFrame) -> np.ndarray:
        return r[cols].to_numpy(dtype=np.float32)

    def decide(lg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, t = area_prediction(lg)
        return p, t

    def ev(p: np.ndarray, t: np.ndarray):  # noqa: ANN202
        return evaluate_multilabel(y, p, t, areas, groups=g, n_boot=N_BOOT, seed=SEED)

    def show(name: str, e) -> None:  # noqa: ANN001
        ci = e.ci
        print(
            f"{name:22s} macro-F1 {e.macro_f1:.3f} [{ci['macro_f1'].low:.3f}, {ci['macro_f1'].high:.3f}]"
            f" | micro {e.micro_f1:.3f} | p@1 {e.p_at_1:.3f}"
        )

    def diff(name: str, p1, t1, p2, t2) -> None:  # noqa: ANN001
        d = paired_difference_multilabel(y, p1, t1, p2, t2, groups=g, n_boot=N_BOOT, seed=SEED)
        print(f"{name}")
        for m in ("macro_f1", "micro_f1", "p_at_1"):
            c = d.ci[m]
            print(f"   {m:9s} {getattr(d, m):+.3f} [{c.low:+.3f}, {c.high:+.3f}]")
        print("   A beats B on macro-F1 (whole interval above 0):", d.a_beats_b)

    print(f"n = {len(y):,} area-labelled test issues, {len(areas)} areas")
    seed_scores = []
    for f, r in zip(a.seeds, runs, strict=True):
        e = ev(*decide(logits(r)))
        seed_scores.append(e.macro_f1)
        show(f.name, e)
    s = np.array(seed_scores)
    print(f"seeds: mean {s.mean():.3f}, sd {s.std(ddof=1):.3f}, range {s.min():.3f}-{s.max():.3f}")
    avg = np.mean([logits(r) for r in runs], axis=0)
    pa, ta = decide(avg)
    show("average of seeds", ev(pa, ta))
    show("LR baseline", ev(pl, tl))
    show(a.lora.name, ev(*decide(logits(lora))))
    print()
    diff("A = seed-averaged ModernBERT, B = LR", pa, ta, pl, tl)
    for f, r in zip(a.seeds, runs, strict=True):
        diff(f"A = {f.name}, B = LR", *decide(logits(r)), pl, tl)
    pe, te = decide(logits(lora))
    diff("A = LoRA r16, B = LR", pe, te, pl, tl)
    pf, tf = decide(logits(runs[0]))
    diff(f"A = LoRA r16, B = {a.seeds[0].name} (full, same seed)", pe, te, pf, tf)


if __name__ == "__main__":
    main()
