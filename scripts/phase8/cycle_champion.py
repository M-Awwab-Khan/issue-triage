"""Phase 8.6 (R1 step 3): score the CHAMPION on the cycle evaluation window.

The champion is the served model (fp32 ONNX, `LabelModel`), trained on issues before 2025-01-01. The
evaluation window is every settled issue created 2026-10-01 to 2026-12-05 (inclusive), after both
training cutoffs. Output: `predictions.parquet` in the same layout the training run writes (truth
and raw logits, no text), so champion and challenger go through the same code.

    python scripts/phase8/cycle_champion.py --out data/interim/cycle1/champion
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from triage.mcp_server.labels import LabelModel
from triage.nn.config import load_nn_config
from triage.nn.encode import FLAGS, TYPES, area_names, final_frames, label_set, load_multitask_frame
from triage.nn.record import predictions_frame

TEST_START, TEST_END = date(2026, 10, 1), date(2026, 12, 6)  # fixed in decisions.md (R1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = load_nn_config(Path("configs/nn_data.yaml"))
    window = cfg.window.model_copy(update={"test_start": TEST_START, "test_end": TEST_END})
    cfg = cfg.model_copy(update={"window": window})
    df = load_multitask_frame(cfg)
    areas = area_names(df)
    _, test = final_frames(df, cfg)
    model = LabelModel()
    if list(model.areas) != sorted(areas):
        raise SystemExit("the served model's area list differs from the data's")
    n = len(test)
    out = {
        "type": np.zeros((n, len(TYPES)), np.float32),
        "area": np.zeros((n, len(areas)), np.float32),
        "flags": np.zeros((n, len(FLAGS)), np.float32),
    }
    for i, (_, r) in enumerate(test.iterrows()):
        body = str(r["body"]) if isinstance(r["body"], str) else ""
        lg = model.logits(str(r["title"]), body)
        out["type"][i], out["area"][i], out["flags"][i] = (
            lg["type"][0],
            lg["area"][0],
            lg["flags"][0],
        )
        if (i + 1) % 100 == 0:
            print(i + 1, "of", n, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    frame = predictions_frame(label_set(test, areas), out)
    frame.to_parquet(a.out / "predictions.parquet", index=False)
    onnx = model.path
    print("issues", n, "| onnx md5", hashlib.md5(onnx.read_bytes()).hexdigest())  # noqa: S324
    print(
        pd.Series(frame["area_labeled"]).sum(),
        "area-labelled,",
        frame["type_true"].notna().sum(),
        "type-labelled",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
