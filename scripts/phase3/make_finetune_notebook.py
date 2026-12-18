"""Generate notebooks/15_dedup_finetune_kaggle.ipynb from src/triage/dedup/finetune.py.

The training code cell is the module's source, pasted unchanged, so the code that runs on Kaggle is
the code the unit tests cover. Re-run this script after editing finetune.py.
"""

from __future__ import annotations

import json
from pathlib import Path

SRC = Path("src/triage/dedup/finetune.py").read_text(encoding="utf-8")
cells: list[dict] = []


def md(s: str) -> None:
    cells.append(
        {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
    )


def code(s: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": s.strip("\n").splitlines(True),
        }
    )


md("""
# 15 - Contrastive fine-tune of the duplicate bi-encoder (Kaggle GPU, Phase 3.4)

Fine-tunes `sentence-transformers/all-MiniLM-L6-v2` (the first stage chosen in 3.2) on the known duplicate
pairs from BEFORE 2024-01-01, three times (seeds 42, 43, 44), then embeds all 64,806 issues with each fine-tuned
model. Scoring happens on the laptop with the same harness as 3.1 to 3.3.

**Every setting is fixed in advance** (decisions.md, 2026-12-18): 3 epochs, learning rate 2e-5, batch 32 pairs,
scale 20 (temperature 0.05), 256 tokens, one hard negative per pair. Nothing is tuned on validation or test.
The pass rule is fixed too: the fine-tune counts only if the paired MRR difference to zero-shot MiniLM on the
test pairs has a 95% interval above 0 for seed 42; seeds 43 and 44 are reported as a robustness check.

Data: a PRIVATE Kaggle dataset with `dedup_inputs.parquet` (issue text) and `train_pairs.npz`. The notebook never
prints issue text. Requirements: GPU (T4 x1), Internet ON (model download). Expected time: about 15 to 30 min.
Outputs (Output tab): `emb_minilm-ft-s42.npz`, `emb_minilm-ft-s43.npz`, `emb_minilm-ft-s44.npz` (about 100 MB each)
and `minilm-ft-s42.pt` (the seed 42 weights).
""")
md("## 1 - GPU, data, hashes, and the leakage check")
code("""
import glob
import hashlib
import os
import time

import numpy as np
import pandas as pd
import torch

assert torch.cuda.is_available(), "turn the GPU on: Settings > Accelerator > GPU T4 x1"
print("GPU:", torch.cuda.get_device_name(0))
paths = glob.glob("/kaggle/input/*/train_pairs.npz")
assert len(paths) == 1, f"expected one dataset with train_pairs.npz, found {paths}"
DATA = os.path.dirname(paths[0])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


texts = pd.read_parquet(f"{DATA}/dedup_inputs.parquet")["text"].tolist()
z = np.load(DATA + "/train_pairs.npz")
q, pos, pool, comp, train_end_row = z["q"], z["pos"], z["pool"], z["comp"], int(z["train_end_row"])
print("issues:", len(texts), "| training pairs:", len(q), "| hard-negative pool:", pool.shape)
print("dedup_inputs.parquet sha256:", sha256(f"{DATA}/dedup_inputs.parquet"))
print("train_pairs.npz sha256:", sha256(f"{DATA}/train_pairs.npz"))
assert len(texts) == 64806 and len(q) == 998 and pool.shape == (998, 20), "unexpected data: stop"
# leakage check: every row used for training is an issue created before 2024-01-01
assert max(q.max(), pos.max(), pool.max()) < train_end_row == 47182, "a training row is not before 2024"
assert (pool[pool >= 0] < np.repeat(q, 20).reshape(-1, 20)[pool >= 0]).all(), "a negative is not earlier"
print("leakage check passed: all training rows are before row", train_end_row)
""")
md("""
## 2 - The training code (the source of `src/triage/dedup/finetune.py`, unchanged)

Read `contrastive_loss` first: it is the whole idea in 10 lines.
""")
code(SRC)
md("""
## 3 - Train three seeds and embed every issue with each (about 5 to 10 minutes per seed on a T4)

Each seed starts again from the pretrained checkpoint. The printed loss should fall from about 2 to well below 1.
""")
code("""
HF_ID = "sentence-transformers/all-MiniLM-L6-v2"
rows = np.random.default_rng(0).choice(len(texts), 2000, replace=False)
for seed in (42, 43, 44):
    t0 = time.time()
    net, tok, history = train_biencoder(texts, q, pos, pool, comp, HF_ID, seed)
    vectors = embed_with(net, tok, texts)
    assert np.isfinite(vectors).all() and abs(np.linalg.norm(vectors, axis=1) - 1).max() < 1e-3
    sample = vectors[rows]
    off_diag = (sample @ sample.T)[~np.eye(len(sample), dtype=bool)]
    print(f"seed {seed}: mean cosine between random issues {off_diag.mean():.3f} (collapse would be near 1)")
    name = f"/kaggle/working/emb_minilm-ft-s{seed}.npz"
    np.savez(name, vectors=vectors, done=np.ones(len(texts), dtype=bool))
    if seed == 42:
        torch.save(net.state_dict(), "/kaggle/working/minilm-ft-s42.pt")
    print(f"seed {seed} done in {time.time() - t0:.0f}s; sha256 {sha256(name)}")
    del net, tok
    torch.cuda.empty_cache()
""")
md("""
## 4 - Download

From the Output tab download the three `emb_minilm-ft-s*.npz` files and `minilm-ft-s42.pt`. Put the `.npz` files in
`data/interim/dedup/` on the laptop (private, gitignored) and tell Claude. Delete the private dataset afterwards.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
Path("notebooks/15_dedup_finetune_kaggle.ipynb").write_text(
    json.dumps(nb, indent=1, ensure_ascii=True), encoding="utf-8"
)
print("ok", len(cells), "cells")
