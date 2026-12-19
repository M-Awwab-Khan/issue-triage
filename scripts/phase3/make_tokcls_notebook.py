"""Generate notebooks/16_ner_tokcls_kaggle.ipynb from src/triage/ner/tokcls.py.

The training code cell is the module's source, pasted unchanged, so the code that runs on Kaggle is
the code the unit tests cover. Re-run this script after editing tokcls.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

WIDE = len(sys.argv) > 1 and sys.argv[1] == "wide"

SRC = Path("src/triage/ner/tokcls.py").read_text(encoding="utf-8")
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
# 16 - Token classifier for issue entities (Kaggle GPU, Phase 3.7)

Fine-tunes `answerdotai/ModernBERT-base` to tag six entity types (VERSION, OS, RENDERER, GPU, ERROR_MESSAGE,
COMPONENT) with BIO tags, trained on SILVER labels (rules) for 15,000 issues from before 2024-07-01. Then it
predicts spans for 1,500 silver validation issues (2024-07 to 2024-12) and for the 200 GOLD issues, which were
never trained on. Scoring against gold happens on the laptop (3.8).

**Every setting is fixed in advance** (decisions.md, 2026-12-19): 2 epochs, learning rate 3e-5, batch 16,
windows of 512 tokens with 128 overlap, seed 42, half of the training issues with their markdown heading lines
deleted. Nothing is tuned on validation or gold.

Data: a PRIVATE Kaggle dataset with `ner_train.parquet`, `ner_val.parquet`, `ner_gold.parquet`. The notebook never
prints issue text. Requirements: GPU (T4 x1), Internet ON (model download). Expected time: about 1 to 1.5 hours.
Outputs (Output tab): `pred_val.json`, `pred_gold.json` (character spans only), `ner-modernbert-fp16.pt`.
""")
md("## 1 - GPU, data, hashes, and the leakage check")
code("""
import glob
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch

assert torch.cuda.is_available(), "turn the GPU on: Settings > Accelerator > GPU T4 x1"
print("GPU:", torch.cuda.get_device_name(0))
paths = glob.glob("/kaggle/input/*/ner_train.parquet")
assert len(paths) == 1, f"expected one dataset with ner_train.parquet, found {paths}"
DATA = os.path.dirname(paths[0])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


train = pd.read_parquet(f"{DATA}/ner_train.parquet")
val = pd.read_parquet(f"{DATA}/ner_val.parquet")
gold = pd.read_parquet(f"{DATA}/ner_gold.parquet")
for n in ("train", "val", "gold"):
    print(f"ner_{n}.parquet sha256:", sha256(f"{DATA}/ner_{n}.parquet"))
print("train", len(train), "| val", len(val), "| gold", len(gold), "| headers dropped in train:", int(train.headers_dropped.sum()))
assert (len(train), len(val), len(gold)) == (15000, 1500, 200), "unexpected data: stop"
leak = set(gold.issue_number) & (set(train.issue_number) | set(val.issue_number))
assert not leak, "a gold issue is in train or val: stop"
print("leakage check passed: no gold issue in train or val")
""")
md("""
## 2 - The code (the source of `src/triage/ner/tokcls.py`, unchanged)

Read `token_labels` (how character spans become BIO tags) and `decode_spans` (how tags become spans) first.
""")
code(SRC)
md("""
## 3 - Tokenise into windows and train (about 1 to 1.5 hours on a T4)

The printed loss should fall from about 2.5 to below 0.1 within the first epoch.
""")
code("""
HF_ID = "answerdotai/ModernBERT-base"
from transformers import AutoTokenizer

tok0 = AutoTokenizer.from_pretrained(HF_ID)
items = []
for text, spans in zip(train.text, train.spans):
    items += encode_windows(tok0, text, [tuple(s) for s in json.loads(spans)])
print("training windows:", len(items), "from", len(train), "issues")
t0 = time.time()
model, tok = train_tokcls(items, HF_ID, seed=42)
print(f"trained in {time.time() - t0:.0f}s")
torch.save({k: v.half() for k, v in model.state_dict().items()}, "/kaggle/working/ner-modernbert-fp16.pt")
""")
md("""
## 4 - Predict spans for validation (silver) and gold, and score validation

Validation is scored against SILVER labels: exact span and label, micro precision, recall, F1. This only checks
that training worked; the real evaluation is against gold on the laptop.
""")
code("""
def run(df):
    return {int(n): predict_spans(model, tok, t) for n, t in zip(df.issue_number, df.text)}


t0 = time.time()
pred_val, pred_gold = run(val), run(gold)
print(f"predicted {len(pred_val)} + {len(pred_gold)} issues in {time.time() - t0:.0f}s")
tp = fp = fn = 0
for n, spans in zip(val.issue_number, val.spans):
    ref = {tuple(s) for s in json.loads(spans)}
    got = set(pred_val[int(n)])
    tp += len(ref & got)
    fp += len(got - ref)
    fn += len(ref - got)
p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
print(f"silver validation, exact span+label: precision {p:.3f} recall {r:.3f} F1 {2 * p * r / max(p + r, 1e-9):.3f}")
json.dump({str(k): v for k, v in pred_val.items()}, open("/kaggle/working/pred_val.json", "w"))
json.dump({str(k): v for k, v in pred_gold.items()}, open("/kaggle/working/pred_gold.json", "w"))
print("spans predicted on gold:", sum(len(v) for v in pred_gold.values()))
""")
md("""
## 5 - Download

From the Output tab download `pred_val.json`, `pred_gold.json` and `ner-modernbert-fp16.pt`. Put them in
`data/interim/ner/kaggle37/` on the laptop (private, gitignored) and tell Claude. Delete the private dataset afterwards.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
text = json.dumps(nb, indent=1, ensure_ascii=True)
name = "notebooks/16_ner_tokcls_kaggle.ipynb"
if WIDE:
    name = "notebooks/17_ner_tokcls_wide_kaggle.ipynb"
    for old, new in [
        (
            "# 16 - Token classifier for issue entities (Kaggle GPU, Phase 3.7)",
            "# 17 - Token classifier trained on WIDENED silver labels (Kaggle GPU, NER round 2)",
        ),
        (
            "(decisions.md, 2026-12-19): 2 epochs",
            "(decisions.md, 2026-12-19, rounds 1 and 2): the same 2 epochs",
        ),
        ("(15000, 1500, 200)", "(15000, 1500, 350)"),
        ("pred_val.json", "pred_val_wide.json"),
        ("pred_gold.json", "pred_gold_wide.json"),
        ("ner-modernbert-fp16.pt", "ner-modernbert-wide-fp16.pt"),
        ("kaggle37", "kaggle38"),
    ]:
        if old not in text:
            raise SystemExit(f"notebook text changed, update the substitution: {old}")
        text = text.replace(old, new)
Path(name).write_text(text, encoding="utf-8")
print("ok", name, len(cells), "cells")
