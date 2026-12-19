"""Run the round-1 token classifier (saved Kaggle weights) on the round-2 test texts, on the CPU.

Usage: python scripts/phase3/ner_predict_local.py

Round 1 only predicted the 200 development issues. To compare the round-1 and round-2 models on
the fresh test set, the fp16 weights from the round-1 run are loaded here (as float32) and used on
the 150 test texts with the same windowed prediction code as on Kaggle. Writes
data/interim/ner/kaggle37/pred_test_round1.json (character spans only).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from triage.ner.tokcls import TAG_ID, TAGS, predict_spans

ROOT = Path("data/interim/ner")
HF_ID = "answerdotai/ModernBERT-base"


def main() -> None:
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(HF_ID)
    model = AutoModelForTokenClassification.from_pretrained(
        HF_ID, num_labels=len(TAGS), id2label=dict(enumerate(TAGS)), label2id=TAG_ID
    )
    state = torch.load(ROOT / "kaggle37" / "ner-modernbert-fp16.pt", map_location="cpu")
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.eval()
    test = pd.read_parquet(ROOT / "gold2_sample.parquet")
    # sanity check: the CPU run must reproduce the Kaggle predictions on development issues
    dev = pd.read_parquet(ROOT / "gold_sample.parquet").head(5)
    kaggle = json.load(open(ROOT / "kaggle37" / "pred_gold.json", encoding="utf-8"))
    same = sum(
        [tuple(s) for s in predict_spans(model, tok, t, device="cpu")]
        == [tuple(s) for s in kaggle[str(n)]]
        for n, t in zip(dev.issue_number, dev.text, strict=True)
    )
    print(f"CPU reproduces Kaggle predictions on {same} of 5 development issues")
    t0 = time.time()
    out = {
        str(n): predict_spans(model, tok, t, device="cpu")
        for n, t in zip(test.issue_number, test.text, strict=True)
    }
    print(f"predicted {len(out)} test issues in {time.time() - t0:.0f}s")
    json.dump(out, open(ROOT / "kaggle37" / "pred_test_round1.json", "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
