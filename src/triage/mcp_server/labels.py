"""Phase 4.8: the Phase 2 multi-head ModernBERT as a local ONNX model, for `predict_labels`.

Input is built with the project's own `encode.build_input` and the output decoded with
`nn.decode`, so serving cannot drift from training and evaluation. The model and tokenizer load on
first use (about 600 MB for fp32), so starting the server and listing tools is instant.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from triage.nn import decode
from triage.nn.config import NNDataConfig, load_nn_config
from triage.nn.encode import FLAGS, TYPES, build_input, clip_chars
from triage.nn.export import OnnxScorer, pad_batch

ROOT = Path(__file__).resolve().parents[3]
TOP_AREAS = 5


def load_areas(path: Path = ROOT / "configs" / "areas.json") -> list[str]:
    return list(json.loads(path.read_text(encoding="utf-8")))


def onnx_path() -> Path:
    """fp32 unless TRIAGE_ONNX=int8 (decisions.md, 4.8 design: fp32 matches the GPU logits)."""
    name = (
        "model_int8.onnx" if os.environ.get("TRIAGE_ONNX", "fp32") == "int8" else "model_fp32.onnx"
    )
    return Path(os.environ.get("TRIAGE_ONNX_DIR", ROOT / "data" / "interim" / "onnx")) / name


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return np.asarray(e / e.sum(axis=-1, keepdims=True))


def describe(out: dict[str, np.ndarray], areas: list[str]) -> dict[str, Any]:
    """One issue's logits as a readable result."""
    area_logits = out["area"][:1]
    prob = decode.sigmoid(area_logits)[0]
    pred, _top = decode.area_prediction(area_logits)
    order = np.argsort(-prob)[:TOP_AREAS]
    type_p = softmax(out["type"][:1])[0]
    flag_p = decode.sigmoid(out["flags"][:1])[0]
    return {
        "areas": [{"label": areas[i], "score": round(float(prob[i]), 4)} for i in order],
        "areas_suggested": [areas[i] for i in range(len(areas)) if pred[0][i]],
        "type": {
            "label": TYPES[int(type_p.argmax())],
            "scores": {t: round(float(type_p[i]), 4) for i, t in enumerate(TYPES)},
        },
        "flags": {
            f.removeprefix("flag_"): {
                "score": round(float(flag_p[i]), 4),
                "on": bool(flag_p[i] >= decode.FLAG_THRESHOLD),
            }
            for i, f in enumerate(FLAGS)
        },
    }


class LabelModel:
    def __init__(self, path: Path | None = None, cfg: NNDataConfig | None = None) -> None:
        self.path = path or onnx_path()
        self.cfg = cfg or load_nn_config(ROOT / "configs" / "nn_data.yaml")
        self.areas = load_areas()
        self.lock = threading.Lock()
        self._scorer: OnnxScorer | None = None
        self._tok: Any = None

    def _load(self) -> OnnxScorer:
        if self._scorer is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.cfg.tokenizer)
            self._scorer = OnnxScorer(self.path)
        return self._scorer

    def logits(self, title: str, body: str) -> dict[str, np.ndarray]:
        with self.lock:
            scorer = self._load()
            tok = self._tok
            t_ids = tok([title], add_special_tokens=False, truncation=False)["input_ids"][0]
            body = clip_chars(body, self.cfg.body_char_limit)
            b_ids = tok([body], add_special_tokens=False, truncation=False)["input_ids"][0]
            ids = build_input(
                t_ids,
                b_ids,
                tok,
                max_len=self.cfg.max_len,
                title_max_tokens=self.cfg.title_max_tokens,
                head_fraction=self.cfg.head_fraction,
            )
            batch, mask = pad_batch([np.asarray(ids)], tok.pad_token_id)
            return scorer(batch, mask)

    def predict(self, title: str, body: str) -> dict[str, Any]:
        return describe(self.logits(title, body), self.areas)
