"""Turn a trained run (`weights.pt`) into a CPU serving artifact: ONNX, then int8.

Steps, each checked by `scripts/phase2/export_onnx.py`:
1. `load_model`: rebuild the multi-head model from the saved half-precision weights (float32, CPU).
2. `export_onnx`: trace the model (encoder + three heads) with dynamic batch and sequence length.
3. `quantize_int8`: dynamic int8 quantization of the weights (activations: at run time).
4. `OnnxScorer`: run either file with onnxruntime and get the same logits dict as the training code.

Nothing here reads the test period; the caller chooses the issues.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from triage.nn.model import MultiHeadModel

OUTPUTS = ("type", "area", "flags")


def load_model(weights: Path) -> tuple[MultiHeadModel, dict[str, Any]]:
    """The model saved by `triage.nn.runner.save_weights` (a full fine-tune), float32 on the CPU."""
    from transformers import AutoModel

    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    meta: dict[str, Any] = ckpt["meta"]
    if meta.get("lora_rank"):
        raise ValueError("export expects a full fine-tune; merge LoRA adapters first")
    encoder = AutoModel.from_pretrained(meta["model"], attn_implementation="eager")
    model = MultiHeadModel(
        encoder, encoder.config.hidden_size, len(meta["areas"]), pooling=meta["pooling"]
    )
    state = {k: v.float() if v.is_floating_point() else v for k, v in ckpt["state"].items()}
    missing = model.load_state_dict(state, strict=True)
    if missing.missing_keys or missing.unexpected_keys:
        raise RuntimeError(f"weights do not match the model: {missing}")
    return model.eval(), meta


class _Export(nn.Module):
    """The same computation as `MultiHeadModel.forward`, returning a tuple (ONNX has no dicts)."""

    def __init__(self, model: MultiHeadModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(input_ids, attention_mask)
        return out["type"], out["area"], out["flags"]


def export_onnx(model: MultiHeadModel, path: Path, opset: int = 17) -> Path:
    """Write `path` with inputs (input_ids, attention_mask) and outputs (type, area, flags)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = torch.randint(5, 200, (2, 24))
    mask = torch.ones_like(ids)
    mask[1, 20:] = 0  # one padded row, so the trace sees a real mask
    axes = {"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"}}
    axes |= {name: {0: "batch"} for name in OUTPUTS}
    with torch.no_grad():
        torch.onnx.export(
            _Export(model).eval(),
            (ids, mask),
            str(path),
            input_names=["input_ids", "attention_mask"],
            output_names=list(OUTPUTS),
            dynamic_axes=axes,
            opset_version=opset,
            dynamo=False,
        )
    return path


def quantize_int8(src: Path, dst: Path) -> Path:
    """Dynamic int8 quantization of the weights of every MatMul/Gemm (onnxruntime).

    `per_channel` (one scale per output column) and `reduce_range` (7-bit weights, which avoids
    8-bit saturation on x86 without VNNI) are both needed: without them this model's accuracy
    collapses (area macro-F1 0.05 against 0.67, measured; see docs/results.md).
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        str(src), str(dst), weight_type=QuantType.QInt8, per_channel=True, reduce_range=True
    )
    return dst


class OnnxScorer:
    """An onnxruntime session that returns logits like `triage.nn.loop.predict`."""

    def __init__(self, path: Path, threads: int = 0) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads  # 0 = onnxruntime's default
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> dict[str, np.ndarray]:
        outs = self.session.run(
            list(OUTPUTS),
            {
                "input_ids": input_ids.astype(np.int64),
                "attention_mask": attention_mask.astype(np.int64),
            },
        )
        return dict(zip(OUTPUTS, outs, strict=True))


def pad_batch(rows: list[np.ndarray], pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad token id arrays to the longest one; returns (input_ids, attention_mask)."""
    width = max(len(r) for r in rows)
    ids = np.full((len(rows), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.int64)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = r
        mask[i, : len(r)] = 1
    return ids, mask
