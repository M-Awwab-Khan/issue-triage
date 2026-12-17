import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from nn_toy import AREAS, TinyEncoder  # noqa: E402

from triage.nn import export  # noqa: E402
from triage.nn.model import MultiHeadModel  # noqa: E402


def _model() -> MultiHeadModel:
    torch.manual_seed(0)
    return MultiHeadModel(TinyEncoder(), 16, len(AREAS), pooling="mean", dropout=0.0).eval()


def test_pad_batch_pads_right_and_marks_real_tokens() -> None:
    ids, mask = export.pad_batch([np.array([5, 6, 7]), np.array([9])], pad_id=0)
    assert ids.tolist() == [[5, 6, 7], [9, 0, 0]] and mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_onnx_logits_match_torch_for_other_batch_sizes_and_lengths(tmp_path) -> None:  # type: ignore[no-untyped-def]
    model = _model()
    path = export.export_onnx(model, tmp_path / "m.onnx")
    scorer = export.OnnxScorer(path, threads=1)
    rng = np.random.default_rng(0)
    for batch, length in ((1, 5), (3, 17), (2, 40)):  # none of these is the export's example shape
        ids = rng.integers(5, 200, (batch, length))
        mask = np.ones_like(ids)
        mask[-1, length // 2 :] = 0
        with torch.no_grad():
            ref = model(torch.tensor(ids), torch.tensor(mask))
        got = scorer(ids, mask)
        for key in export.OUTPUTS:
            assert np.abs(got[key] - ref[key].numpy()).max() < 1e-4, (key, batch, length)


def test_int8_file_is_smaller_and_runs(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = export.export_onnx(_model(), tmp_path / "m.onnx")
    small = export.quantize_int8(path, tmp_path / "m8.onnx")
    assert small.stat().st_size < path.stat().st_size
    out = export.OnnxScorer(small, threads=1)(np.array([[5, 6, 7]]), np.array([[1, 1, 1]]))
    assert out["area"].shape == (1, len(AREAS)) and np.isfinite(out["area"]).all()
