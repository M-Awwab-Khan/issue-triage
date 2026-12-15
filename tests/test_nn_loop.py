from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from nn_stub import TOK  # noqa: E402
from torch import Tensor, nn  # noqa: E402

from triage.nn import loop  # noqa: E402
from triage.nn.config import load_nn_config  # noqa: E402
from triage.nn.encode import FLAGS, EncodedSet, encode_frame  # noqa: E402
from triage.nn.loop import (  # noqa: E402
    EarlyStopper,
    TrainSettings,
    area_prediction,
    fit,
    linear_warmup_decay,
    make_optimizer,
    predict,
    score,
    selection_value,
)
from triage.nn.model import LossWeights, MultiHeadModel  # noqa: E402

AREAS = ["topic:core", "topic:editor"]
H = 16
CPU = torch.device("cpu")


class TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(300, H)
        self.norm = nn.LayerNorm(H)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=self.norm(self.emb(input_ids)))


def _model(pooling: str = "mean") -> MultiHeadModel:
    torch.manual_seed(0)
    return MultiHeadModel(TinyEncoder(), H, len(AREAS), pooling=pooling, dropout=0.0)  # type: ignore[arg-type]


def _data(n: int = 48, seed: int = 0) -> EncodedSet:
    """A learnable toy task: the first letter of the title decides type, area and the crash flag."""
    rng = np.random.default_rng(seed)
    letter = rng.choice(["a", "b"], size=n)
    start = pd.Timestamp("2024-01-01", tz="UTC")
    df = pd.DataFrame(
        {
            "issue_number": np.arange(n),
            "created_at": start + pd.to_timedelta(np.arange(n) * 3, "D"),
            "title": [c * 3 for c in letter],
            "body": [c * 12 for c in letter],
            "type": [("bug" if c == "a" else "enhancement") for c in letter],
            "areas": [["topic:core"] if c == "a" else ["topic:editor"] for c in letter],
        }
    )
    df["type"] = df["type"].astype(object)
    df["areas"] = df["areas"].astype(object)
    df.loc[df.index % 7 == 0, "type"] = None  # a few issues with no type label
    df.loc[df.index % 5 == 0, "areas"] = None  # a few with no area label
    for f in FLAGS:
        df[f] = False
    df["flag_crash"] = letter == "a"
    cfg = load_nn_config(Path("configs/nn_data.yaml")).model_copy(
        update={"max_len": 30, "title_max_tokens": 5}
    )
    return encode_frame(df, TOK, cfg, AREAS)  # type: ignore[arg-type]


# --- optimizer and schedule ---------------------------------------------------------------------


def test_optimizer_groups_cover_every_trainable_parameter_once() -> None:
    m: Any = _model()
    opt = make_optimizer(m, TrainSettings())
    seen = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(seen) == len(set(seen))
    assert set(seen) == {id(p) for p in m.parameters() if p.requires_grad}


def test_learning_rates_per_part_and_no_decay_for_bias_and_norm() -> None:
    m: Any = _model()
    s = TrainSettings(lr_encoder=1e-5, lr_head=1e-2, weight_decay=0.1)
    opt = make_optimizer(m, s)
    lr_of = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    wd_of = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    heads = (m.type_head, m.area_head, m.flag_head)
    assert all(lr_of[id(p)] == 1e-5 for p in m.encoder.parameters())
    assert all(lr_of[id(p)] == 1e-2 for h in heads for p in h.parameters())
    assert wd_of[id(m.type_head.weight)] == 0.1 and wd_of[id(m.type_head.bias)] == 0.0
    assert wd_of[id(m.encoder.emb.weight)] == 0.1
    assert wd_of[id(m.encoder.norm.weight)] == 0.0 and wd_of[id(m.encoder.norm.bias)] == 0.0


def test_frozen_parameters_are_not_optimised() -> None:
    m: Any = _model()
    m.encoder.emb.weight.requires_grad_(False)
    opt = make_optimizer(m, TrainSettings())
    assert id(m.encoder.emb.weight) not in {id(p) for g in opt.param_groups for p in g["params"]}


def test_schedule_warms_up_then_decays_to_zero() -> None:
    opt = make_optimizer(_model(), TrainSettings(lr_encoder=1.0, lr_head=1.0))
    sch = linear_warmup_decay(opt, total_steps=100, warmup_steps=10)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert lrs[0] == 0.0
    assert lrs[5] == pytest.approx(0.5)
    assert lrs[10] == pytest.approx(1.0)  # peak right after the warm-up
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:], strict=False))  # then only falls
    assert lrs[-1] == pytest.approx(1.0 / 90.0)  # one step before the end of the decay
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0)


# --- early stopping -----------------------------------------------------------------------------


def test_early_stopper_tracks_best_and_stops_after_patience() -> None:
    st = EarlyStopper(patience=2)
    assert st.update(0.5, 1) and not st.should_stop
    assert st.update(0.6, 2)
    assert not st.update(0.55, 3) and not st.should_stop
    assert not st.update(0.6, 4)  # a tie is not an improvement
    assert st.should_stop
    assert st.best == 0.6 and st.best_epoch == 2
    with pytest.raises(ValueError):
        EarlyStopper(0)


def test_an_improvement_resets_the_patience_counter() -> None:
    st = EarlyStopper(patience=2)
    st.update(0.5, 1)
    st.update(0.4, 2)
    st.update(0.7, 3)
    st.update(0.6, 4)
    assert not st.should_stop


# --- prediction and scoring ---------------------------------------------------------------------


def test_predict_keeps_the_row_order_whatever_the_batch_size() -> None:
    data, m = _data(20), _model()
    a = predict(m, data, 0, CPU, batch_size=3)
    b = predict(m, data, 0, CPU, batch_size=20)
    for k in a:
        assert a[k].shape[0] == 20
        np.testing.assert_allclose(a[k], b[k], atol=1e-5)
    one = predict(m, data.subset(np.arange(20) == 7), 0, CPU)
    np.testing.assert_allclose(a["type"][7], one["type"][0], atol=1e-5)


def test_predict_does_not_change_the_model_and_leaves_eval_mode() -> None:
    data, m = _data(8), _model()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    predict(m, data, 0, CPU)
    assert not m.training
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())


def _perfect_logits(data: EncodedSet) -> dict[str, np.ndarray]:
    type_logits = np.full((len(data), 4), -5.0, dtype=np.float32)
    type_logits[np.arange(len(data)), np.where(data.type_mask, data.type_label, 0)] = 5.0
    return {
        "type": type_logits,
        "area": np.where(data.area_labels > 0.5, 5.0, -5.0).astype(np.float32),
        "flags": np.where(data.flag_labels > 0.5, 5.0, -5.0).astype(np.float32),
    }


def test_perfect_logits_score_one_where_classes_exist() -> None:
    data = _data(60)
    m = score(_perfect_logits(data), data)
    assert m["type_accuracy"] == 1.0
    assert m["area_micro_f1"] == 1.0 and m["area_p_at_1"] == 1.0 and m["area_macro_f1"] == 1.0
    assert m["flags_macro_f1"] == 1.0  # macro over flags that occur (only crash here)


def test_rows_without_a_label_are_not_scored_for_that_head() -> None:
    data = _data(60)
    good = _perfect_logits(data)
    bad = {k: v.copy() for k, v in good.items()}
    bad["type"][~data.type_mask] = np.array([5.0, -5.0, -5.0, -5.0])  # wrong guess, no label
    bad["area"][~data.area_mask] = -5.0
    a, b = score(good, data), score(bad, data)
    assert a["type_macro_f1"] == b["type_macro_f1"]
    assert a["area_macro_f1"] == b["area_macro_f1"]


def test_area_prediction_always_includes_the_top_area() -> None:
    logits = np.array([[-3.0, -1.0, -2.0], [4.0, 3.0, -4.0]])
    pred, top = area_prediction(logits)
    assert top.tolist() == [1, 0]
    assert pred.tolist() == [[False, True, False], [True, True, False]]


def test_selection_value() -> None:
    m = {"area_macro_f1": 0.6, "type_macro_f1": 0.2}
    assert selection_value(m, "area") == 0.6
    assert selection_value(m, "type") == 0.2
    assert selection_value(m, "mean") == pytest.approx(0.4)
    with pytest.raises(ValueError):
        selection_value(m, "flags")


# --- the loop -----------------------------------------------------------------------------------

FAST = TrainSettings(epochs=6, batch_size=8, lr_encoder=1e-2, lr_head=1e-2, patience=6)


def test_fit_learns_the_toy_task_and_the_loss_falls() -> None:
    res = fit(_model(), _data(64, 0), _data(40, 1), 0, FAST, CPU)
    losses = [h["train_loss_total"] for h in res.history]
    assert losses[-1] < losses[0] * 0.5
    best = res.history[res.best_epoch - 1]
    assert best["area_macro_f1"] > 0.9 and best["type_accuracy"] > 0.9
    assert best["type_macro_f1"] == pytest.approx(0.5)  # 2 of the 4 types occur, both perfect


def test_fit_restores_the_best_epoch_not_the_last() -> None:
    val = _data(40, 1)
    m: Any = _model()
    res = fit(m, _data(64, 0), val, 0, FAST, CPU)
    again = predict(m, val, 0, CPU)
    for k in again:
        np.testing.assert_allclose(again[k], res.best_logits[k], atol=1e-5)


def test_fit_stops_early_when_validation_stops_improving(monkeypatch: pytest.MonkeyPatch) -> None:
    values = iter([0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    monkeypatch.setattr(loop, "selection_value", lambda metrics, select_on: next(values))
    s = TrainSettings(epochs=6, batch_size=8, patience=2)
    res = fit(_model(), _data(32, 0), _data(16, 1), 0, s, CPU)
    assert res.stopped_early and len(res.history) == 3 and res.best_epoch == 1


def test_fit_is_deterministic_for_a_seed() -> None:
    a = fit(_model(), _data(32, 0), _data(16, 1), 0, FAST, CPU)
    b = fit(_model(), _data(32, 0), _data(16, 1), 0, FAST, CPU)
    assert [h["train_loss_total"] for h in a.history] == [h["train_loss_total"] for h in b.history]


def test_gradients_are_clipped_with_the_configured_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []
    real = nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):  # type: ignore[no-untyped-def]
        seen.append(max_norm)
        return real(params, max_norm, *a, **k)

    monkeypatch.setattr(nn.utils, "clip_grad_norm_", spy)
    s = TrainSettings(epochs=1, batch_size=8, grad_clip=0.37)
    fit(_model(), _data(16, 0), _data(8, 1), 0, s, CPU)
    assert seen and set(seen) == {0.37}


def test_settings_are_recorded_as_plain_params() -> None:
    p = TrainSettings().as_params()
    assert p["epochs"] == 4 and p["loss_weights"] == {"type": 1.0, "area": 1.0, "flags": 1.0}


def _one_epoch(m: MultiHeadModel, s: TrainSettings, data: EncodedSet) -> dict[str, float]:
    loader = loop.make_loader(data, 0, s.batch_size, shuffle=False)
    opt = make_optimizer(m, s)
    sch = linear_warmup_decay(opt, len(loader), 0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return loop.train_one_epoch(m, loader, opt, sch, s, CPU, scaler)


def test_gradients_are_cleared_before_every_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = torch.optim.AdamW.zero_grad

    def spy(self: Any, *a: Any, **k: Any) -> None:
        calls.append(1)
        real(self, *a, **k)

    monkeypatch.setattr(torch.optim.AdamW, "zero_grad", spy)
    _one_epoch(_model(), TrainSettings(batch_size=8), _data(32, 0))
    assert len(calls) == 4  # 32 rows / 8 per batch


def test_a_training_epoch_puts_the_model_in_train_mode() -> None:
    m: Any = _model()
    m.eval()
    modes: list[bool] = []
    m.register_forward_pre_hook(
        lambda module, args, kwargs: modes.append(module.training), with_kwargs=True
    )
    _one_epoch(m, TrainSettings(batch_size=8), _data(16, 0))
    assert modes and all(modes)


def test_fit_shuffles_the_training_set_but_not_the_validation_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flags: list[bool] = []
    real = loop.make_loader

    def spy(data: EncodedSet, pad_id: int, batch_size: int, *, shuffle: bool, seed: int = 0) -> Any:
        flags.append(shuffle)
        return real(data, pad_id, batch_size, shuffle=shuffle, seed=seed)

    monkeypatch.setattr(loop, "make_loader", spy)
    fit(_model(), _data(16, 0), _data(8, 1), 0, TrainSettings(epochs=1, batch_size=8), CPU)
    assert flags == [True, False]  # the train loader, then the validation loader in predict


def test_the_training_loop_uses_the_configured_loss_weights() -> None:
    data = _data(16, 0)
    only_type = TrainSettings(batch_size=16, loss_weights=LossWeights(1.0, 0.0, 0.0))
    only_area = TrainSettings(batch_size=16, loss_weights=LossWeights(0.0, 1.0, 0.0))
    a = _one_epoch(_model(), only_type, data)
    b = _one_epoch(_model(), only_area, data)
    assert a["total"] == pytest.approx(a["type"])
    assert b["total"] == pytest.approx(b["area"])
