from datetime import date
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from nn_toy import AREAS, TinyEncoder, toy_data  # noqa: E402
from torch import nn  # noqa: E402

from triage.nn import runner  # noqa: E402
from triage.nn.loop import TrainSettings, fit_fixed, make_optimizer  # noqa: E402
from triage.nn.model import MultiHeadModel  # noqa: E402

CPU = torch.device("cpu")


def _model() -> MultiHeadModel:
    torch.manual_seed(0)
    return MultiHeadModel(TinyEncoder(), 16, len(AREAS), pooling="mean", dropout=0.0)


# --- arguments ----------------------------------------------------------------------------------


def test_final_mode_needs_an_explicit_confirmation_for_the_test_period() -> None:
    with pytest.raises(SystemExit):
        runner.parse_args(["--mode", "final", "--name", "x"])
    a = runner.parse_args(["--mode", "final", "--name", "x", "--confirm-final"])
    assert a.mode == "final" and runner.kind_of(a) == "final"
    smoke = runner.parse_args(["--mode", "final", "--name", "x", "--smoke"])  # no test period read
    assert runner.kind_of(smoke) == "smoke"


def test_cycle_window_options_only_apply_to_final_mode_and_parse_as_dates() -> None:
    base = ["--name", "x", "--confirm-final"]
    a = runner.parse_args(
        ["--mode", "final", *base, "--test-start", "2026-10-01", "--test-end", "2026-12-06"]
    )
    assert a.test_start == date(2026, 10, 1) and a.test_end == date(2026, 12, 6)
    for bad in (
        ["--mode", "search", "--name", "x", "--test-start", "2026-10-01"],
        ["--mode", "final", *base, "--test-end", "2026-12-06"],
    ):
        with pytest.raises(SystemExit):
            runner.parse_args(bad)
    assert runner.parse_args(["--mode", "final", *base]).test_start is None


def test_search_mode_runs_without_confirmation_and_rejects_bad_lora_rank() -> None:
    assert runner.kind_of(runner.parse_args(["--mode", "search", "--name", "x"])) == "search"
    with pytest.raises(SystemExit):
        runner.parse_args(["--mode", "search", "--name", "x", "--lora-rank", "-1"])


def test_settings_follow_the_arguments_and_lora_gets_a_higher_encoder_rate() -> None:
    full = runner.train_settings(runner.parse_args(["--mode", "search", "--name", "x"]))
    assert full.lr_encoder == 3e-5 and full.epochs == 5 and full.area_weight_power == 0.0
    lora = runner.train_settings(
        runner.parse_args(["--mode", "search", "--name", "x", "--lora-rank", "16", "--seed", "7"])
    )
    assert lora.lr_encoder == 3e-4 and lora.seed == 7
    manual = runner.train_settings(
        runner.parse_args(["--mode", "search", "--name", "x", "--lr-encoder", "1e-4"])
    )
    assert manual.lr_encoder == 1e-4
    smoke = runner.train_settings(runner.parse_args(["--mode", "search", "--name", "x", "--smoke"]))
    assert smoke.epochs == 1


def test_lora_target_modules_are_known_per_family_and_unknown_models_fail_loudly() -> None:
    assert runner.lora_targets("answerdotai/ModernBERT-base") == ["Wqkv", "Wo", "Wi"]
    assert "q_lin" in runner.lora_targets("distilbert/distilbert-base-uncased")
    with pytest.raises(ValueError, match="no LoRA target"):
        runner.lora_targets("someone/unknown-model")


# --- fixed-epoch training ----------------------------------------------------------------------


def test_fit_fixed_runs_exactly_the_epochs_and_never_evaluates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triage.nn.loop as loop

    def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("a fixed-epoch run must not evaluate anything")

    monkeypatch.setattr(loop, "predict", boom)
    monkeypatch.setattr(loop, "score", boom)
    seen: list[int] = []
    s = TrainSettings(epochs=3, batch_size=8, lr_encoder=1e-2, lr_head=1e-2, patience=1)
    history = fit_fixed(_model(), toy_data(32, 0), 0, s, CPU, on_epoch=lambda e, r: seen.append(e))
    assert [int(r["epoch"]) for r in history] == [1, 2, 3] == seen  # patience does not stop it
    assert all("area_macro_f1" not in r for r in history)
    assert history[-1]["train_loss_total"] < history[0]["train_loss_total"]


def test_fit_fixed_keeps_the_last_epoch_and_is_repeatable() -> None:
    s = TrainSettings(epochs=2, batch_size=8, lr_encoder=1e-2, lr_head=1e-2)
    a, b = _model(), _model()
    fit_fixed(a, toy_data(32, 0), 0, s, CPU)
    fit_fixed(b, toy_data(32, 0), 0, s, CPU)
    for (n, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert torch.equal(pa, pb), n  # same seed, same data: same weights
    c = _model()
    fit_fixed(c, toy_data(32, 0), 0, TrainSettings(epochs=2, batch_size=8, seed=1), CPU)
    assert any(
        not torch.equal(p, q)
        for p, q in zip(a.state_dict().values(), c.state_dict().values(), strict=True)
    )


def test_final_metrics_go_into_the_last_epoch_row() -> None:
    history = [{"epoch": 1.0}, {"epoch": 2.0}]
    runner.merge_final_metrics(history, {"area_macro_f1": 0.7})
    assert "area_macro_f1" not in history[0] and history[1]["area_macro_f1"] == 0.7


# --- weights -----------------------------------------------------------------------------------


def test_full_model_saves_every_tensor_in_half_precision(tmp_path: Path) -> None:
    m = _model()
    state = runner.weights_to_save(m)
    assert set(state) == set(m.state_dict())
    assert all(t.dtype == torch.float16 for t in state.values())
    runner.save_weights(tmp_path / "w.pt", m, {"model": "tiny"})
    loaded = torch.load(tmp_path / "w.pt")
    assert loaded["meta"] == {"model": "tiny"} and set(loaded["state"]) == set(state)


def test_a_partly_frozen_model_saves_only_its_trainable_tensors() -> None:
    m = _model()
    for p in m.encoder.parameters():
        p.requires_grad = False
    state = runner.weights_to_save(m)
    assert state and all(not n.startswith("encoder.") for n in state)
    counts = runner.count_params(m)
    assert 0 < counts["trainable_params"] < counts["total_params"]


# --- LoRA on a real (tiny, randomly initialised) Hugging Face encoder -------------------------


def _tiny_distilbert() -> nn.Module:
    transformers = pytest.importorskip("transformers")
    cfg = transformers.DistilBertConfig(
        vocab_size=60, dim=16, n_layers=2, n_heads=2, hidden_dim=32, max_position_embeddings=32
    )
    return transformers.DistilBertModel(cfg)  # type: ignore[no-any-return]


def test_lora_wraps_a_real_encoder_trains_only_adapters_and_heads_and_changes_the_output() -> None:
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model

    base = _tiny_distilbert()
    enc = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, target_modules=runner.lora_targets("distilbert-tiny")),
    )
    model = MultiHeadModel(enc, 16, len(AREAS), pooling="cls", dropout=0.0)
    counts = runner.count_params(model)
    assert counts["trainable_params"] < counts["total_params"] / 2
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any("lora_" in n for n in names) and any(n.startswith("area_head") for n in names)
    assert not any("q_lin.weight" in n and "lora" not in n for n in names)  # base weights frozen

    ids = torch.randint(3, 60, (4, 8))
    mask = torch.ones(4, 8, dtype=torch.long)
    before = model(ids, mask)["area"].detach().clone()
    s = TrainSettings(lr_encoder=3e-2, lr_head=3e-2)
    opt = make_optimizer(model, s)
    loss = model(ids, mask)["area"].square().mean()
    loss.backward()
    opt.step()
    assert not torch.allclose(model(ids, mask)["area"], before)
    saved = runner.weights_to_save(model)
    assert saved and all("lora_" in n or n.split(".")[0].endswith("_head") for n in saved)
