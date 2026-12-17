"""The d1 System One arm, tested against small stand-ins for the model and its remote code.

The real model is 587M parameters and needs transformers >= 5.15; what is checked here is everything
the repository owns: question building, targets, the tensor-returning forward, the training loop,
prediction, and the heads-aware record and replay. The first Kaggle smoke run is the
integration test.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from triage.nn import d1, d1_runner  # noqa: E402
from triage.nn.encode import FLAGS, TYPES, label_set  # noqa: E402
from triage.nn.loop import score  # noqa: E402
from triage.nn.record import build_record, evaluate_predictions, write_run_record  # noqa: E402

AREAS = ["topic.core", "topic.editor", "topic.gui"]
D = 8


@pytest.fixture(autouse=True)
def _file_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay logs into a throw-away folder (the real MLflow server is never touched)."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")


# --- stand-ins for the remote code -----------------------------------------------------------


class StubQuestion:
    def __init__(self, type_: str, options: int) -> None:
        self.type, self.options = type_, options


class StubMod:
    """What `modeling_d1` exposes to us: `as_question`, `encode`, `QTYPES`."""

    QTYPES = {"choice": 0}

    @staticmethod
    def as_question(q: dict[str, Any]) -> StubQuestion:
        return StubQuestion(q["type"], len(q["criteria"]))

    @staticmethod
    def encode(tok: Any, state: Any, q: StubQuestion, length: int, noul: Any, spoken: bool) -> Any:
        text = (state["title"] or "x")[:6]
        ids = [ord(c) % 40 + 1 for c in text]
        start = len(ids)
        ids += [41 + i for i in range(q.options)]  # one marker token per option
        return ids, list(range(start, start + q.options))


class StubEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(100, D)
        self.lin = nn.Linear(D, D)

    def forward(self, h: torch.Tensor, pad: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        mean = (h * pad[:, :, None]).sum(1, keepdim=True) / pad.sum(1)[:, None, None]
        return torch.tanh(self.lin(h + mean))  # option markers see the whole issue


class StubHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scorer = nn.Linear(D, 1)

    def forward(self, text, pad, pos, msk, qtype):  # type: ignore[no-untyped-def]
        g = torch.gather(text, 1, pos[:, :, None].expand(-1, -1, text.size(-1)))
        return self.scorer(g).squeeze(-1).masked_fill(~msk, -1e4)


class StubModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder, self.head = StubEncoder(), StubHead()
        self.config = SimpleNamespace(max_length=100)
        self.tokenizer = None

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")


def toy_frame(n: int = 24) -> pd.DataFrame:
    letter = np.where(np.arange(n) % 2 == 0, "a", "b")
    df = pd.DataFrame(
        {
            "issue_number": np.arange(n),
            "created_at": pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(np.arange(n), "D"),
            "title": [c * 3 for c in letter],
            "body": [c * 40 for c in letter],
            "type": pd.Series(
                [("bug" if c == "a" else "enhancement") for c in letter], dtype=object
            ),
            "areas": pd.Series(
                [["topic.core"] if c == "a" else ["topic.editor", "topic.gui"] for c in letter],
                dtype=object,
            ),
        }
    )
    df.loc[df.index % 7 == 0, "type"] = None  # no type label
    df.loc[df.index % 5 == 0, "areas"] = None  # no area label
    for f in FLAGS:
        df[f] = False
    return df


# --- questions, targets, safety --------------------------------------------------------------


def test_questions_follow_the_order_of_the_areas_and_of_the_types() -> None:
    real = ["topic:core", "topic:editor", "topic:gui"]
    q = d1.build_questions(real)
    assert list(q["area"]["criteria"]) == ["core", "editor", "gui"]
    assert list(q["area"]["criteria"].values()) == real
    assert list(q["type"]["criteria"]) == TYPES
    assert q["area"]["type"] == q["type"]["type"] == "choice"
    with pytest.raises(ValueError, match="not unique"):
        d1.option_names(["topic:core", "core"])


def test_state_cuts_the_body_and_tolerates_missing_text() -> None:
    s = d1.make_state("title", "x" * 5000, limit=3000)
    assert s == {"title": "title", "body": "x" * 3000}
    assert d1.make_state(None, None) == {"title": "", "body": ""}


def test_soft_area_target_spreads_probability_over_true_areas() -> None:
    y = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 0]], dtype=np.float32)
    t = d1.soft_area_target(y)
    assert np.allclose(t[0], [0.5, 0, 0.5]) and np.allclose(t[1], [0, 1, 0]) and t[2].sum() == 0


def test_choice_loss_is_cross_entropy_and_zero_for_an_empty_target() -> None:
    z = torch.tensor([2.0, 0.0, -1.0])
    one_hot = torch.tensor([1.0, 0.0, 0.0])
    assert float(d1.choice_loss(z, one_hot)) == pytest.approx(
        float(-torch.log_softmax(z, 0)[0]), abs=1e-6
    )
    assert float(d1.choice_loss(z, torch.zeros(3))) == 0.0


def test_secrets_in_the_environment_stop_the_model_from_loading() -> None:
    d1.refuse_secrets_in_environment({"PATH": "x"})
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
        d1.refuse_secrets_in_environment({"GITHUB_TOKEN": "ghp_abcdef"})


def test_lora_targets_are_the_text_trunk_and_head_linears_only() -> None:
    m = nn.Module()
    m.encoder = nn.Sequential(nn.Linear(2, 2))  # type: ignore[assignment]
    m.head = nn.Sequential(nn.Linear(2, 2))  # type: ignore[assignment]
    m.vision = nn.Sequential(nn.Linear(2, 2))  # type: ignore[assignment]
    assert d1.lora_target_names(m) == ["encoder.0", "head.0"]


def test_wrap_lora_freezes_the_base_keeps_adapters_in_float32_and_refuses_a_second_wrap() -> None:
    pytest.importorskip("peft")
    model = StubModel()
    model.config.to_dict = lambda: {"model_type": "stub"}  # type: ignore[attr-defined]
    base = model.encoder.lin.weight.detach().clone()
    d1.wrap_lora(model, rank=2, alpha=4, dropout=0.0)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    zs = d1.row_logits(
        model,
        StubMod(),
        d1.make_rows(
            model, StubMod(), d1.make_state("aa", "b"), [d1.build_questions(AREAS)["area"]]
        ),
    )
    zs[0].sum().backward()
    assert any(p.grad is not None for n, p in model.named_parameters() if "lora_" in n)
    assert torch.equal(model.encoder.lin.base_layer.weight, base)  # the base weight is untouched
    with pytest.raises(RuntimeError, match="already has adapters"):
        d1.wrap_lora(model, rank=2, alpha=4)


# --- the forward that returns tensors --------------------------------------------------------


def test_row_logits_has_one_vector_per_row_and_gradients_reach_the_parameters() -> None:
    model, mod = StubModel(), StubMod()
    q = d1.build_questions(AREAS)
    rows = d1.make_rows(model, mod, d1.make_state("aaa", "a" * 10), [q["area"]])
    rows += d1.make_rows(model, mod, d1.make_state("bbb", "b" * 10), [q["type"]])
    zs = d1.row_logits(model, mod, rows)
    assert [tuple(z.shape) for z in zs] == [(3,), (4,)]  # options per question, padding dropped
    sum(z.sum() for z in zs).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.head.parameters())


def test_a_row_does_not_depend_on_what_it_is_batched_with() -> None:
    model, mod = StubModel().eval(), StubMod()
    q = d1.build_questions(AREAS)
    a = d1.make_rows(model, mod, d1.make_state("aaa", "a" * 40), [q["area"]])
    b = d1.make_rows(model, mod, d1.make_state("bbbbbb", "b" * 5), [q["area"]])
    alone = d1.row_logits(model, mod, a)[0]
    together = d1.row_logits(model, mod, a + b)[0]
    assert torch.allclose(alone, together, atol=1e-5)


# --- training and prediction -----------------------------------------------------------------


def test_training_lowers_the_loss_counts_labelled_rows_and_skips_missing_labels() -> None:
    torch.manual_seed(0)
    model, mod, df = StubModel(), StubMod(), toy_frame()
    s = d1.D1Settings(lr=3e-2, micro_batch=2, accum=2, max_train=24, warmup_fraction=0.0)
    first = d1.train(model, mod, df, AREAS, s)
    second = d1.train(model, mod, df, AREAS, d1.D1Settings(**{**s.as_params(), "epochs": 3}))  # type: ignore[arg-type]
    assert second["train_loss_total"] < first["train_loss_total"]
    lab = label_set(df, AREAS)
    assert (
        first["n_area_train"] == lab.area_mask.sum()
        and first["n_type_train"] == lab.type_mask.sum()
    )
    assert first["steps_done"] == first["steps_planned"] and first["stopped_by_time"] == 0.0


def test_training_stops_at_the_time_limit_and_says_so() -> None:
    model, mod = StubModel(), StubMod()
    s = d1.D1Settings(micro_batch=1, accum=1, max_train=24, max_minutes=0.0)
    out = d1.train(model, mod, toy_frame(), AREAS, s)
    assert out["stopped_by_time"] == 1.0 and out["steps_done"] < out["steps_planned"]


def test_training_without_trainable_parameters_fails_loudly() -> None:
    model = StubModel()
    for p in model.parameters():
        p.requires_grad = False
    with pytest.raises(RuntimeError, match="nothing to train"):
        d1.train(model, StubMod(), toy_frame(), AREAS, d1.D1Settings())


def test_predict_gives_log_probabilities_for_area_logits_for_type_and_missing_flags() -> None:
    model, mod, df = StubModel(), StubMod(), toy_frame(10)
    out = d1.predict(model, mod, df, AREAS, batch_issues=3)
    assert out["area"].shape == (10, 3) and out["type"].shape == (10, 4)
    assert np.allclose(np.exp(out["area"]).sum(axis=1), 1.0, atol=1e-5)
    assert np.isnan(out["flags"]).all()
    # one issue at a time gives the same answer as a batch
    solo = d1.predict(model, mod, df.iloc[[4]], AREAS, batch_issues=1)
    assert np.allclose(solo["area"][0], out["area"][4], atol=1e-5)


# --- a record without a flags head -----------------------------------------------------------


def test_no_flags_head_scores_two_heads_and_the_record_replays_without_flag_metrics(
    tmp_path: Path,
) -> None:
    mlflow = pytest.importorskip("mlflow")
    from triage.train.replay import replay

    model, mod, df = StubModel(), StubMod(), toy_frame(30)
    data = label_set(df, AREAS)
    logits = d1.predict(model, mod, df, AREAS)
    scores = score(logits, data, heads=d1.HEADS)
    assert "flags_macro_f1" not in scores and {"area_macro_f1", "type_macro_f1"} <= set(scores)
    record = build_record(
        run_name="d1-toy",
        experiment="issue-triage/test-d1",
        kind="final",
        model_name="stub",
        params={},
        history=[{"epoch": 1.0} | scores],
        best_epoch=1,
        stopped_early=False,
        seed=1,
        areas=AREAS,
        n_train={"type": 1, "area": 1, "flags": 0},
        n_val=len(data),
        split={"train_start": "2016-01-01", "test_start": "2025-01-01"},
        heads=d1.HEADS,
    )
    record["git_dirty"] = "false"
    folder = write_run_record(tmp_path / "rec", record, data, logits)
    preds = pd.read_parquet(folder / "predictions.parquet")
    _, _, flag_ev = evaluate_predictions(preds, AREAS, n_boot=100, heads=d1.HEADS)
    assert flag_ev is None
    out = replay(folder, tracking_uri=(tmp_path / "mlruns").as_uri(), n_boot=100)
    metrics = mlflow.get_run(out["run_id"]).data.metrics
    assert "test_area_macro_f1" in metrics and "test_type_macro_f1" in metrics
    assert not any(k.startswith("test_flags") for k in metrics)


# --- arguments -------------------------------------------------------------------------------


def test_final_needs_confirmation_and_search_only_takes_a_sample() -> None:
    base = ["--method", "lora", "--name", "x"]
    with pytest.raises(SystemExit):
        d1_runner.parse_args(["--mode", "final", *base])
    ok = d1_runner.parse_args(["--mode", "final", *base, "--confirm-final"])
    assert d1_runner.kind_of(ok) == "final"
    with pytest.raises(SystemExit):
        d1_runner.parse_args(["--mode", "final", *base, "--confirm-final", "--max-eval", "100"])
    smoke = d1_runner.parse_args(["--mode", "final", *base, "--smoke"])
    assert d1_runner.kind_of(smoke) == "smoke"
    s = d1_runner.settings_of(smoke)
    assert s.max_train == 16 and s.accum == 1 and s.lora_alpha == 32
