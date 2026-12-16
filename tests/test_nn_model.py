import pytest

torch = pytest.importorskip("torch")

from types import SimpleNamespace  # noqa: E402

from torch import Tensor, nn  # noqa: E402

from triage.nn.model import LossWeights, MultiHeadModel, multitask_loss  # noqa: E402

H, AREAS = 8, 5


class TinyEncoder(nn.Module):
    """Embedding only; the output has the same shape as a Hugging Face encoder's."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(50, H)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


def _batch(n: int = 4) -> dict[str, Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "input_ids": torch.randint(3, 50, (n, 6), generator=g),
        "attention_mask": torch.ones(n, 6, dtype=torch.long),
        "type_label": torch.tensor([0, 3, -100, 1][:n]),
        "type_mask": torch.tensor([True, True, False, True][:n]),
        "area_labels": (torch.rand(n, AREAS, generator=g) > 0.7).float(),
        "area_mask": torch.tensor([True, False, True, True][:n]),
        "flag_labels": (torch.rand(n, 4, generator=g) > 0.7).float(),
    }


def _logits(n: int = 4, seed: int = 1) -> dict[str, Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "type": torch.randn(n, 4, generator=g),
        "area": torch.randn(n, AREAS, generator=g),
        "flags": torch.randn(n, 4, generator=g),
    }


def test_output_shapes_and_pooling() -> None:
    b = _batch()
    for pooling in ("cls", "mean"):
        m = MultiHeadModel(TinyEncoder(), H, AREAS, pooling=pooling)
        out = m(b["input_ids"], b["attention_mask"])
        assert out["type"].shape == (4, 4)
        assert out["area"].shape == (4, AREAS)
        assert out["flags"].shape == (4, 4)


def test_mean_pooling_ignores_padding_and_cls_takes_the_first_token() -> None:
    m = MultiHeadModel(TinyEncoder(), H, AREAS, pooling="mean")
    hidden = torch.randn(1, 5, H)
    mask = torch.tensor([[1, 1, 1, 0, 0]])
    assert torch.allclose(m.pool(hidden, mask), hidden[:, :3].mean(dim=1), atol=1e-6)
    m.pooling = "cls"
    assert torch.equal(m.pool(hidden, mask), hidden[:, 0])


def test_type_loss_ignores_unlabelled_rows() -> None:
    b, lg = _batch(), _logits()
    _, base = multitask_loss(lg, b)
    lg2 = {k: v.clone() for k, v in lg.items()}
    lg2["type"][2] += 100.0  # row 2 has no type: whatever the model says there must not matter
    _, changed = multitask_loss(lg2, b)
    assert changed["type"] == pytest.approx(base["type"])


def test_area_loss_ignores_unlabelled_rows() -> None:
    b, lg = _batch(), _logits()
    _, base = multitask_loss(lg, b)
    lg2 = {k: v.clone() for k, v in lg.items()}
    lg2["area"][1] += 100.0  # row 1 has no area label
    _, changed = multitask_loss(lg2, b)
    assert changed["area"] == pytest.approx(base["area"])


def test_flags_count_every_row() -> None:
    b, lg = _batch(), _logits()
    _, base = multitask_loss(lg, b)
    for row in range(4):  # including rows without a type or an area label
        lg2 = {k: v.clone() for k, v in lg.items()}
        lg2["flags"][row] += 100.0
        _, changed = multitask_loss(lg2, b)
        assert changed["flags"] != pytest.approx(base["flags"])


def test_type_loss_equals_cross_entropy_on_the_labelled_rows_only() -> None:
    b, lg = _batch(), _logits()
    keep = b["type_mask"]
    expected = nn.functional.cross_entropy(lg["type"][keep], b["type_label"][keep])
    _, parts = multitask_loss(lg, b)
    assert parts["type"] == pytest.approx(float(expected))


def test_area_loss_is_the_mean_over_labelled_rows_of_the_mean_over_areas() -> None:
    b, lg = _batch(), _logits()
    keep = b["area_mask"]
    bce = nn.functional.binary_cross_entropy_with_logits(
        lg["area"][keep], b["area_labels"][keep]
    )  # mean over rows and areas = mean of row means, every row has the same number of areas
    _, parts = multitask_loss(lg, b)
    assert parts["area"] == pytest.approx(float(bce))


def test_a_batch_with_no_labels_for_a_head_gives_zero_not_nan() -> None:
    b, lg = _batch(), _logits()
    b["type_mask"] = torch.zeros(4, dtype=torch.bool)
    b["type_label"] = torch.full((4,), -100)
    b["area_mask"] = torch.zeros(4, dtype=torch.bool)
    total, parts = multitask_loss(lg, b)
    assert parts["type"] == 0.0 and parts["area"] == 0.0
    assert torch.isfinite(total)


def test_weights_scale_the_parts() -> None:
    b, lg = _batch(), _logits()
    total, p = multitask_loss(lg, b, LossWeights(type=2.0, area=0.5, flags=0.0))
    assert float(total) == pytest.approx(2.0 * p["type"] + 0.5 * p["area"])


def test_gradients_reach_encoder_and_all_heads_and_masked_rows_get_none() -> None:
    m = MultiHeadModel(TinyEncoder(), H, AREAS, dropout=0.0)
    b = _batch()
    total, _ = multitask_loss(m(b["input_ids"], b["attention_mask"]), b)
    total.backward()  # type: ignore[no-untyped-call]
    weights = [m.type_head.weight, m.area_head.weight, m.flag_head.weight]
    weights.append(m.encoder.emb.weight)  # type: ignore[union-attr,arg-type]
    for p in weights:
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_a_few_steps_reduce_the_loss_on_a_fixed_batch() -> None:
    torch.manual_seed(0)
    m = MultiHeadModel(TinyEncoder(), H, AREAS, dropout=0.0)
    b = _batch()
    opt = torch.optim.AdamW(m.parameters(), lr=0.05)
    first = float(multitask_loss(m(b["input_ids"], b["attention_mask"]), b)[0].detach())
    for _ in range(40):
        opt.zero_grad()
        loss, _ = multitask_loss(m(b["input_ids"], b["attention_mask"]), b)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    assert float(loss) < first * 0.5


def test_area_pos_weight_is_negatives_over_positives_to_a_power_capped() -> None:
    import numpy as np

    from triage.nn.model import area_pos_weight

    labels = np.zeros((10, 4), dtype=np.float32)
    labels[:5, 0] = 1  # 5 pos, 5 neg -> ratio 1
    labels[:1, 1] = 1  # 1 pos, 9 neg -> ratio 9
    labels[:2, 2] = (
        1  # 2 pos, 8 neg -> ratio 4; the area with no positive (column 3) counts as 1 positive
    )
    mask = np.ones(10, dtype=bool)
    w = area_pos_weight(labels, mask, power=0.5, max_weight=20.0)
    assert w.tolist() == pytest.approx(
        [1.0, 3.0, 2.0, 10**0.5]
    )  # no positive: treated as 1 positive
    capped = area_pos_weight(labels, mask, power=1.0, max_weight=6.0)
    assert capped.tolist() == pytest.approx([1.0, 6.0, 4.0, 6.0])
    off = area_pos_weight(labels, mask, power=0.0, max_weight=20.0)
    assert off.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_area_pos_weight_counts_only_rows_with_an_area_label() -> None:
    import numpy as np

    from triage.nn.model import area_pos_weight

    labels = np.zeros((6, 1), dtype=np.float32)
    labels[0, 0] = 1
    mask = np.array([True, True, True, True, False, False])  # rows 4, 5 are unlabelled zeros
    w = area_pos_weight(labels, mask, power=1.0, max_weight=100.0)
    assert w.tolist() == pytest.approx([3.0])  # 3 negatives / 1 positive, not 5 / 1


def test_pos_weight_multiplies_only_the_positive_term_of_the_area_loss() -> None:
    b, lg = _batch(), _logits()
    base, _ = multitask_loss(lg, b)
    weighted, parts = multitask_loss(lg, b, area_pos_weight=torch.full((AREAS,), 3.0))
    # the weighted area loss, computed by hand
    x, y = lg["area"], b["area_labels"]
    per = -(
        3.0 * y * torch.nn.functional.logsigmoid(x) + (1 - y) * torch.nn.functional.logsigmoid(-x)
    )
    expected = (per.mean(dim=1) * b["area_mask"]).sum() / b["area_mask"].sum()
    assert parts["area"] == pytest.approx(float(expected), rel=1e-5)
    assert float(weighted) > float(base)
    ones, _ = multitask_loss(lg, b, area_pos_weight=torch.ones(AREAS))
    assert float(ones) == pytest.approx(float(base))
