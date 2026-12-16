"""Phase 2 model: a shared encoder with type, area and flags heads, and the masked loss.

The encoder is passed in (any module whose output has `last_hidden_state`), so the same code serves
DistilBERT, DeBERTa and ModernBERT, and tests can use a tiny encoder with no download.
In a notebook: `encoder = AutoModel.from_pretrained(name)`, then
`MultiHeadModel(encoder, hidden_size, n_areas)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 (the usual alias)
from torch import nn

from triage.nn.encode import FLAGS, TYPES

Pooling = Literal["cls", "mean"]


@dataclass(frozen=True)
class LossWeights:
    """How much each head counts in the total loss. Tuned later (experiment E5), 1/1/1 to start."""

    type: float = 1.0
    area: float = 1.0
    flags: float = 1.0


class MultiHeadModel(nn.Module):
    """Shared encoder, one pooled vector per issue, three linear heads on top of it.

    Outputs are raw logits (no softmax or sigmoid): type has 4 (pick one), area has `n_areas`
    and flags has 4 (each an independent yes/no).
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        n_areas: int,
        pooling: Pooling = "cls",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.type_head = nn.Linear(hidden_size, len(TYPES))
        self.area_head = nn.Linear(hidden_size, n_areas)
        self.flag_head = nn.Linear(hidden_size, len(FLAGS))

    def pool(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(batch, tokens, hidden) -> (batch, hidden)."""
        if self.pooling == "cls":
            return hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)  # padding must not enter the average
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = self.dropout(self.pool(hidden, attention_mask))
        return {
            "type": self.type_head(pooled),
            "area": self.area_head(pooled),
            "flags": self.flag_head(pooled),
        }


def area_pos_weight(
    area_labels: np.ndarray, area_mask: np.ndarray, power: float, max_weight: float
) -> torch.Tensor:
    """One weight per area for its positive examples: (negatives / positives) ** power, capped.

    Counted over rows that have an area label only. Rare areas get a bigger weight, so missing one
    costs more. `power` 0 gives all ones (no weighting), 1 is the full inverse frequency (can reach
    the thousands for a rare area, which makes training unstable), 0.5 is the usual compromise. An
    area with no positive example gets `max_weight`; no weight is below 1.
    """
    labelled = area_labels[area_mask] > 0.5
    n = len(labelled)
    pos = labelled.sum(axis=0).astype(np.float64)
    ratio = (n - pos) / np.maximum(pos, 1.0)
    weight = np.clip(ratio**power, 1.0, max_weight)
    return torch.tensor(weight, dtype=torch.float32)


def _mean_over(per_row: torch.Tensor, row_mask: torch.Tensor) -> torch.Tensor:
    """Average `per_row` over the rows where `row_mask` is True; 0 if there are none."""
    n = row_mask.sum()
    total = (per_row * row_mask.to(per_row.dtype)).sum()
    return total / n.clamp(min=1)


def multitask_loss(
    logits: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    weights: LossWeights = LossWeights(),  # noqa: B008 (frozen, safe as a default)
    area_pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Total loss plus the three parts (as floats, for logging).

    - type: cross-entropy (one of 4 classes), only over rows that have a type (`type_mask`).
    - area: binary cross-entropy per area (28 yes/no questions), averaged over the areas of a row,
      then over rows that have an area label (`area_mask`). With `area_pos_weight` (one value per
      area) the "this area is present" term of each area is multiplied by its weight.
    - flags: binary cross-entropy per flag, averaged over all rows (a missing flag is false).

    A batch with no labelled row for a head contributes 0 for it, not NaN.
    """
    # rows labelled -100 (no type) give 0 here (ignore_index); the mask drops them from the mean
    type_row = F.cross_entropy(logits["type"], batch["type_label"], reduction="none")
    loss_type = _mean_over(type_row, batch["type_mask"])

    area_row = F.binary_cross_entropy_with_logits(
        logits["area"], batch["area_labels"], pos_weight=area_pos_weight, reduction="none"
    ).mean(dim=1)
    loss_area = _mean_over(area_row, batch["area_mask"])

    flag_row = F.binary_cross_entropy_with_logits(
        logits["flags"], batch["flag_labels"], reduction="none"
    ).mean(dim=1)
    loss_flags = flag_row.mean()

    total = weights.type * loss_type + weights.area * loss_area + weights.flags * loss_flags
    parts = {
        "type": float(loss_type.detach()),
        "area": float(loss_area.detach()),
        "flags": float(loss_flags.detach()),
    }
    return total, parts
