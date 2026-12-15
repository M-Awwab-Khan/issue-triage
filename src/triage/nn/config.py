"""Validated settings for the Phase 2 data module (configs/nn_data.yaml)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from triage.train.config import DatasetConfig, WindowConfig


class NNDataConfig(BaseModel):
    seed: int
    tokenizer: str
    max_len: int = Field(default=512, ge=32)
    title_max_tokens: int = Field(default=64, ge=1)
    head_fraction: float = Field(default=0.75, gt=0.0, le=1.0)
    body_char_limit: int = Field(default=6000, ge=100)
    train_start: date
    search_fold: date
    check_fold: date
    dataset: DatasetConfig
    window: WindowConfig

    @model_validator(mode="after")
    def _folds_exist(self) -> NNDataConfig:
        starts = {f.val_start for f in self.window.folds}
        for name in ("search_fold", "check_fold"):
            if getattr(self, name) not in starts:
                raise ValueError(f"{name} must be the val_start of one of the window folds")
        if self.check_fold >= self.search_fold:
            raise ValueError("check_fold must be earlier than search_fold")
        if self.title_max_tokens >= self.max_len - 8:
            raise ValueError("title_max_tokens leaves no room for the body")
        return self


def load_nn_config(path: Path) -> NNDataConfig:
    return NNDataConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
