"""Validated configuration for the Phase 1 baseline experiment (configs/baseline.yaml)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, model_validator


class WindowConfig(BaseModel):
    """Calendar boundaries. Periods are half-open: [start, end)."""

    train_starts: list[date]
    val_start: date
    val_end: date
    test_start: date
    test_end: date | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.train_starts:
            raise ValueError("train_starts must not be empty")
        if any(s >= self.val_start for s in self.train_starts):
            raise ValueError("every train start must be before val_start")
        if not self.val_start < self.val_end <= self.test_start:
            raise ValueError("need val_start < val_end <= test_start (periods must not overlap)")
        if self.test_end is not None and self.test_end <= self.test_start:
            raise ValueError("test_end must be after test_start")
        return self


class DatasetConfig(BaseModel):
    processed: Path
    mapping: Path
    lock: Path = Path("dvc.lock")


class BaselineConfig(BaseModel):
    experiment: str
    seed: int
    task: Literal["type"]  # area and flags come later
    dataset: DatasetConfig
    window: WindowConfig


def load_config(path: Path) -> BaselineConfig:
    return BaselineConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
