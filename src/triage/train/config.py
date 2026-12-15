"""Validated configuration for the Phase 1 baseline experiment (configs/baseline.yaml)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field, model_validator


class Fold(BaseModel):
    """One validation block, half-open: [val_start, val_end)."""

    val_start: date
    val_end: date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.val_start >= self.val_end:
            raise ValueError("a fold needs val_start < val_end")
        return self


class WindowConfig(BaseModel):
    """Calendar boundaries for expanding-window (rolling-origin) validation plus a final test.

    For each fold the model trains on everything before the fold (from `train_start`, minus the
    purge gap) and is validated on the fold. The test period is touched once, at the very end.
    """

    train_starts: list[date]
    folds: list[Fold]
    test_start: date
    test_end: date | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.train_starts:
            raise ValueError("train_starts must not be empty")
        if not self.folds:
            raise ValueError("folds must not be empty")
        if any(s >= self.folds[0].val_start for s in self.train_starts):
            raise ValueError("every train start must be before the first fold")
        for a, b in zip(self.folds, self.folds[1:], strict=False):
            if b.val_start < a.val_end:
                raise ValueError("folds must be in time order and must not overlap")
        if self.folds[-1].val_end > self.test_start:
            raise ValueError("the last fold must end on or before test_start (no overlap)")
        if self.test_end is not None and self.test_end <= self.test_start:
            raise ValueError("test_end must be after test_start")
        return self


class DatasetConfig(BaseModel):
    processed: Path
    mapping: Path
    lock: Path = Path("dvc.lock")


class EvalConfig(BaseModel):
    n_boot: int = Field(default=1000, ge=100)  # bootstrap resamples for the intervals
    ci_level: float = Field(default=0.95, gt=0.0, lt=1.0)


class BaselineConfig(BaseModel):
    experiment: str
    seed: int
    task: Literal["type"]  # area and flags come later
    models: list[
        Literal["majority", "keywords", "tfidf_lr", "tfidf_lr_balanced", "lgbm", "lgbm_balanced"]
    ]
    evaluation: EvalConfig = EvalConfig()
    dataset: DatasetConfig
    window: WindowConfig


class AreaConfig(BaseModel):
    """Phase 1 area task (configs/area.yaml): multi-label, one model per area, same windows as the
    type task."""

    experiment: str
    seed: int
    task: Literal["area"]
    train_start: date  # one training start; the type task's ablation found 2016 and 2019 tied
    models: list[Literal["majority", "keywords", "lr_balanced"]]
    evaluation: EvalConfig = EvalConfig()
    dataset: DatasetConfig
    window: WindowConfig


class FlagsConfig(BaseModel):
    """Phase 1/2 flag task (configs/flags.yaml): four yes/no flags, same windows as the other
    tasks."""

    experiment: str
    seed: int
    task: Literal["flags"]
    train_start: date
    models: list[Literal["none", "keywords", "lr_balanced"]]
    evaluation: EvalConfig = EvalConfig()
    dataset: DatasetConfig
    window: WindowConfig


def load_flags_config(path: Path) -> FlagsConfig:
    return FlagsConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_area_config(path: Path) -> AreaConfig:
    return AreaConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_config(path: Path) -> BaselineConfig:
    return BaselineConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
