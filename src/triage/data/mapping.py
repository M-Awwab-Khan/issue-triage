"""Versioned label mapping (configs/label_mapping.yaml) loaded into a validated model."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, field_validator

DEFAULT_PATH = Path("configs/label_mapping.yaml")


class LabelMapping(BaseModel):
    version: int
    repo: str
    ground_truth_days: int
    types: list[str]
    flags: list[str]
    areas: list[str]
    renames: dict[str, str] = {}
    bot_logins: list[str] = []

    @field_validator("types", "flags", "areas")
    @classmethod
    def _unique(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("duplicate labels in mapping")
        return v

    def canonical(self, label: str) -> str:
        """Map an old label name to its current one."""
        return self.renames.get(label, label)


def load_mapping(path: Path = DEFAULT_PATH) -> LabelMapping:
    return LabelMapping.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
