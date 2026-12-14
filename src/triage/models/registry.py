"""Model names (as used in configs/baseline.yaml) to factories. One fresh model per fit."""

from __future__ import annotations

from collections.abc import Callable

from triage.models.baselines import Classifier, make_keywords, make_majority
from triage.models.fitted import LightGBMModel, TfidfLogReg

FACTORIES: dict[str, Callable[[], Classifier]] = {
    "majority": make_majority,
    "keywords": make_keywords,
    "tfidf_lr": lambda: TfidfLogReg(),
    "tfidf_lr_balanced": lambda: TfidfLogReg(class_weight="balanced"),
    "lgbm": lambda: LightGBMModel(),
    "lgbm_balanced": lambda: LightGBMModel(class_weight="balanced"),
}
