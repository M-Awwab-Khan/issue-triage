"""Fitted baselines: TF-IDF + logistic regression, and LightGBM on TF-IDF + simple features.

Both read the TF-IDF matrix `X` that the runner builds from the training rows (so the vocabulary
never sees validation text). Class imbalance is handled with `class_weight`:
- None: every issue counts the same, so the loss is dominated by bug (about 86% of issues);
- "balanced": each class is weighted by n_samples / (n_classes * n_in_class), so a documentation
  issue (about 2% of the data) counts roughly 40x a bug issue. It usually raises minority recall at
  some cost to precision (and accuracy); whether that is a good trade is what the comparison tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from triage.features.simple import simple_features
from triage.features.text import TextFeatureConfig


def _require(X: sp.csr_matrix | None) -> sp.csr_matrix:
    if X is None:
        raise ValueError("this model needs the TF-IDF matrix X from the runner")
    return X


class TfidfLogReg:
    """Multinomial logistic regression on word + character TF-IDF."""

    text_features: TextFeatureConfig | None

    def __init__(
        self,
        *,
        class_weight: str | None = None,
        C: float = 10.0,
        max_iter: int = 300,
        seed: int = 42,
        text_features: TextFeatureConfig | None = None,
    ) -> None:
        self.class_weight = class_weight
        self.C = C
        self.max_iter = max_iter
        self.seed = seed
        self.text_features = text_features or TextFeatureConfig()
        self.name = "tfidf_lr_balanced" if class_weight == "balanced" else "tfidf_lr"
        self._model: LogisticRegression | None = None

    def params(self) -> dict[str, Any]:
        return {
            "class_weight": self.class_weight,
            "C": self.C,
            "alpha": 1.0 / self.C,
            "max_iter": self.max_iter,
            "solver": "lbfgs",
            "blas_threads": 1,
        }

    def fit(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> TfidfLogReg:
        # scikit-learn 1.10 renamed the penalty strength: alpha = 1 / C gives identical results
        model = LogisticRegression(
            alpha=1.0 / self.C,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            random_state=self.seed,
        )
        # One BLAS thread: with several, the order in which floating-point sums are added depends
        # on thread scheduling, the optimizer stops at slightly different points, and about 0.3% of
        # predictions flip (about 0.003 macro-F1) between otherwise identical runs. Fits are
        # bit-identical for a fixed thread count, so pin it. Costs about 15% more fit time.
        with threadpool_limits(limits=1):
            model.fit(_require(X), df["type"].to_numpy())
        self._model = model
        return self

    def predict(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("call fit before predict")
        return np.asarray(self._model.predict(_require(X)), dtype=object)

    @property
    def n_iter(self) -> int:
        return int(self._model.n_iter_[0]) if self._model is not None else 0


class LightGBMModel:
    """Gradient-boosted trees on a reduced word TF-IDF plus the simple creation-time features.

    The defaults are time-boxed (150 trees, learning rate 0.2, 20% of columns per tree) so one fit
    takes about a minute and a half; they were NOT tuned on validation.
    """

    text_features: TextFeatureConfig | None

    def __init__(
        self,
        *,
        class_weight: str | None = None,
        n_estimators: int = 150,
        learning_rate: float = 0.2,
        num_leaves: int = 31,
        colsample_bytree: float = 0.2,
        seed: int = 42,
        text_features: TextFeatureConfig | None = None,
    ) -> None:
        self.class_weight = class_weight
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.colsample_bytree = colsample_bytree
        self.seed = seed
        # trees on 250k sparse columns are slow and overfit; use a much smaller word-only view
        self.text_features = text_features or TextFeatureConfig(
            word_min_df=5, word_max_features=20_000, use_char=False
        )
        self.name = "lgbm_balanced" if class_weight == "balanced" else "lgbm"
        self._model: LGBMClassifier | None = None

    def params(self) -> dict[str, Any]:
        return {
            "class_weight": self.class_weight,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "colsample_bytree": self.colsample_bytree,
        }

    def _matrix(self, df: pd.DataFrame, X: sp.csr_matrix | None) -> sp.csr_matrix:
        dense = sp.csr_matrix(simple_features(df).to_numpy())
        return sp.hstack([_require(X), dense]).tocsr()

    def fit(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> LightGBMModel:
        self._model = LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            colsample_bytree=self.colsample_bytree,
            class_weight=self.class_weight,
            random_state=self.seed,
            verbose=-1,
        ).fit(self._matrix(df, X), df["type"].to_numpy())
        return self

    def predict(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("call fit before predict")
        return np.asarray(self._model.predict(self._matrix(df, X)), dtype=object)
