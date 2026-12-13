"""Trivial baselines: the floor every later model must beat, and the numbers it must beat them by.

Both use only what existed at creation (title and body). Neither looks at labels except to fit
the majority class on the TRAINING rows.

1. MajorityClass: always predict the most common training class. Its accuracy equals that class's
   share (about 86% here for "bug") with zero skill, and its macro-F1 is tiny, because three of the
   four classes score 0. This is why accuracy is not the headline metric.
2. KeywordRules: a short, hand-written, first-match-wins list of cue words. It stands for "what a
   person could do in an afternoon without machine learning".

How the rules were made (so nobody can say the baseline was tuned on the test set): the cue words
were chosen by looking at how often each word occurred per class in the FIRST fold's training data
only (issues created 2019-01-01 up to 2023-01-01), then frozen. The rules were not adjusted after
seeing any validation or test result. Words with fewer than 30 occurrences were not used.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
import scipy.sparse as sp

from triage.features.text import TextFeatureConfig


class Classifier(Protocol):
    """What the runner needs from a model.

    `text_features` says which TF-IDF features the model wants (None = it reads the raw title and
    body itself, or nothing). The runner fits that featurizer on the TRAINING rows only and passes
    the resulting sparse matrix `X` for the rows being fitted or predicted.
    """

    name: str
    text_features: TextFeatureConfig | None

    def fit(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> Classifier: ...

    def predict(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> np.ndarray: ...

    def params(self) -> dict[str, Any]: ...


class MajorityClass:
    """Always predicts the most frequent class of the training rows (ties: alphabetical)."""

    name = "majority"
    text_features: TextFeatureConfig | None = None

    def __init__(self) -> None:
        self.label_: str | None = None

    def params(self) -> dict[str, Any]:
        return {}

    def fit(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> MajorityClass:
        if df.empty:
            raise ValueError("cannot fit on an empty training set")
        counts = Counter(df["type"])
        top = max(counts.values())
        self.label_ = sorted(c for c, n in counts.items() if n == top)[0]
        return self

    def predict(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> np.ndarray:
        if self.label_ is None:
            raise RuntimeError("call fit before predict")
        return np.full(len(df), self.label_, dtype=object)


Where = Literal["title", "body", "any"]
# (label, where to look, cue words). Matching is case-insensitive substring search. The FIRST rule
# whose cue appears decides; otherwise the default applies. Order = priority: strong bug cues
# first, because words like "crash" are almost always bugs even when another cue is present.
# Share of issues with the cue that were this class in the fit data, from the word analysis:
#   bug title "crash" 99%, "regression" 98%, "broken" 98%, "freeze" 97%, "exception" 97%;
#   enhancement title "improve" 94%, "allow " 40%, any "would be nice" 45%, "enhancement" 44%,
#   "feature request" 40%, "ability to" 34%, "proposal" 30%;
#   documentation title "documentation" 17%, "docs" 16%;
#   discussion any "discussion" 26%, "how do" 23%, "question" 18%.
Rule = tuple[str, Where, tuple[str, ...]]
RULES: tuple[Rule, ...] = (
    ("bug", "title", ("crash", "regression", "freeze", "exception", "segfault", "broken")),
    ("enhancement", "title", ("improve", "allow ", "feature request", "proposal", "would be nice")),
    ("documentation", "title", ("documentation", "docs")),
    ("discussion", "title", ("question", "discussion", "how do", "how can")),
    ("enhancement", "any", ("would be nice", "feature request", "enhancement", "ability to")),
    ("discussion", "any", ("discussion",)),
)
DEFAULT_LABEL = "bug"  # the base rate: with no cue, the best guess is the majority class


class KeywordRules:
    """Hand-written first-match-wins cue-word rules (see RULES). Nothing is learned."""

    name = "keywords"
    text_features: TextFeatureConfig | None = None

    def __init__(self, rules: tuple[Rule, ...] = RULES, default: str = DEFAULT_LABEL) -> None:
        self.rules = rules
        self.default = default

    def params(self) -> dict[str, Any]:
        return {"n_rules": len(self.rules), "default": self.default}

    def fit(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> KeywordRules:
        return self  # nothing to learn

    def predict_with_rule(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predicted labels and, per issue, the index of the rule that fired (-1 = default)."""
        title = df["title"].fillna("").str.lower()
        body = df["body"].fillna("").str.lower()
        texts = {"title": title, "body": body, "any": title + " \n " + body}
        labels = np.full(len(df), self.default, dtype=object)
        fired = np.full(len(df), -1, dtype=np.int64)
        open_ = np.ones(len(df), dtype=bool)  # not yet claimed by an earlier rule
        for i, (label, where, cues) in enumerate(self.rules):
            hit = np.zeros(len(df), dtype=bool)
            for cue in cues:
                hit |= texts[where].str.contains(cue, regex=False).to_numpy()
            take = hit & open_
            labels[take] = label
            fired[take] = i
            open_ &= ~take
        return labels, fired

    def predict(self, df: pd.DataFrame, X: sp.csr_matrix | None = None) -> np.ndarray:
        return self.predict_with_rule(df)[0]


def make_majority() -> Classifier:
    return MajorityClass()


def make_keywords() -> Classifier:
    return KeywordRules()
