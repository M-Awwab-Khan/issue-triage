"""TF-IDF text features (word and character n-grams) fitted on the TRAINING rows only.

TF-IDF turns each issue into a sparse vector: one number per word (or character n-gram) in the
vocabulary, high when the term is frequent in this issue and rare across issues. Two views:
- word 1-2-grams catch phrases such as "feature request" or "class reference";
- character 3-5-grams (inside word boundaries) catch spelling variants, identifiers, error codes.

No leakage: the vocabulary and the inverse-document-frequency weights are learned from the training
rows (`fit`), then applied unchanged to validation rows (`transform`). A term that appears only in
validation issues is simply ignored. Fitting on all the data would let validation text shape the
features, a quiet form of leakage.

Cost control: bodies are truncated before vectorizing (word view: first `word_body_chars`
characters, char view: first `char_body_chars`), because character n-grams over very long logs are
slow and add little. The title is always kept in full and put first.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class TextFeatureConfig:
    word_ngrams: tuple[int, int] = (1, 2)
    word_min_df: int = 3
    word_max_features: int = 100_000
    word_body_chars: int = 5000
    use_char: bool = True
    char_ngrams: tuple[int, int] = (3, 5)
    char_min_df: int = 5
    char_max_features: int = 150_000
    char_body_chars: int = 1500


def _texts(df: pd.DataFrame, body_chars: int) -> list[str]:
    title = df["title"].fillna("")
    body = df["body"].fillna("").str.slice(0, body_chars)
    return (title + " \n " + body).tolist()


class TextFeaturizer:
    def __init__(self, config: TextFeatureConfig | None = None) -> None:
        self.config = config or TextFeatureConfig()
        c = self.config
        self._word = TfidfVectorizer(
            ngram_range=c.word_ngrams,
            min_df=c.word_min_df,
            max_features=c.word_max_features,
            sublinear_tf=True,  # 1 + log(tf): a word repeated 50 times is not 50x as informative
            dtype=np.float32,
        )
        self._char = (
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=c.char_ngrams,
                min_df=c.char_min_df,
                max_features=c.char_max_features,
                sublinear_tf=True,
                dtype=np.float32,
            )
            if c.use_char
            else None
        )
        self.fitted_ = False

    def fit(self, df: pd.DataFrame) -> TextFeaturizer:
        self._word.fit(_texts(df, self.config.word_body_chars))
        if self._char is not None:
            self._char.fit(_texts(df, self.config.char_body_chars))
        self.fitted_ = True
        return self

    def fit_transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        """Fit on `df` and return its features in ONE pass over the text (fit then transform would
        tokenize every document twice, which dominated the cost). Same result as fit + transform."""
        parts = [self._word.fit_transform(_texts(df, self.config.word_body_chars))]
        if self._char is not None:
            parts.append(self._char.fit_transform(_texts(df, self.config.char_body_chars)))
        self.fitted_ = True
        return sp.hstack(parts).tocsr()

    def transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        if not self.fitted_:
            raise RuntimeError("call fit before transform")
        parts = [self._word.transform(_texts(df, self.config.word_body_chars))]
        if self._char is not None:
            parts.append(self._char.transform(_texts(df, self.config.char_body_chars)))
        return sp.hstack(parts).tocsr()

    @property
    def n_features(self) -> int:
        n = len(self._word.vocabulary_)
        return n + (len(self._char.vocabulary_) if self._char is not None else 0)

    def params(self) -> dict[str, object]:
        return {f"text.{k}": v for k, v in asdict(self.config).items()}
