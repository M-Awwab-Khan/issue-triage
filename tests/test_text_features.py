import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from triage.features.text import TextFeatureConfig, TextFeaturizer

SMALL = TextFeatureConfig(
    word_min_df=1, char_min_df=1, word_max_features=1000, char_max_features=1000
)


def frame(titles: list[str], bodies: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"title": titles, "body": bodies})


def test_vocabulary_comes_from_the_training_rows_only() -> None:
    train = frame(["editor crash"], ["alpha beta"])
    val = frame(["unrelated"], ["gamma delta"])
    f = TextFeaturizer(SMALL).fit(train)
    before = f.n_features
    x = f.transform(val)
    vocab = f._word.vocabulary_
    assert "gamma" not in vocab and "delta" not in vocab and "alpha" in vocab
    assert f.n_features == before  # transforming validation text never grows the vocabulary
    assert x.shape == (1, before)


def test_idf_weights_are_learned_from_training_rows_only() -> None:
    """A term in every training row gets the lowest idf, whatever the validation text looks like."""
    train = frame(["common alpha", "common beta", "common gamma"], ["", "", ""])
    f = TextFeaturizer(TextFeatureConfig(use_char=False, word_min_df=1)).fit(train)
    idf = dict(zip(f._word.get_feature_names_out(), f._word.idf_, strict=True))
    assert idf["common"] < idf["alpha"]
    before = f._word.idf_.copy()
    f.transform(frame(["common"] * 50, [""] * 50))
    assert (f._word.idf_ == before).all()  # transform does not refit


def test_shape_type_and_row_count() -> None:
    train = frame(["alpha beta", "gamma delta", "epsilon zeta"], ["xx", "yy", "zz"])
    f = TextFeaturizer(SMALL).fit(train)
    x = f.transform(frame(["alpha", "gamma delta"], ["xx", ""]))
    assert sp.issparse(x) and x.shape == (2, f.n_features) and x.dtype == np.float32


def test_transform_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        TextFeaturizer(SMALL).transform(frame(["a"], ["b"]))


def test_title_words_are_features_and_long_bodies_are_truncated() -> None:
    cfg = TextFeatureConfig(word_min_df=1, use_char=False, word_body_chars=20, word_ngrams=(1, 1))
    df = frame(["titleonly"], ["x" * 10 + " early " + "y" * 50 + " lateword"])
    vocab = TextFeaturizer(cfg).fit(df)._word.vocabulary_
    assert "titleonly" in vocab and "early" in vocab
    assert "lateword" not in vocab  # beyond the 20-character body limit


def test_character_view_adds_features_and_can_be_turned_off() -> None:
    df = frame(["editor crashes"], ["when opening a scene"])
    both = TextFeaturizer(SMALL).fit(df)
    word_only = TextFeaturizer(TextFeatureConfig(word_min_df=1, use_char=False)).fit(df)
    assert both.n_features > word_only.n_features


def test_word_only_rows_are_unit_length_and_fits_are_deterministic() -> None:
    df = frame(["editor crashes", "feature request"], ["opening a scene", "add a thing"])
    cfg = TextFeatureConfig(word_min_df=1, use_char=False)
    a = TextFeaturizer(cfg).fit(df).transform(df)
    b = TextFeaturizer(cfg).fit(df).transform(df)
    norms = np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel())
    assert norms == pytest.approx([1.0, 1.0])
    assert (a != b).nnz == 0


def test_missing_text_is_treated_as_empty() -> None:
    df = pd.DataFrame({"title": [None, "crash"], "body": [None, None]})
    f = TextFeaturizer(SMALL).fit(df)
    assert f.transform(df).shape[0] == 2


def test_params_are_exposed_for_logging() -> None:
    p = TextFeaturizer(SMALL).params()
    assert p["text.word_min_df"] == 1 and p["text.use_char"] is True


def test_fit_transform_equals_fit_then_transform() -> None:
    """The one-pass path used by the runner must give exactly the same features."""
    df = frame(
        ["editor crashes", "feature request", "docs typo"],
        ["opening a scene", "add a thing", "oops"],
    )
    a = TextFeaturizer(SMALL).fit_transform(df)
    f = TextFeaturizer(SMALL).fit(df)
    b = f.transform(df)
    assert a.shape == b.shape and (a != b).nnz == 0


def test_fit_transform_marks_the_featurizer_as_fitted() -> None:
    f = TextFeaturizer(SMALL)
    f.fit_transform(frame(["editor crashes"], ["opening a scene"]))
    f.transform(frame(["unseen words"], ["here"]))  # must not raise
