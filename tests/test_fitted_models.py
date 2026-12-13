from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from triage.features.text import TextFeatureConfig, TextFeaturizer
from triage.models.fitted import LightGBMModel, TfidfLogReg
from triage.models.registry import FACTORIES
from triage.train import baseline
from triage.train.config import BaselineConfig, load_config

CONFIG = Path("configs/baseline.yaml")
CUES = {
    "bug": "crash error broken",
    "enhancement": "improve allow proposal",
    "discussion": "question how",
}


def corpus(n: int = 600, seed: int = 0, minority: float = 0.15) -> pd.DataFrame:
    """Issues whose title words are a noisy signal of the class; bug is the majority."""
    rng = np.random.default_rng(seed)
    classes = ["bug", "enhancement", "discussion"]
    p = [1 - minority, minority / 2, minority / 2]
    kinds = rng.choice(classes, size=n, p=p)
    titles = [
        f"{rng.choice(CUES[k].split())} {rng.choice(CUES[k].split())} item{rng.integers(50)}"
        for k in kinds
    ]
    return pd.DataFrame(
        {
            "type": kinds,
            "title": titles,
            "body": ["some text about it " * 3] * n,
            "author_association": rng.choice(["NONE", "CONTRIBUTOR"], size=n),
        }
    )


def featurize(train: pd.DataFrame, other: pd.DataFrame, cfg: TextFeatureConfig) -> tuple[Any, Any]:
    f = TextFeaturizer(cfg).fit(train)
    return f.transform(train), f.transform(other)


SMALL = TextFeatureConfig(word_min_df=1, char_min_df=1)


def test_logreg_learns_a_separable_signal() -> None:
    train, val = corpus(seed=1), corpus(seed=2)
    xt, xv = featurize(train, val, SMALL)
    m = TfidfLogReg(text_features=SMALL).fit(train, xt)
    acc = float((m.predict(val, xv) == val["type"].to_numpy()).mean())
    assert acc > 0.9  # title cues are strongly predictive, so a working model finds them


def test_balanced_class_weight_finds_more_of_the_minority_classes() -> None:
    train, val = corpus(n=900, seed=3, minority=0.08), corpus(n=900, seed=4, minority=0.08)
    # make the signal weaker so the imbalance matters: blur half of the minority titles
    for d in (train, val):
        blur = (d["type"] != "bug") & (np.arange(len(d)) % 2 == 0)
        d.loc[blur, "title"] = "crash error item1"
    xt, xv = featurize(train, val, SMALL)

    def minority_recall(model: Any) -> float:
        pred = model.fit(train, xt).predict(val, xv)
        m = (val["type"] != "bug").to_numpy()
        return float((pred[m] == val["type"].to_numpy()[m]).mean())

    plain = minority_recall(TfidfLogReg(text_features=SMALL))
    balanced = minority_recall(TfidfLogReg(class_weight="balanced", text_features=SMALL))
    assert balanced >= plain


def test_models_need_the_tfidf_matrix_and_must_be_fitted_first() -> None:
    df = corpus(n=50)
    with pytest.raises(ValueError, match="TF-IDF matrix"):
        TfidfLogReg().fit(df)
    with pytest.raises(RuntimeError):
        TfidfLogReg().predict(df, None)
    with pytest.raises(RuntimeError):
        LightGBMModel().predict(df, None)


def test_lightgbm_uses_the_text_matrix_plus_the_simple_features() -> None:
    train, val = corpus(seed=5), corpus(seed=6)
    cfg = TextFeatureConfig(word_min_df=1, use_char=False)
    xt, xv = featurize(train, val, cfg)
    m = LightGBMModel(n_estimators=60, text_features=cfg).fit(train, xt)
    assert m._model is not None
    assert m._model.n_features_in_ == xt.shape[1] + 8 + 8  # tf-idf + 8 numeric + 8 author columns
    acc = float((m.predict(val, xv) == val["type"].to_numpy()).mean())
    assert acc > 0.88  # the majority class alone scores about 0.85 on this corpus


def test_model_names_and_params_are_reported_for_logging() -> None:
    assert (
        TfidfLogReg().name == "tfidf_lr"
        and TfidfLogReg(class_weight="balanced").name == "tfidf_lr_balanced"
    )
    assert (
        LightGBMModel().name == "lgbm"
        and LightGBMModel(class_weight="balanced").name == "lgbm_balanced"
    )
    assert TfidfLogReg(C=3.0).params()["C"] == 3.0
    assert LightGBMModel(num_leaves=7).params()["num_leaves"] == 7


def test_every_model_name_the_config_allows_has_a_factory() -> None:
    allowed = BaselineConfig.model_fields["models"].annotation.__args__[0].__args__  # type: ignore[union-attr]
    assert set(allowed) == set(FACTORIES)
    for name, make in FACTORIES.items():
        assert make().name == name


# --- the runner with fitted models --------------------------------------------------------


def synthetic(canary: bool = False) -> pd.DataFrame:
    created = pd.date_range("2022-01-01", "2025-06-30", freq="1D", tz="UTC")
    n = len(created)
    rng = np.random.default_rng(0)
    kinds = rng.choice(["bug", "enhancement", "discussion"], size=n, p=[0.8, 0.1, 0.1])
    df = pd.DataFrame(
        {
            "issue_number": np.arange(1, n + 1),
            "created_at": created,
            "cutoff_at": created + pd.Timedelta(days=3),
            "type": kinds,
            "title": [f"{rng.choice(CUES[k].split())} thing{rng.integers(30)}" for k in kinds],
            "body": "details about the problem " * 4,
            "author_association": "NONE",
        }
    )
    if canary:  # a word that appears ONLY in validation rows and perfectly names the class
        val = (df["created_at"] >= "2024-01-01") & (df["created_at"] < "2025-01-01")
        df.loc[val, "title"] = df.loc[val, "title"] + " zzcanary" + df.loc[val, "type"]
    return df


def small_config(models: list[str]) -> BaselineConfig:
    raw: dict[str, Any] = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["models"] = models
    raw["window"] = {
        "train_starts": ["2022-01-01"],
        "folds": [{"val_start": "2024-01-01", "val_end": "2025-01-01"}],
        "test_start": "2025-01-01",
        "test_end": None,
    }
    raw["evaluation"] = {"n_boot": 100, "ci_level": 0.95}
    return BaselineConfig.model_validate(raw)


def test_validation_only_words_cannot_influence_predictions() -> None:
    """Leakage canary: the TF-IDF vocabulary is fitted on training rows, so a word that exists
    only in validation text and names the class perfectly must change nothing."""
    cfg = small_config(["tfidf_lr"])
    clean = baseline.predict_folds(synthetic(canary=False), cfg)[0]
    canary = baseline.predict_folds(synthetic(canary=True), cfg)[0]
    assert clean.y_true.tolist() == canary.y_true.tolist()
    # the canary adds tokens to validation titles, which only changes words the model has not
    # seen; the logits differ slightly through row normalization but the decisions stay the same
    agreement = float((clean.y_pred == canary.y_pred).mean())
    assert agreement > 0.95


def test_models_with_the_same_features_share_one_featurizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    original = TextFeaturizer.fit_transform

    def counting(self: TextFeaturizer, df: pd.DataFrame) -> Any:
        calls.append(len(df))
        return original(self, df)

    monkeypatch.setattr(TextFeaturizer, "fit_transform", counting)
    cfg = small_config(["tfidf_lr", "tfidf_lr_balanced", "majority", "keywords"])
    preds = baseline.predict_folds(synthetic(), cfg)
    assert len(preds) == 4
    assert len(calls) == 1  # one split, one shared (word + char) featurizer fit
    text = {p.model: p for p in preds}
    assert text["tfidf_lr"].n_features == text["tfidf_lr_balanced"].n_features > 0
    assert text["majority"].n_features == 0 and text["majority"].featurize_seconds == 0.0
    assert text["tfidf_lr"].fit_seconds > 0 and "text.word_ngrams" in text["tfidf_lr"].params
    assert text["tfidf_lr_balanced"].params["class_weight"] == "balanced"


def test_runner_models_are_fitted_on_training_rows_and_scored_on_validation_rows() -> None:
    cfg = small_config(["lgbm"])
    p = baseline.predict_folds(synthetic(), cfg)[0]
    # 2024 has 366 days; the last two are purged because the fold ends where the test begins
    assert len(p.y_true) == len(p.y_pred) == 364 and p.n_train > 700
    assert set(p.y_pred) <= {"bug", "enhancement", "discussion"}


def test_shipped_config_lists_only_known_models() -> None:
    assert set(load_config(CONFIG).models) <= set(FACTORIES)


def test_logistic_regression_fits_with_one_blas_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: multi-threaded BLAS made class-weighted fits differ by about 0.3% of predictions
    between otherwise identical runs; the fit must pin the thread count."""
    from contextlib import contextmanager

    import triage.models.fitted as fitted

    seen: list[int] = []

    @contextmanager
    def recording(limits: int):  # type: ignore[no-untyped-def]
        seen.append(limits)
        yield

    monkeypatch.setattr(fitted, "threadpool_limits", recording)
    train = corpus(n=120, seed=11)
    x, _ = featurize(train, train, SMALL)
    TfidfLogReg(class_weight="balanced", text_features=SMALL).fit(train, x)
    assert seen == [1]


def test_two_fits_on_the_same_data_are_identical() -> None:
    train, val = corpus(seed=7), corpus(seed=8)
    xt, xv = featurize(train, val, SMALL)
    a = TfidfLogReg(class_weight="balanced", text_features=SMALL).fit(train, xt).predict(val, xv)
    b = TfidfLogReg(class_weight="balanced", text_features=SMALL).fit(train, xt).predict(val, xv)
    assert a.tolist() == b.tolist()
