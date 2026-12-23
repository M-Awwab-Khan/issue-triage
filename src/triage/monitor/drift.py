"""Phase 8.3: input drift. Counts computed from text at triage time; PSI and KS against a reference.

Only counts leave this module (title length, body length, code blocks, lines, links, template use),
never text. A feature is flagged when its population stability index (PSI) against the reference is
at least `PSI_FLAG`; a window has dataset drift when at least `SHARE_FLAG` of the features are
flagged (rules V1, V2 in docs/decisions.md). PSI bins are the reference's own quantiles, so they are
fixed by the reference and the window is only counted into them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

PSI_FLAG = 0.2
SHARE_FLAG = 0.1  # one flagged feature of ten (of six in 8.3a, share 0.15); see decisions.md 8.3
N_BINS = 10
EPS = 1e-4
MIN_WINDOW = 100  # no verdict on fewer issues (rule V1)
STRUCTURAL = ("title_chars", "body_chars", "code_blocks", "lines", "links", "template")
NUMERIC = (*STRUCTURAL, "type_conf", "area_conf")
CATEGORICAL = ("pred_type", "top_area")
FEATURES = (*NUMERIC, *CATEGORICAL)
CAT_MIN_SHARE = 0.03
TEMPLATE_HEADINGS = ("### Tested versions", "### System information", "### Issue description")
_LINK = re.compile(r"https?://\S+")


def features(title: str, body: str) -> dict[str, float]:
    """The monitored counts for one issue. Pure, so the service can compute them at triage time."""
    return {
        "title_chars": float(len(title)),
        "body_chars": float(len(body)),
        "code_blocks": float(body.count("```") // 2),
        "lines": float(body.count("\n") + 1 if body else 0),
        "links": float(len(_LINK.findall(body))),
        "template": float(all(h in body for h in TEMPLATE_HEADINGS)),
    }


def feature_table(titles: Iterable[str], bodies: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame([features(t, b) for t, b in zip(titles, bodies, strict=True)])


def bin_edges(ref: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Interior bin edges: the reference's deciles, repeated values collapsed (so a count that is
    mostly 0 gets few bins instead of empty ones)."""
    q = np.quantile(np.asarray(ref, dtype=float), np.linspace(0, 1, N_BINS + 1)[1:-1])
    return np.asarray(np.unique(q), dtype=np.float64)


def _shares(x: npt.ArrayLike, edges: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    idx = np.searchsorted(edges, np.asarray(x, dtype=float), side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return np.asarray(np.clip(counts / counts.sum(), EPS, None), dtype=np.float64)


def psi(
    ref: npt.ArrayLike, cur: npt.ArrayLike, edges: npt.NDArray[np.float64] | None = None
) -> float:
    """Population stability index, sum (c - r) ln(c / r) over reference-quantile bins."""
    e = bin_edges(ref) if edges is None else edges
    r, c = _shares(ref, e), _shares(cur, e)
    return float(np.sum((c - r) * np.log(c / r)))


def ks(ref: npt.ArrayLike, cur: npt.ArrayLike) -> float:
    return float(stats.ks_2samp(np.asarray(ref), np.asarray(cur)).statistic)


def build_profile(ref: pd.DataFrame, features: tuple[str, ...] = FEATURES) -> dict[str, object]:
    """What the monitor needs from the reference, aggregates only: bin edges and shares of each
    numeric feature, the categories (at least CAT_MIN_SHARE, the rest pooled) and shares of each
    categorical one."""
    num: dict[str, dict[str, list[float]]] = {}
    cat: dict[str, dict[str, object]] = {}
    for f in features:
        if f in CATEGORICAL:
            share = ref[f].value_counts(normalize=True)
            keep = [str(c) for c, v in share.items() if v >= CAT_MIN_SHARE]
            other = 1.0 - float(share[share.index.isin(keep)].sum())
            cat[f] = {"categories": keep, "shares": [float(share[c]) for c in keep] + [other]}
        else:
            e = bin_edges(ref[f])
            num[f] = {"edges": [float(v) for v in e], "shares": _shares(ref[f], e).tolist()}
    return {"n": len(ref), "numeric": num, "categorical": cat}


def _cat_shares(x: pd.Series, categories: list[str]) -> npt.NDArray[np.float64]:
    code = x.astype(str).map({c: i for i, c in enumerate(categories)}).fillna(len(categories))
    counts = np.bincount(code.to_numpy(dtype=int), minlength=len(categories) + 1).astype(float)
    return np.asarray(np.clip(counts / counts.sum(), EPS, None), dtype=np.float64)


def compare_profile(profile: dict[str, object], cur: pd.DataFrame) -> dict[str, object]:
    """Per-feature PSI of a window against the profile, the flagged features, the verdict."""
    per: dict[str, float] = {}
    num: dict[str, dict[str, list[float]]] = profile["numeric"]  # type: ignore[assignment]
    cat: dict[str, dict[str, list[float]]] = profile["categorical"]  # type: ignore[assignment]
    for f, d in num.items():
        r = np.clip(np.asarray(d["shares"]), EPS, None)
        c = _shares(cur[f], np.asarray(d["edges"]))
        per[f] = float(np.sum((c - r) * np.log(c / r)))
    for f, d in cat.items():
        r = np.clip(np.asarray(d["shares"]), EPS, None)
        c = _cat_shares(cur[f], list(d["categories"]))  # type: ignore[arg-type]
        per[f] = float(np.sum((c - r) * np.log(c / r)))
    flagged = [f for f, v in per.items() if v >= PSI_FLAG]
    share = len(flagged) / len(per)
    return {
        "n": len(cur), "psi": per, "flagged": flagged, "share": share,
        "dataset_drift": len(cur) >= MIN_WINDOW and share >= SHARE_FLAG,
    }  # fmt: skip


def compare(
    ref: pd.DataFrame, cur: pd.DataFrame, features: tuple[str, ...] = FEATURES
) -> dict[str, object]:
    """`compare_profile` with the profile built from `ref` (offline tests and history)."""
    return compare_profile(build_profile(ref, features), cur)
