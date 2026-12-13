"""Pure metric functions for the Phase 0 EDA. The notebook only calls these and plots.

Everything here returns aggregates or per-issue numbers. No function prints or returns issue text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from triage.data.clean import actor_is_bot
from triage.data.mapping import LabelMapping

TEMPLATE_HEADINGS = ("Issue description", "System information", "Steps to reproduce")
FENCE = re.compile(r"```.*?```", re.S)
URL = re.compile(r"https?://\S+")
HEADING = re.compile(r"^#{1,6} .*$", re.M)


# --- label timing and stability (one pass over raw timelines) -------------------------------


def _kind(label: str, mapping: LabelMapping) -> str | None:
    if label in mapping.types:
        return "type"
    if label in mapping.areas:
        return "area"
    if label in mapping.flags:
        return "flag"
    return None


def scan_labels(
    nodes: Iterable[dict[str, Any]], mapping: LabelMapping
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One pass over raw issue nodes.

    Returns (latency, changes):
    - latency: one row per (issue, mapped label) giving the hours from creation until a human
      FIRST applied that label (bot-applied events are ignored; null actors count as human).
    - changes: one row per issue comparing the mapped label sets at the ground-truth cutoff and
      at the end of the timeline, plus how many mapped labels were ever removed.
    """
    lat: list[dict[str, Any]] = []
    chg: list[dict[str, Any]] = []
    for node in nodes:
        created = datetime.fromisoformat(node["createdAt"])
        cutoff = created + timedelta(days=mapping.ground_truth_days)
        events = sorted(
            (
                e
                for e in node["timelineItems"]["nodes"]
                if e["__typename"] in ("LabeledEvent", "UnlabeledEvent")
            ),
            key=lambda e: e["createdAt"],
        )
        state: set[str] = set()
        at_cutoff: set[str] | None = None
        first_seen: dict[str, float] = {}
        removed = 0
        ever_types: set[str] = set()
        for e in events:
            t = datetime.fromisoformat(e["createdAt"])
            if at_cutoff is None and t > cutoff:
                at_cutoff = set(state)
            name = mapping.canonical(e["label"]["name"])
            kind = _kind(name, mapping)
            if kind is None or actor_is_bot(e.get("actor"), mapping):
                continue
            if e["__typename"] == "LabeledEvent":
                state.add(name)
                if name not in first_seen:
                    first_seen[name] = (t - created).total_seconds() / 3600
                if kind == "type":
                    ever_types.add(name)
            else:
                state.discard(name)
                removed += 1
        if at_cutoff is None:
            at_cutoff = set(state)
        for name, hours in first_seen.items():
            lat.append(
                {
                    "issue_number": node["number"],
                    "year": created.year,
                    "label": name,
                    "kind": _kind(name, mapping),
                    "hours": hours,
                }
            )
        groups = {"type": mapping.types, "area": mapping.areas}
        row: dict[str, Any] = {
            "issue_number": node["number"],
            "year": created.year,
            "n_removed": removed,
            "n_types_ever": len(ever_types),
        }
        for g, names in groups.items():
            a = {n for n in at_cutoff if n in names}
            b = {n for n in state if n in names}
            row[f"{g}_any_at_cutoff"] = bool(a)
            row[f"{g}_any_final"] = bool(b)
            row[f"{g}_changed_after_cutoff"] = a != b
        chg.append(row)
    return pd.DataFrame(lat), pd.DataFrame(chg)


def latency_summary(lat: pd.DataFrame, by: str = "kind") -> pd.DataFrame:
    """Median / p90 / p99 hours to first application, plus the share inside the 3-day window."""
    g = lat.groupby(by)["hours"]
    out = g.agg(
        n="size",
        median_h="median",
        p90_h=lambda s: s.quantile(0.9),
        p99_h=lambda s: s.quantile(0.99),
        within_3d=lambda s: (s <= 72).mean(),
    )
    return pd.DataFrame(out.round(3))


def change_summary(chg: pd.DataFrame) -> dict[str, float]:
    """How stable is the trained-on label state? Shares among issues that have a label."""
    t = chg[chg["type_any_at_cutoff"] | chg["type_any_final"]]
    a = chg[chg["area_any_at_cutoff"] | chg["area_any_final"]]
    return {
        "issues_with_type": float(len(t)),
        "type_changed_after_cutoff": float(t["type_changed_after_cutoff"].mean()),
        "type_gained_after_cutoff": float((~t["type_any_at_cutoff"] & t["type_any_final"]).mean()),
        "issues_with_area": float(len(a)),
        "area_changed_after_cutoff": float(a["area_changed_after_cutoff"].mean()),
        "issues_with_more_than_one_type_ever": float((chg["n_types_ever"] > 1).mean()),
        "issues_with_any_removal": float((chg["n_removed"] > 0).mean()),
    }


# --- text ------------------------------------------------------------------------------------


def template_used(body: str) -> bool:
    return all(f"### {h}" in body for h in TEMPLATE_HEADINGS)


def has_code_block(body: str) -> bool:
    return body.count("```") >= 2


def text_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per-issue length and structure features (no text returned)."""
    body = df["body"]
    return pd.DataFrame(
        {
            "issue_number": df["issue_number"],
            "year": df["created_at"].dt.year,
            "title_chars": df["title"].str.len(),
            "body_chars": body.str.len(),
            "body_words": body.map(lambda b: len(b.split())),
            "template": body.map(template_used),
            "code_block": body.map(has_code_block),
            "empty_body": body.str.strip().eq(""),
        }
    )


def prose_for_language(title: str, body: str, limit: int = 600) -> str:
    """Natural-language part only: drop code fences, URLs and markdown headings."""
    text = FENCE.sub(" ", body)
    text = URL.sub(" ", text)
    text = HEADING.sub(" ", text)
    return re.sub(r"\s+", " ", f"{title}. {text}").strip()[:limit]


def _top_language(text: str) -> Any | None:
    from langdetect import detect_langs
    from langdetect.lang_detect_exception import LangDetectException

    try:
        return detect_langs(text)[0]
    except LangDetectException:  # raised on text with no detectable features
        return None


def non_english_share(
    df: pd.DataFrame, sample: int, seed: int = 0, min_letters: int = 80, min_prob: float = 0.9
) -> pd.DataFrame:
    """Share of issues a language detector confidently labels as not English, by year.

    Samples `sample` issues (seeded). Texts with fewer than `min_letters` letters after stripping
    code and links are skipped. Only a confident (>= min_prob) non-English call counts. Detectors
    are weak on short technical text, so treat the result as an estimate, not a measurement.
    """
    from langdetect import DetectorFactory  # lazy: optional `eda` dependency

    DetectorFactory.seed = seed
    rows: list[dict[str, Any]] = []
    sub = df.sample(n=min(sample, len(df)), random_state=seed)
    for year, title, body in zip(sub["created_at"].dt.year, sub["title"], sub["body"], strict=True):
        text = prose_for_language(title, body)
        if sum(c.isalpha() for c in text) < min_letters:
            continue
        top = _top_language(text)
        if top is None:
            continue
        rows.append(
            {
                "year": int(year),
                "lang": top.lang,
                "non_english": top.lang != "en" and top.prob >= min_prob,
            }
        )
    out = pd.DataFrame(rows)
    return out


# --- volume ----------------------------------------------------------------------------------


def daily_counts(df: pd.DataFrame) -> pd.Series:
    d = df["created_at"].dt.floor("D").value_counts().sort_index()
    full = pd.date_range(d.index.min(), d.index.max(), freq="D", tz="UTC")
    return pd.Series(d.reindex(full, fill_value=0), name="issues")


def weekday_share(daily: pd.Series, since: str) -> pd.Series:
    """Share of issues per weekday (Mon=0) since a date."""
    s = daily[daily.index >= pd.Timestamp(since, tz="UTC")]
    by = s.groupby(pd.DatetimeIndex(s.index).day_of_week).sum()
    return by / by.sum()


def weekly_spikes(daily: pd.Series, window: int = 26, z: float = 3.5) -> pd.DataFrame:
    """Weeks whose count is far above the trailing median (robust z-score using MAD)."""
    w = daily.resample("W").sum()
    med = w.shift(1).rolling(window, min_periods=window // 2).median()
    mad = (w.shift(1) - med).abs().rolling(window, min_periods=window // 2).median()
    score = 0.6745 * (w - med) / mad.replace(0, np.nan)
    out = pd.DataFrame({"week_issues": w, "trailing_median": med, "robust_z": score})
    return out[out["robust_z"] >= z]


def release_effect(daily: pd.Series, releases: pd.DataFrame, after_days: int = 7) -> pd.DataFrame:
    """Issues in the `after_days` after each release versus the median 28-day-before week.

    `releases` needs columns tag and published_at (tz-aware). Ratio > 1 means a post-release rise.
    """
    rows = []
    for tag, at in zip(releases["tag"], releases["published_at"], strict=True):
        day = pd.Timestamp(at).floor("D")
        before = daily[(daily.index >= day - pd.Timedelta(days=28)) & (daily.index < day)]
        after = daily[(daily.index >= day) & (daily.index < day + pd.Timedelta(days=after_days))]
        if len(before) < 28 or len(after) < after_days:
            continue
        base = before.rolling(after_days).sum().median()
        rows.append(
            {
                "tag": tag,
                "published": day.date(),
                "issues_after": int(after.sum()),
                "baseline_week": float(base),
                "ratio": float(after.sum() / base) if base else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# --- duplicates ------------------------------------------------------------------------------


def duplicate_pairs(nodes: Iterable[dict[str, Any]]) -> tuple[pd.DataFrame, dict[int, datetime]]:
    """Duplicate pairs from both sides of GitHub's marking, plus every issue's creation time.

    - closed side: the duplicate's ClosedEvent.duplicateOf names its original.
    - marked side: the original's MarkedAsDuplicateEvent names the duplicate (canonical is the
      original; the event sits on the original's timeline).
    Returns one row per (duplicate, original) with flags for the side(s) that recorded it.
    """
    pairs: dict[tuple[int, int], dict[str, bool]] = {}
    created: dict[int, datetime] = {}
    for node in nodes:
        num = node["number"]
        created[num] = datetime.fromisoformat(node["createdAt"])
        for e in node["timelineItems"]["nodes"]:
            if e["__typename"] == "ClosedEvent" and e.get("duplicateOf"):
                key = (num, e["duplicateOf"]["number"])
                pairs.setdefault(key, {"closed_side": False, "marked_side": False})[
                    "closed_side"
                ] = True
            elif e["__typename"] == "MarkedAsDuplicateEvent":
                dup = (e.get("duplicate") or {}).get("number")
                orig = (e.get("canonical") or {}).get("number")
                if dup and orig:
                    pairs.setdefault((dup, orig), {"closed_side": False, "marked_side": False})[
                        "marked_side"
                    ] = True
    rows = [{"duplicate": d, "original": o, **flags} for (d, o), flags in pairs.items()]
    return pd.DataFrame(
        rows, columns=["duplicate", "original", "closed_side", "marked_side"]
    ), created


def pair_stats(pairs: pd.DataFrame, created: dict[int, datetime]) -> dict[str, Any]:
    """Pair counts by side, availability in the dataset, direction and spread over time."""
    both = pairs[pairs["duplicate"].isin(created) & pairs["original"].isin(created)].copy()
    both["dup_created"] = both["duplicate"].map(created)
    both["orig_created"] = both["original"].map(created)
    older = both["orig_created"] < both["dup_created"]
    gap = (both.loc[older, "dup_created"] - both.loc[older, "orig_created"]).dt.days
    per_orig = both["original"].value_counts()
    return {
        "pairs_union": len(pairs),
        "closed_side": int(pairs["closed_side"].sum()),
        "marked_side": int(pairs["marked_side"].sum()),
        "both_sides": int((pairs["closed_side"] & pairs["marked_side"]).sum()),
        "both_issues_in_dataset": len(both),
        "named_original_older": int(older.sum()),
        "named_original_newer": int((~older).sum()),
        "gap_days_median_when_original_older": float(gap.median()) if len(gap) else float("nan"),
        "gap_days_p90_when_original_older": float(gap.quantile(0.9)) if len(gap) else float("nan"),
        "distinct_originals": int(both["original"].nunique()),
        "originals_with_multiple_duplicates": int((per_orig > 1).sum()),
        "max_duplicates_per_original": int(per_orig.max()) if len(per_orig) else 0,
        "by_duplicate_year": {
            int(y): int(c)
            for y, c in both["dup_created"].dt.year.value_counts().sort_index().items()
        },
    }
