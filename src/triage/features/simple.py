"""Simple numeric features available at issue creation (title, body, author association only).

AGENTS.md rule: features may use only what existed when the issue was created. Nothing here reads
comments, labels, assignees, the close state or a later edit; the columns used are `title`, `body`
and `author_association`.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from triage.data.schemas import ASSOCIATIONS
from triage.eda.metrics import template_used

URL = re.compile(r"https?://\S+")


def simple_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per issue, float32 columns, same order as `df`.

    Lengths are log1p-scaled so a 10,000-character body does not dwarf a 100-character one.
    """
    title = df["title"].fillna("")
    body = df["body"].fillna("")
    out = pd.DataFrame(
        {
            "title_chars": np.log1p(title.str.len()),
            "body_chars": np.log1p(body.str.len()),
            "body_lines": np.log1p(body.str.count("\n") + 1),
            "n_code_blocks": (body.str.count("```") // 2).clip(upper=20),
            "n_urls": body.map(lambda b: len(URL.findall(b))).clip(upper=20),
            "has_form": body.map(template_used).astype(float),
            "title_question": title.str.contains("?", regex=False).astype(float),
            "title_has_digit": title.str.contains(r"\d", regex=True).astype(float),
        },
        index=df.index,
    )
    assoc = df["author_association"].fillna("NONE")
    for a in ASSOCIATIONS:
        out[f"assoc_{a.lower()}"] = (assoc == a).astype(float)
    return out.astype(np.float32)
