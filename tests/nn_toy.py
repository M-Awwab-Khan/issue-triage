"""A tiny encoder and a learnable toy dataset, shared by the Phase 2 loop and run-record tests."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from nn_stub import TOK
from torch import Tensor, nn

from triage.nn.config import load_nn_config
from triage.nn.encode import FLAGS, EncodedSet, encode_frame

# no colon in the names: MLflow's file store (used by the replay tests) rejects it in metric names;
# the real server accepts it (the Phase 1 area runs log val_f1_topic:core)
AREAS = ["topic.core", "topic.editor"]
H = 16


class TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(300, H)
        self.norm = nn.LayerNorm(H)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=self.norm(self.emb(input_ids)))


def toy_data(n: int = 48, seed: int = 0) -> EncodedSet:
    """A learnable toy task: the first letter of the title decides type, area and the crash flag."""
    rng = np.random.default_rng(seed)
    letter = rng.choice(["a", "b"], size=n)
    start = pd.Timestamp("2024-01-01", tz="UTC")
    df = pd.DataFrame(
        {
            "issue_number": np.arange(n),
            "created_at": start + pd.to_timedelta(np.arange(n) * 3, "D"),
            "title": [c * 3 for c in letter],
            "body": [c * 12 for c in letter],
            "type": [("bug" if c == "a" else "enhancement") for c in letter],
            "areas": [["topic.core"] if c == "a" else ["topic.editor"] for c in letter],
        }
    )
    df["type"] = df["type"].astype(object)
    df["areas"] = df["areas"].astype(object)
    df.loc[df.index % 7 == 0, "type"] = None  # a few issues with no type label
    df.loc[df.index % 5 == 0, "areas"] = None  # a few with no area label
    for f in FLAGS:
        df[f] = False
    df["flag_crash"] = letter == "a"
    cfg = load_nn_config(Path("configs/nn_data.yaml")).model_copy(
        update={"max_len": 30, "title_max_tokens": 5}
    )
    return encode_frame(df, TOK, cfg, AREAS)  # type: ignore[arg-type]
