"""The fine-tuned duplicate model as the service's similar-issue search (decisions.md, 2026-12-24).

Three small pieces:

* `FineTunedEmbedder` turns one issue (title and body) into a unit-length 384-number vector with the
  Phase 3 fine-tuned MiniLM, exactly as in training: `retrieval_text(..., "clean")`, 256 tokens,
  mean pooling over the real tokens, then scaling to length 1 (so a dot product is the cosine).
* `SimilarIndex` is the vectors of every earlier issue with their numbers and creation times. It
  holds no text. Searching is one matrix product.
* `SimilarIssues` loads both on first use (the service starts fast and a worker that never needs
  them never pays) and answers `(title, body, exclude)` with the nearest issues.

Nothing here reads issue text from disk and nothing is written; the query text stays in memory.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from triage.dedup.text import retrieval_text

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 256
TOP = 5
WEIGHTS_FILE = "minilm-ft-s42.pt"
INDEX_FILE = "similar_index.npz"
MODEL_NAME = "minilm-ft-s42"


@dataclass(frozen=True)
class IndexInfo:
    """What the index was built from, recorded with every stored result."""

    model: str
    built_from: str  # the dataset date the issues run to, e.g. "2026-12-13"
    size: int


class SimilarIndex:
    """Vectors, issue numbers and creation times (seconds since 1970, UTC) of the indexed issues."""

    def __init__(
        self,
        vectors: np.ndarray,
        issue_numbers: np.ndarray,
        created: np.ndarray,
        info: IndexInfo,
    ) -> None:
        if not (len(vectors) == len(issue_numbers) == len(created)):
            raise ValueError("vectors, issue numbers and creation times differ in length")
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.issue_numbers = issue_numbers.astype(np.int64)
        self.created = created.astype(np.int64)
        self.info = info

    @classmethod
    def load(cls, path: Path) -> SimilarIndex:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            return cls(
                z["vectors"],
                z["issue_numbers"],
                z["created"],
                IndexInfo(meta["model"], meta["built_from"], int(meta["size"])),
            )

    def save(self, path: Path) -> None:
        meta = json.dumps(
            {
                "model": self.info.model,
                "built_from": self.info.built_from,
                "size": self.info.size,
            }
        )
        np.savez(
            path,
            vectors=self.vectors,
            issue_numbers=self.issue_numbers,
            created=self.created,
            meta=np.array(meta),
        )

    def __len__(self) -> int:
        return len(self.issue_numbers)

    def scores(
        self, vec: np.ndarray, *, exclude: int | None = None, before: int | None = None
    ) -> np.ndarray:
        """Cosine of `vec` with every indexed issue; excluded issues get -inf.

        `exclude` drops one issue number (an issue never lists itself). `before` keeps only issues
        created strictly before that time (the evaluation asks what the service would have said
        when the query was opened).
        """
        s: np.ndarray = self.vectors @ vec.astype(np.float32)
        if exclude is not None:
            s[self.issue_numbers == exclude] = -np.inf
        if before is not None:
            s[self.created >= before] = -np.inf
        return s

    def search(
        self,
        vec: np.ndarray,
        k: int = TOP,
        *,
        exclude: int | None = None,
        before: int | None = None,
    ) -> list[tuple[int, float]]:
        """The `k` nearest issues as (issue number, cosine), best first."""
        scores = self.scores(vec, exclude=exclude, before=before)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [
            (int(self.issue_numbers[i]), float(scores[i])) for i in top if np.isfinite(scores[i])
        ]


class FineTunedEmbedder:
    """The Phase 3 fine-tuned MiniLM on the CPU. Loaded once, used from several threads."""

    def __init__(self, weights: Path, base_model: str = BASE_MODEL) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(base_model)
        net = AutoModel.from_pretrained(base_model)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        self.net = net.eval()
        self.lock = threading.Lock()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        with self.lock, torch.no_grad():
            enc = self.tok(
                texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt"
            )
            hidden = self.net(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            unit = torch.nn.functional.normalize(pooled, dim=1)
        return np.asarray(unit.float().numpy(), dtype=np.float32)

    def embed_issue(self, title: object, body: object) -> np.ndarray:
        vec: np.ndarray = self.embed_texts([retrieval_text(title, body, "clean")])[0]
        return vec


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SimilarIssues:
    """`(title, body, exclude)` to the nearest earlier issues; loads its files on first use."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.lock = threading.Lock()
        self._embedder: FineTunedEmbedder | None = None
        self._index: SimilarIndex | None = None

    def _load(self) -> tuple[FineTunedEmbedder, SimilarIndex]:
        with self.lock:
            if self._embedder is None or self._index is None:
                self._index = SimilarIndex.load(self.dir / INDEX_FILE)
                self._embedder = FineTunedEmbedder(self.dir / WEIGHTS_FILE)
            return self._embedder, self._index

    @property
    def info(self) -> IndexInfo:
        return self._load()[1].info

    def __call__(self, title: str, body: str, exclude: int | None = None) -> list[dict[str, Any]]:
        embedder, index = self._load()
        vec = embedder.embed_issue(title, body)
        return [
            {"issue_number": n, "similarity": round(s, 4)}
            for n, s in index.search(vec, TOP, exclude=exclude)
        ]

    def files_exist(self) -> bool:
        return (self.dir / INDEX_FILE).exists() and (self.dir / WEIGHTS_FILE).exists()
