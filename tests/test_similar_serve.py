"""The similar-issue index and search (decisions.md, 2026-12-24, rules S1 and S4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from triage.dedup import serve
from triage.dedup.serve import IndexInfo, SimilarIndex, SimilarIssues


def unit(rows: list[list[float]]) -> np.ndarray:
    v = np.array(rows, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def index() -> SimilarIndex:
    vectors = unit([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1], [0.8, 0.2, 0.1]])
    return SimilarIndex(
        vectors,
        np.array([10, 11, 12, 13, 14]),
        np.array([100, 200, 300, 400, 500]),
        IndexInfo("m", "2026-12-13", 5),
    )


def test_search_returns_the_nearest_issues_best_first() -> None:
    hits = index().search(unit([[1, 0, 0]])[0], k=3)
    assert [n for n, _ in hits] == [10, 11, 14]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-6)
    assert hits[0][1] >= hits[1][1] >= hits[2][1]


def test_an_issue_never_lists_itself() -> None:
    hits = index().search(unit([[1, 0, 0]])[0], k=3, exclude=10)
    assert 10 not in [n for n, _ in hits]
    assert [n for n, _ in hits][:2] == [11, 14]


def test_before_keeps_only_issues_created_strictly_earlier() -> None:
    hits = index().search(unit([[1, 0, 0]])[0], k=5, before=300)
    assert {n for n, _ in hits} == {10, 11}  # created 100 and 200; 300 itself is not earlier


def test_asking_for_more_than_exists_returns_what_exists() -> None:
    assert len(index().search(unit([[1, 0, 0]])[0], k=50)) == 5


def test_the_saved_index_holds_numbers_times_and_vectors_and_no_text(tmp_path: Path) -> None:
    path = tmp_path / "idx.npz"
    index().save(path)
    with np.load(path, allow_pickle=False) as z:  # allow_pickle=False: no hidden objects
        assert set(z.files) == {"vectors", "issue_numbers", "created", "meta"}
        for name in ("vectors", "issue_numbers", "created"):
            assert z[name].dtype.kind in "fiu"  # numbers only
    loaded = SimilarIndex.load(path)
    assert len(loaded) == 5 and loaded.info == IndexInfo("m", "2026-12-13", 5)
    assert loaded.search(unit([[0, 1, 0]])[0], k=1)[0][0] == 12


def test_lengths_must_agree() -> None:
    with pytest.raises(ValueError):
        SimilarIndex(unit([[1, 0, 0]]), np.array([1, 2]), np.array([1]), IndexInfo("m", "d", 1))


class FakeEmbedder:
    def __init__(self) -> None:
        self.seen: list[tuple[object, object]] = []

    def embed_issue(self, title: object, body: object) -> np.ndarray:
        self.seen.append((title, body))
        return unit([[0, 1, 0]])[0]


def test_similar_issues_embeds_title_and_body_and_returns_numbers_and_similarity(
    tmp_path: Path,
) -> None:
    index().save(tmp_path / serve.INDEX_FILE)
    s = SimilarIssues(tmp_path)
    fake = FakeEmbedder()
    s._index = SimilarIndex.load(tmp_path / serve.INDEX_FILE)
    s._embedder = fake  # type: ignore[assignment]
    out = s("T", "body", 12)
    assert fake.seen == [("T", "body")]
    assert all(set(r) == {"issue_number", "similarity"} for r in out)  # no text in the result
    assert 12 not in [r["issue_number"] for r in out]
    assert s.info.size == 5


def test_files_exist_needs_both_files(tmp_path: Path) -> None:
    s = SimilarIssues(tmp_path)
    assert not s.files_exist()
    (tmp_path / serve.INDEX_FILE).write_bytes(b"x")
    assert not s.files_exist()
    (tmp_path / serve.WEIGHTS_FILE).write_bytes(b"x")
    assert s.files_exist()


def test_the_cpu_embedder_matches_the_saved_vectors_for_a_few_issues() -> None:
    """Rule S1a on the real files; skipped where the private files are absent (CI)."""
    d = Path("data/interim/dedup")
    data = Path("data/processed/issues.parquet")
    if not (d / serve.INDEX_FILE).exists() or not (d / serve.WEIGHTS_FILE).exists():
        pytest.skip("private model files not available")
    if not data.exists():
        pytest.skip("dataset not available")
    import pandas as pd

    df = pd.read_parquet(data, columns=["issue_number", "created_at", "title", "body"])
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df = df.sort_values(["created_at", "issue_number"], ignore_index=True)
    idx = SimilarIndex.load(d / serve.INDEX_FILE)
    emb = serve.FineTunedEmbedder(d / serve.WEIGHTS_FILE)
    for i in (0, 1000, 30000, 60000):
        r = df.iloc[i]
        assert int(idx.issue_numbers[i]) == int(r["issue_number"])
        assert float(emb.embed_issue(r["title"], r["body"]) @ idx.vectors[i]) >= 0.999
