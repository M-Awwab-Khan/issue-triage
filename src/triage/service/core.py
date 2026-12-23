"""Phase 6.2: what the service computes for one issue (decisions.md, "Phase 6 design").

`TriageEngine` runs the three read-only tools on a title and a body and returns a result that holds
MODEL OUTPUTS ONLY: suggested areas with scores, a type guess (flagged weak), flags, short scrubbed
fields (version, OS, GPU, error line ...) and the numbers of similar earlier issues. It never copies
the title or the body into the result, so what is stored (and what the API returns) carries no issue
text beyond those short, scrubbed field spans.

The three functions are passed in, so tests use fakes and `from_real` wires the project's models.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from triage.service import tracing

REPORT_VERSION = 1
BODY_CHARS = (
    6000  # the start of the body is what the similar-issue search reads (it embeds 256 tokens)
)
TYPE_NOTE = "weak head (macro-F1 about 0.37 on the 2025 test period): a guess, never applied"

# step name -> span name (decisions.md, Phase 7 design). `similar` is the embedding plus the
# nearest-neighbour search in one call, so there is no separate dup.embed span.
SPAN_NAMES = {"labels": "triage.classify", "fields": "triage.extract", "similar": "dup.search"}

Labels = Callable[[str, str], dict[str, Any]]
Fields = Callable[[str, str], list[dict[str, Any]]]
# (title, body, issue number to leave out) -> nearest earlier issues, best first
Similar = Callable[[str, str, int | None], list[dict[str, Any]]]


class TriageEngine:
    def __init__(
        self,
        labels: Labels,
        fields: Fields,
        similar: Similar,
        models: dict[str, Any] | None = None,
        index_info: Callable[[], Any] | None = None,
    ) -> None:
        self.labels, self.fields, self.similar = labels, fields, similar
        self.models = models or {}
        self._index_info = index_info  # read after the first search, when the index is loaded

    @classmethod
    def from_real(cls) -> TriageEngine:
        import os
        from pathlib import Path

        from triage.dedup.serve import MODEL_NAME, SimilarIssues
        from triage.mcp_server.backends import Real
        from triage.mcp_server.labels import onnx_path

        real = Real()
        path = onnx_path()
        similar = SimilarIssues(Path(os.environ.get("SIMILAR_DIR", "data/interim/dedup")))
        models: dict[str, Any] = {
            "label_model": path.name,
            "label_model_bytes": path.stat().st_size if path.exists() else None,
            "similar_model": MODEL_NAME,
        }
        return cls(
            real.labels_model.predict,
            real.fields,
            similar,
            models=models,
            index_info=lambda: similar.info,
        )

    def run(self, title: str, body: str, issue_number: int | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}

        def timed(name: str, fn: Callable[[], Any]) -> Any:
            t = time.perf_counter()
            attrs = (
                {"model.version": str(self.models.get("label_model", ""))}
                if name == "labels"
                else {}
            )
            with tracing.span(SPAN_NAMES[name], attrs):
                out = fn()
            timings[name] = round((time.perf_counter() - t) * 1000, 1)
            return out

        pred = timed("labels", lambda: self.labels(title, body))
        fields = timed("fields", lambda: self.fields(title, body))
        similar = timed("similar", lambda: self.similar(title, body[:BODY_CHARS], issue_number))
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "report_version": REPORT_VERSION,
            "areas": pred["areas"],
            "areas_suggested": pred["areas_suggested"],
            "type": {
                "label": pred["type"]["label"],
                "scores": pred["type"]["scores"],
                "note": TYPE_NOTE,
            },  # fmt: skip
            "flags": pred["flags"],
            "fields": [{"label": f["label"], "text": f["text"], "rule": f["rule"]} for f in fields],
            "similar": [
                {"issue_number": s["issue_number"], "similarity": s["similarity"]} for s in similar
            ],
            "models": self._models_used(),
            "timings_ms": timings,
        }

    def _models_used(self) -> dict[str, Any]:
        """The model names, plus which index the similar-issue search read (once it is loaded)."""
        out = dict(self.models)
        if self._index_info is not None:
            info = self._index_info()
            out["similar_index"] = {"built_from": info.built_from, "size": info.size}
        return out
