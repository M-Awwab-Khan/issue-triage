"""Copy aggregate reports from the private data layer into the showcase site.

Only whitelisted JSON reports are read. They hold counts, rates and metrics, never
issue text, titles, logins or e-mails; `scan` refuses to write a file that looks
like it holds any of those. The output goes to `showcase/src/data/generated/`
(committed), with a manifest naming the source file and the DVC hashes in
`dvc.lock` at export time.

Run from the repository root:  uv run python scripts/showcase/export_aggregates.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "showcase" / "src" / "data" / "generated"

# output name -> source path (relative to the repository root)
SOURCES: dict[str, str] = {
    "eda": "data/interim/eda_summary.json",
    "calibration": "data/interim/calibration/report.json",
    "onnx": "data/interim/onnx/report.json",
    "d1_cpu": "data/interim/d1_cpu/report.json",
    "error_analysis": "data/interim/error_analysis/report.json",
    "final_test_area": "data/interim/final_test_area.json",
    "final_test_type": "data/interim/final_test_type.json",
    "tuning_area": "data/interim/tuning_area.json",
    "tuning_type": "data/interim/tuning_type.json",
    "dedup_baselines": "data/interim/dedup/baselines.json",
    "dedup_dense": "data/interim/dedup/dense.json",
    "dedup_dense_bge_base": "data/interim/dedup/dense_bge-base.json",
    "dedup_finetuned": "data/interim/dedup/dense_minilm-ft-s42_minilm-ft-s43_minilm-ft-s44.json",
    "dedup_rerank": "data/interim/dedup/rerank.json",
    "dedup_ann": "data/interim/dedup/ann_minilm.json",
    "dedup_encode_latency": "data/interim/dedup/encode_latency.json",
    # Phase 4 (held-out result summaries only; per-run files with text are not exported)
    "rag_retrieval_v1": "data/interim/rag/results_heldout.json",
    "rag_retrieval_v2": "data/interim/rag/results_v2_heldout.json",
    "rag_retrieval_pg": "data/interim/rag/results_pg_heldout.json",
    "rag_retrieval_pg_v2": "data/interim/rag/results_pg_v2_heldout.json",
    "rag_retrieval_issues": "data/interim/rag/results_issues_heldout.json",
    "rag_issue_source": "data/interim/rag/results_issue_source_heldout.json",
    "rag_answers": "data/interim/rag/results_answers_heldout.json",
    "agent_heldout": "data/interim/agent/results_agent_heldout.json",
    "serve_followup": "data/interim/serve/results_m2_heldout.json",
    "serve_memory_injection": "data/interim/serve/results_m3.json",
    "serve_latency": "data/interim/serve/results_s2.json",
    "mcp_stdio": "data/interim/mcp/results_stdio.json",
    "mcp_t5": "data/interim/mcp/results_t5.json",
    # Phase 5 and 6 (committed evaluation reports in eval/, re-checked by the scan)
    "eval_release": "eval/release.json",
    "eval_ci_latest": "eval/reports/ci_latest.json",
    "eval_tier3_latest": "eval/reports/tier3_latest.json",
    "deploy_d5_latency": "eval/reports/d5_latency.json",
    "deploy_d6_server_latency": "eval/reports/d6_server_latency.json",
    # Phase 7 (committed observability reports)
    "obs_o1_server_run": "eval/reports/o1_server_run.json",
    "obs_o3_o5_overhead": "eval/reports/o3_o5_overhead.json",
    "obs_o4_server_run": "eval/reports/o4_server_run.json",
    "obs_o9_logs_run": "eval/reports/o9_logs_run.json",
    # Phase 8 (committed monitoring, drift, anomaly and retraining reports)
    "mon_l1_full": "eval/reports/l1_full.json",
    "mon_drift_offline": "eval/reports/drift_offline.json",
    "mon_drift_full": "eval/reports/drift_full.json",
    "mon_anomaly_held": "eval/reports/anomaly_held.json",
    "mon_anomaly_params": "eval/reports/anomaly_params.json",
    "mon_burst_replay": "eval/reports/burst_replay.json",
    "mon_cycle1": "eval/reports/cycle1.json",
    "eval_tier2_latest": "eval/reports/tier2_latest.json",
}

# Keys that would mean per-issue or personal content slipped into an aggregate.
FORBIDDEN_KEYS = {
    "login",
    "author",
    "user",
    "username",
    "email",
    "body",
    "title",
    "text",
    "comment",
    "comments",
    "summary",
    "name",
}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
MENTION = re.compile(r"(?<![\w@])@[A-Za-z0-9-]{2,}")
MAX_STRING = 120  # aggregates have short labels; long strings suggest free text


def scan(obj: Any, path: str = "$") -> list[str]:
    """Return a list of problems; empty means the object looks aggregate-only."""
    problems: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in FORBIDDEN_KEYS:
                problems.append(f"{path}.{key}: forbidden key")
            problems.extend(scan(key, f"{path}<key>"))
            problems.extend(scan(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            problems.extend(scan(value, f"{path}[{i}]"))
    elif isinstance(obj, str):
        if EMAIL.search(obj):
            problems.append(f"{path}: e-mail-like string")
        if MENTION.search(obj):
            problems.append(f"{path}: @mention-like string")
        if len(obj) > MAX_STRING:
            problems.append(f"{path}: string longer than {MAX_STRING} characters")
    return problems


def tidy_committed(obj: Any) -> Any:
    """For reports already committed in eval/ (public): drop long free-text notes and rename a
    `summary` key (latency statistics, prompt metadata) so the scan's key rule does not trip.
    The full scan still runs on the result."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str) and len(v) > MAX_STRING:
                continue
            out["summary_stats" if k == "summary" else k] = tidy_committed(v)
        return out
    if isinstance(obj, list):
        return [tidy_committed(v) for v in obj]
    return obj


def dvc_hashes() -> dict[str, str]:
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))
    hashes: dict[str, str] = {}
    for stage in lock.get("stages", {}).values():
        for out in stage.get("outs", []):
            hashes[out["path"]] = out.get("md5", "")
    return hashes


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"dvc_outs": dvc_hashes(), "files": {}}
    failed = False
    for name, rel in SOURCES.items():
        src = ROOT / rel
        if not src.exists():
            print(f"missing: {rel}", file=sys.stderr)
            failed = True
            continue
        raw = src.read_bytes()
        data = json.loads(raw)
        if rel.startswith("eval/"):
            data = tidy_committed(data)
        problems = scan(data)
        if problems:
            print(f"refused {rel}:", *problems[:10], sep="\n  ", file=sys.stderr)
            failed = True
            continue
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        manifest["files"][name] = {"source": rel, "sha256": hashlib.sha256(raw).hexdigest()}
        print(f"wrote {name}.json  <- {rel}")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
