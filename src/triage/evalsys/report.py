"""Phase 5.2: suites, the runner and the report (decisions.md, "Phase 5 design").

A suite is a function that returns a `SuiteResult` (how many items, named metrics). Suites are
registered in a `Registry` with a tier: tier 1 suites need no private data and no network (they run
in CI); tier 2 suites run on the author's machine. The runner never lets one suite stop the others:
an exception becomes status "error", `Skip` becomes status "skipped", and both are visible in the
report and are failures for the gate when the release had that suite.

The report's `suites` part is deterministic (rule E1); `meta` holds the clock and is not compared.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

SCHEMA = 1


class Skip(Exception):  # noqa: N818 - reads better at the raise site
    """Raised by a suite that cannot run here (a missing model or data file); the reason is kept."""


@dataclass
class SuiteResult:
    n: int
    metrics: dict[str, float]
    notes: str = ""
    # for a judged metric: {metric: {n_items, spearman, spearman_ci_low, spearman_ci_high}}
    agreement: dict[str, dict[str, float]] = field(default_factory=dict)


SuiteFn = Callable[[], SuiteResult]


@dataclass
class Registry:
    suites: dict[str, tuple[int, SuiteFn]] = field(default_factory=dict)

    def register(self, name: str, tier: int) -> Callable[[SuiteFn], SuiteFn]:
        def deco(fn: SuiteFn) -> SuiteFn:
            if name in self.suites:
                raise ValueError(f"suite {name!r} registered twice")
            self.suites[name] = (tier, fn)
            return fn

        return deco

    def names(self, max_tier: int) -> list[str]:
        return [n for n, (t, _) in self.suites.items() if t <= max_tier]


REGISTRY = Registry()


def run_suites(registry: Registry, max_tier: int, only: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in registry.names(max_tier):
        if only and name not in only:
            continue
        tier, fn = registry.suites[name]
        try:
            res = fn()
        except Skip as e:
            out[name] = {"tier": tier, "status": "skipped", "reason": str(e)[:200]}
        except Exception as e:  # one broken suite must not hide the others
            out[name] = {
                "tier": tier,
                "status": "error",
                "reason": f"{type(e).__name__}: {str(e)[:200]}",
            }
        else:
            out[name] = {
                "tier": tier,
                "status": "ok",
                "n": res.n,
                "metrics": {k: round(float(v), 6) for k, v in sorted(res.metrics.items())},
                "notes": res.notes,
            }
            if res.agreement:
                out[name]["agreement"] = res.agreement
    return out


# ---- provenance -------------------------------------------------------------------------------


def _git(*args: str) -> str:
    try:
        r = subprocess.run(  # noqa: S603, S607 - git from PATH, arguments are ours
            ["git", *args],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def dvc_hashes(path: Path = Path("dvc.lock")) -> dict[str, str]:
    """{output path: md5} of the DVC outputs, so a report names the data it ran against."""
    if not path.exists():
        return {}
    lock = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, str] = {}
    for stage in (lock.get("stages") or {}).values():
        for o in stage.get("outs") or []:
            if "md5" in o:
                out[str(o["path"])] = str(o["md5"])
    return dict(sorted(out.items()))


# The local embedding model, written out so that the evaluation system does not import torch
# (the CI gate job has no torch); a test checks it equals `dedup.embed.MODELS`.
LOCAL_EMBEDDING_ID = "BAAI/bge-base-en-v1.5"


def model_ids() -> dict[str, str]:
    """The model identifiers this project's evaluations depend on."""
    from triage.threads import summarize as sm

    return {"llm": sm.MODEL, "embedding_local": LOCAL_EMBEDDING_ID}


def provenance(extra_models: dict[str, str] | None = None) -> dict[str, Any]:
    from triage import prompts

    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "dvc": dvc_hashes(),
        "models": {**model_ids(), **(extra_models or {})},
        "prompts": prompts.current(),
        "python": platform.python_version(),
        "platform": sys.platform,
    }


def build_report(tier: str, suites: dict[str, Any], prov: dict[str, Any]) -> dict[str, Any]:
    agreement = {
        f"{name}.{metric}": a
        for name, s in suites.items()
        for metric, a in (s.get("agreement") or {}).items()
    }
    return {
        "schema": SCHEMA,
        "meta": {"created_at": datetime.now(UTC).isoformat(timespec="seconds"), "tier": tier},
        "provenance": prov,
        "suites": suites,
        "agreement": agreement,
    }


def deterministic_part(report: dict[str, Any]) -> str:
    """What rule E1 compares between two runs: the suites, serialised with sorted keys."""
    return json.dumps(report["suites"], sort_keys=True)


def provenance_problems(report: dict[str, Any], require_clean: bool = False) -> list[str]:
    """Rule E7: a report without its provenance is rejected."""
    p = report.get("provenance") or {}
    problems = []
    commit = str(p.get("commit", ""))
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        problems.append("provenance: no valid git commit")
    if not p.get("prompts"):
        problems.append("provenance: no prompt versions")
    if not p.get("models"):
        problems.append("provenance: no model ids")
    if "dvc" not in p:
        problems.append("provenance: no dataset hashes")
    if require_clean and p.get("dirty"):
        problems.append("provenance: the working tree was dirty")
    return problems
