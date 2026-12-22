"""Phase 5.2: the metric gate (decisions.md, "Phase 5 design", rules E2, E6 and E7).

`compare` checks a candidate report against the last release's metrics and the written tolerances.
A pull request fails when a gated metric drops by more than its tolerance, a gated metric or its
suite is missing, skipped or broken, or a new metric has no baseline. Improvements pass. Advisory
metrics (and judged metrics whose judge has not been shown to agree with humans) are shown but never
fail.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Any

from triage.evalsys.report import provenance_problems

EPS = 1e-9
# a judged metric may gate only with this much evidence that the judge agrees with people
MIN_JUDGE_ITEMS = 30
MIN_SPEARMAN = 0.70
MIN_SPEARMAN_LOW = 0.40


@dataclass
class Row:
    metric: str
    release: float | None
    candidate: float | None
    tolerance: float | None
    status: str  # pass, FAIL, advisory
    note: str = ""


@dataclass
class GateResult:
    rows: list[Row] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems and all(r.status != "FAIL" for r in self.rows)


def flatten(report: dict[str, Any]) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """({"suite.metric": value} for suites that ran, {suite: the suite entry})."""
    metrics: dict[str, float] = {}
    suites = report.get("suites") or {}
    for name, s in suites.items():
        if s.get("status") == "ok":
            for m, v in (s.get("metrics") or {}).items():
                metrics[f"{name}.{m}"] = float(v)
    return metrics, suites


def judged_can_gate(agreement: dict[str, Any] | None) -> bool:
    """Rule E6: enough human-rated items (negative controls excluded) and a strong, stable
    Spearman correlation between the judge and the people."""
    if not agreement:
        return False
    return (
        int(agreement.get("n_items", 0)) >= MIN_JUDGE_ITEMS
        and float(agreement.get("spearman", -1)) >= MIN_SPEARMAN
        and float(agreement.get("spearman_ci_low", -1)) >= MIN_SPEARMAN_LOW
    )


REPORT_TIERS = {"ci": 1, "all": 2, "live": 3}


def report_tier(report: dict[str, Any]) -> int:
    return REPORT_TIERS.get(str((report.get("meta") or {}).get("tier", "ci")), 1)


def compare(
    candidate: dict[str, Any],
    release: dict[str, Any],
    tolerances: dict[str, Any],
    require_clean: bool = False,
    max_tier: int | None = None,
) -> GateResult:
    res = GateResult()
    res.problems += provenance_problems(candidate, require_clean)
    cand, suites = flatten(candidate)
    specs: dict[str, Any] = tolerances.get("metrics") or {}
    advisory = set(tolerances.get("advisory") or [])
    agreement = candidate.get("agreement") or {}
    base: dict[str, float] = release.get("metrics") or {}
    limit = report_tier(candidate) if max_tier is None else max_tier

    def is_advisory(key: str) -> tuple[bool, str]:
        spec = specs.get(key) or {}
        if key in advisory:
            return True, "advisory metric"
        if spec.get("judged") and not judged_can_gate(agreement.get(key)):
            return True, "judge not shown to agree with people"
        return False, ""

    for key, rel in sorted(base.items()):
        spec = specs.get(key)
        tier = int((spec or {}).get("tier", 1))
        if tier > limit:  # a metric of a tier this report did not run
            res.rows.append(
                Row(key, rel, None, None, "n/a", f"tier {tier} metric, report is tier {limit}")
            )
            continue
        adv, why = is_advisory(key)
        got = cand.get(key)
        if spec is None and not adv:
            res.rows.append(
                Row(key, rel, got, None, "FAIL", "no tolerance written for this metric")
            )
            continue
        tol = float(spec["tolerance"]) if spec else None
        if got is None:
            suite = key.split(".", 1)[0]
            entry = suites.get(suite)
            if entry is None:
                note = "suite missing from the report"
            elif entry.get("status") != "ok":
                note = f"suite {entry.get('status')}: {entry.get('reason', '')}"
            else:
                note = "metric missing from the suite"
            res.rows.append(Row(key, rel, None, tol, "advisory" if adv else "FAIL", note))
            continue
        higher = (spec or {}).get("direction", "higher") == "higher"
        delta = got - rel
        worse = -delta if higher else delta
        if adv:
            res.rows.append(Row(key, rel, got, tol, "advisory", why))
        elif worse > (tol or 0.0) + EPS:
            res.rows.append(Row(key, rel, got, tol, "FAIL", "worse than the tolerance allows"))
        else:
            res.rows.append(Row(key, rel, got, tol, "pass"))

    for key, got in sorted(cand.items()):
        if key in base:
            continue
        adv, why = is_advisory(key)
        if adv:
            res.rows.append(Row(key, None, got, None, "advisory", why))
        else:
            res.rows.append(
                Row(key, None, got, None, "FAIL", "new metric without a baseline in release.json")
            )
    return res


def baseline_changes(
    base_release: dict[str, Any],
    pr_release: dict[str, Any],
    base_tol: dict[str, Any],
    pr_tol: dict[str, Any],
) -> list[str]:
    """Edits a pull request makes to EXISTING entries of release.json or tolerances.yaml. Adding a
    new metric (a new suite and its first baseline) is fine; changing, removing or relaxing an
    existing entry would let a regression hide by moving the goalposts, so it needs an explicit
    acceptance (the `eval-baseline-change` label in CI)."""
    problems: list[str] = []
    base_m = base_release.get("metrics") or {}
    pr_m = pr_release.get("metrics") or {}
    for key, val in sorted(base_m.items()):
        if key not in pr_m:
            problems.append(f"{key}: removed from release.json")
        elif abs(float(pr_m[key]) - float(val)) > EPS:
            problems.append(f"{key}: release value changed from {val} to {pr_m[key]}")
    base_s = base_tol.get("metrics") or {}
    pr_s = pr_tol.get("metrics") or {}
    for key, spec in sorted(base_s.items()):
        if key not in pr_s:
            problems.append(f"{key}: tolerance removed")
        elif pr_s[key] != spec:
            problems.append(f"{key}: tolerance entry changed")
    base_adv = set(base_tol.get("advisory") or [])
    for key in sorted(set(pr_tol.get("advisory") or []) - base_adv):
        if key in base_m:
            problems.append(f"{key}: a gated metric was made advisory")
    return problems


def effective_baseline(
    base_release: dict[str, Any],
    pr_release: dict[str, Any],
    base_tol: dict[str, Any],
    pr_tol: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The release values and tolerances a pull request is held to: those of the base branch for
    every metric that exists there, the pull request's own only for metrics it adds."""
    base_m = base_release.get("metrics") or {}
    release = {**pr_release, "metrics": {**(pr_release.get("metrics") or {}), **base_m}}
    base_s = base_tol.get("metrics") or {}
    adv = set(base_tol.get("advisory") or []) | {
        k for k in (pr_tol.get("advisory") or []) if k not in base_m
    }
    tol = {
        **pr_tol,
        "metrics": {**(pr_tol.get("metrics") or {}), **base_s},
        "advisory": sorted(adv),
    }
    return release, tol


def report_required(
    changed: list[str], watch: list[str], report_path: str | list[str]
) -> str | None:
    """Tier 2 rule: a change under a watched path needs a refreshed tier 2 or tier 3 report in
    the same pull request (either file counts). Returns the reason if it is missing."""
    accepted = [report_path] if isinstance(report_path, str) else list(report_path)
    paths = [c.replace("\\", "/") for c in changed]
    hit = [c for c in paths if any(fnmatch.fnmatch(c, w) for w in watch)]
    if hit and not any(a in paths for a in accepted):
        names = " or ".join(accepted)
        return f"{hit[0]} changed (and {len(hit) - 1} more) but {names} was not updated"
    return None


def table(res: GateResult) -> str:
    """The result as a Markdown table (for the CI job summary)."""

    def f(x: float | None) -> str:
        return "-" if x is None else f"{x:.4f}"

    head = "| metric | release | candidate | tolerance | status | note |"
    lines = [head, "|---|---|---|---|---|---|"]
    for r in res.rows:
        cells = [r.metric, f(r.release), f(r.candidate), f(r.tolerance), r.status, r.note]
        lines.append("| " + " | ".join(cells) + " |")
    for p in res.problems:
        lines.append(f"| PROBLEM | | | | FAIL | {p} |")
    lines.append("")
    lines.append("**Gate: " + ("PASSED" if res.passed else "FAILED") + "**")
    return "\n".join(lines)
