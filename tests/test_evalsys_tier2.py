"""Phase 5.4 tests: the tier-aware gate, judge agreement in the report, release merging, and the
tier 2 and 3 suites skipping (not failing) when their private inputs are missing.

The suites themselves need the private data and models, so they are run by hand
(`triage eval all`, `triage eval live`); only the plumbing is tested here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from triage.cli import main
from triage.evalsys import gate
from triage.evalsys.report import Registry, SuiteResult, build_report, run_suites

PROV = {"commit": "a" * 40, "dirty": False, "dvc": {}, "models": {"m": "x"},
        "prompts": {"answer": {"version": "p3", "sha256": "0"}}}  # fmt: skip
TOL = {
    "metrics": {
        "t1.score": {"tolerance": 0.01},
        "t2.score": {"tolerance": 0.02, "tier": 2},
        "t3.score": {"tolerance": 0.05, "tier": 3},
        "j.q": {"tolerance": 0.2, "tier": 2, "judged": True},
    }
}
REL = {"metrics": {"t1.score": 0.9, "t2.score": 0.8, "t3.score": 0.7}}


def rep(tier: str, **suites: dict[str, float]) -> dict[str, Any]:
    body = {
        n: {"tier": 1, "status": "ok", "n": 5, "metrics": m, "notes": ""} for n, m in suites.items()
    }
    return {"schema": 1, "meta": {"tier": tier}, "provenance": PROV, "suites": body}


def test_a_report_only_has_to_meet_the_tiers_it_ran() -> None:
    ci = gate.compare(rep("ci", t1={"score": 0.9}), REL, TOL)
    assert ci.passed
    skipped = {r.metric: r.status for r in ci.rows}
    assert skipped["t2.score"] == "n/a" and skipped["t3.score"] == "n/a"
    allr = gate.compare(rep("all", t1={"score": 0.9}), REL, TOL)  # tier 2 ran but t2 is missing
    assert not allr.passed and {r.metric for r in allr.rows if r.status == "FAIL"} == {"t2.score"}
    live = gate.compare(rep("live", t1={"score": 0.9}, t2={"score": 0.8}), REL, TOL)
    assert not live.passed and {r.metric for r in live.rows if r.status == "FAIL"} == {"t3.score"}
    full = rep("live", t1={"score": 0.9}, t2={"score": 0.79}, t3={"score": 0.68})
    assert gate.compare(full, REL, TOL).passed  # within 0.02 and 0.05


def test_a_tier2_drop_beyond_tolerance_fails_on_a_tier2_report() -> None:
    bad = gate.compare(rep("all", t1={"score": 0.9}, t2={"score": 0.70}), REL, TOL)
    assert not bad.passed and any(r.metric == "t2.score" and r.status == "FAIL" for r in bad.rows)


def test_report_tier_defaults_to_the_smallest() -> None:
    assert gate.report_tier({}) == 1
    assert [gate.report_tier({"meta": {"tier": t}}) for t in ("ci", "all", "live")] == [1, 2, 3]


def test_judge_agreement_is_lifted_into_the_report_and_decides_gating() -> None:
    reg = Registry()

    @reg.register("j", tier=2)
    def j() -> SuiteResult:
        return SuiteResult(
            n=100,
            metrics={"q": 1.0},
            agreement={
                "q": {
                    "n_items": 40,
                    "spearman": 0.24,
                    "spearman_ci_low": -0.1,
                    "spearman_ci_high": 0.52,
                }
            },  # fmt: skip
        )

    report = build_report("all", run_suites(reg, 2), PROV)
    assert report["agreement"]["j.q"]["spearman"] == 0.24
    release = {"metrics": {"j.q": 4.0}}
    res = gate.compare(report, release, TOL)
    assert res.passed and any(r.status == "advisory" for r in res.rows)  # weak agreement: advisory
    report["agreement"]["j.q"] = {"n_items": 40, "spearman": 0.8, "spearman_ci_low": 0.5}
    assert not gate.compare(report, release, TOL).passed  # proven judge: the drop 4.0 -> 1.0 gates


def test_release_keeps_the_metrics_a_lower_tier_report_did_not_run(tmp_path: Path) -> None:
    tol = tmp_path / "tol.yaml"
    tol.write_text(yaml.safe_dump(TOL), encoding="utf-8")
    rel = tmp_path / "release.json"
    rel.write_text(json.dumps({"metrics": {"t2.score": 0.8, "t3.score": 0.7}}), encoding="utf-8")
    report = tmp_path / "r.json"
    report.write_text(json.dumps(rep("ci", t1={"score": 0.91})), encoding="utf-8")
    code = main(["eval", "release", "--report", str(report), "--release", str(rel),
                 "--tolerances", str(tol)])  # fmt: skip
    assert code == 0
    kept = json.loads(rel.read_text(encoding="utf-8"))["metrics"]
    assert kept == {"t1.score": 0.91, "t2.score": 0.8, "t3.score": 0.7}


def test_the_real_tolerance_file_gives_every_non_tier1_metric_a_tier() -> None:
    tol = yaml.safe_load(Path("eval/tolerances.yaml").read_text(encoding="utf-8"))
    tier1 = {"prompt_registry", "bm25_retrieval", "citation_check", "guard_vs_obedient_model",
             "rule_extractor", "scrubbing"}  # fmt: skip
    for key, spec in tol["metrics"].items():
        suite = key.split(".")[0]
        want = 1 if suite in tier1 else (3 if suite in {"answers", "injection_live"} else 2)
        assert int(spec.get("tier", 1)) == want, key


@pytest.mark.parametrize(
    "name", ["classification", "ner_rules", "dense_retrieval", "summary_judge", "answers"]
)
def test_a_suite_with_missing_private_files_is_skipped_not_failed(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from triage.evalsys.report import REGISTRY

    monkeypatch.chdir(tmp_path)  # no data/ here
    monkeypatch.setenv("TRIAGE_CORPUS", str(tmp_path / "nope.jsonl"))
    out = run_suites(REGISTRY, 3, only=[name])[name]
    assert out["status"] == "skipped", out
    assert "missing" in out["reason"] or "not set" in out["reason"]


def test_the_committed_live_report_passes_the_gate_against_the_release_file() -> None:
    report = json.loads(Path("eval/reports/tier3_latest.json").read_text(encoding="utf-8"))
    release = json.loads(Path("eval/release.json").read_text(encoding="utf-8"))
    tol = yaml.safe_load(Path("eval/tolerances.yaml").read_text(encoding="utf-8"))
    assert report["meta"]["tier"] == "live"
    res = gate.compare(report, release, tol)
    assert res.passed, gate.table(res)
    assert not any(r.status == "n/a" for r in res.rows)  # a live report covers every tier
    assert report["provenance"]["models"]["label_model_onnx_sha256"]  # names the exact model


def test_the_duplicates_gap_is_listed_as_skipped_and_does_not_fail_a_local_run(
    tmp_path: Path,
) -> None:
    from triage.evalsys.report import REGISTRY

    out = run_suites(REGISTRY, 2, only=["duplicates"])["duplicates"]
    assert out["status"] == "skipped" and "not on this machine" in out["reason"]
    target = tmp_path / "r.json"
    assert main(["eval", "all", "--only", "duplicates", "--out", str(target)]) == 0
    assert (
        json.loads(target.read_text(encoding="utf-8"))["suites"]["duplicates"]["status"]
        == "skipped"
    )
