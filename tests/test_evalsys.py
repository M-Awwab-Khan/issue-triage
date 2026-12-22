"""Phase 5.2 tests: rules E1 (determinism), E2 (gate logic), E6 (judge agreement), E7 (provenance
and prompt versions) and E8 (privacy scan)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from triage import prompts
from triage.cli import main
from triage.evalsys import gate, privacy
from triage.evalsys.report import (
    Registry,
    Skip,
    SuiteResult,
    build_report,
    deterministic_part,
    dvc_hashes,
    provenance,
    provenance_problems,
    run_suites,
)
from triage.evalsys.suites_builtin import PROMPT_RECORD, load_record

COMMIT = "a" * 40
GOOD_PROV = {"commit": COMMIT, "dirty": False, "dvc": {}, "models": {"llm": "x"},
             "prompts": {"answer": {"version": "p3", "sha256": "0"}}}  # fmt: skip


def report(suites: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"schema": 1, "meta": {}, "provenance": GOOD_PROV, "suites": suites, **extra}


def ok(**metrics: float) -> dict[str, Any]:
    return {"tier": 1, "status": "ok", "n": 10, "metrics": metrics, "notes": ""}


TOL = {
    "metrics": {
        "s.score": {"tolerance": 0.02},
        "s.errors": {"tolerance": 0.0, "direction": "lower"},
        "j.quality": {"tolerance": 0.2, "judged": True},
    },
    "advisory": ["s.extra"],
}
REL = {"metrics": {"s.score": 0.80, "s.errors": 0.0}}


def verdict(candidate: dict[str, Any], release: dict[str, Any] = REL, tol: dict[str, Any] = TOL):
    return gate.compare(candidate, release, tol)


# ---- E2: the gate -----------------------------------------------------------------------------


def test_within_tolerance_and_improvement_pass_and_a_drop_fails() -> None:
    assert verdict(report({"s": ok(score=0.79, errors=0.0)})).passed  # -0.01, tolerance 0.02
    assert verdict(report({"s": ok(score=0.95, errors=0.0)})).passed  # better
    r = verdict(report({"s": ok(score=0.70, errors=0.0)}))  # -0.10
    assert not r.passed and [x.metric for x in r.rows if x.status == "FAIL"] == ["s.score"]


def test_exactly_at_the_tolerance_passes_and_a_hair_beyond_fails() -> None:
    assert verdict(report({"s": ok(score=0.78, errors=0.0)})).passed
    assert not verdict(report({"s": ok(score=0.7799, errors=0.0)})).passed


def test_a_metric_where_lower_is_better() -> None:
    assert not verdict(report({"s": ok(score=0.80, errors=1.0)})).passed
    assert verdict(report({"s": ok(score=0.80, errors=0.0)})).passed


def test_a_missing_skipped_or_broken_suite_fails() -> None:
    assert not verdict(report({})).passed
    skipped = {"tier": 1, "status": "skipped", "reason": "no data"}
    broken = {"tier": 1, "status": "error", "reason": "ValueError: boom"}
    for entry in (skipped, broken):
        r = verdict(report({"s": entry}))
        assert not r.passed and any("suite" in x.note for x in r.rows)
    assert not verdict(report({"s": ok(score=0.9)})).passed  # a metric missing from the suite


def test_a_new_metric_without_a_baseline_fails_unless_it_is_advisory() -> None:
    assert not verdict(report({"s": ok(score=0.8, errors=0.0, fresh=1.0)})).passed
    assert verdict(report({"s": ok(score=0.8, errors=0.0, extra=1.0)})).passed


def test_an_advisory_metric_never_fails() -> None:
    tol = {**TOL, "advisory": ["s.score"]}
    r = gate.compare(report({"s": ok(score=0.1, errors=0.0)}), REL, tol)
    assert r.passed and any(x.status == "advisory" for x in r.rows)


def test_a_released_metric_without_a_written_tolerance_fails() -> None:
    rel = {"metrics": {"s.score": 0.8, "s.untoleranced": 1.0}}
    r = gate.compare(report({"s": ok(score=0.8, untoleranced=1.0)}), rel, TOL)
    assert not r.passed and any("no tolerance" in x.note for x in r.rows)


# ---- E6: judged metrics -----------------------------------------------------------------------

AGREE = {"n_items": 40, "spearman": 0.8, "spearman_ci_low": 0.5}


def test_judged_gating_rule_boundaries() -> None:
    assert gate.judged_can_gate(AGREE)
    assert not gate.judged_can_gate(None)
    assert not gate.judged_can_gate({**AGREE, "n_items": 29})
    assert not gate.judged_can_gate({**AGREE, "spearman": 0.69})
    assert not gate.judged_can_gate({**AGREE, "spearman_ci_low": 0.39})


def test_a_judged_metric_is_advisory_until_the_judge_agrees_with_people() -> None:
    rel = {"metrics": {"j.quality": 4.5}}
    bad = report({"j": ok(quality=1.0)})
    assert gate.compare(bad, rel, TOL).passed  # judge unproven: shown, never fails
    proven = report({"j": ok(quality=1.0)}, agreement={"j.quality": AGREE})
    assert not gate.compare(proven, rel, TOL).passed  # judge proven: the drop now fails
    assert gate.compare(
        report({"j": ok(quality=4.4)}, agreement={"j.quality": AGREE}), rel, TOL
    ).passed


# ---- tier 2 report rule -----------------------------------------------------------------------


def test_watched_path_needs_a_fresh_tier2_report() -> None:
    watch = ["src/triage/rag/*", "configs/areas.json"]
    rep = "eval/reports/tier2_latest.json"
    assert gate.report_required(["src/triage/rag/answer.py"], watch, rep)
    assert gate.report_required(["src\\triage\\rag\\answer.py"], watch, rep)
    assert gate.report_required(["src/triage/rag/answer.py", rep], watch, rep) is None
    both = [rep, "eval/reports/tier3_latest.json"]
    assert gate.report_required(["src/triage/rag/answer.py", both[1]], watch, both) is None
    assert gate.report_required(["src/triage/rag/answer.py"], watch, both)
    assert gate.report_required(["README.md", "tests/test_x.py"], watch, rep) is None


# ---- E7: provenance ---------------------------------------------------------------------------


def test_report_without_provenance_is_rejected() -> None:
    assert provenance_problems(report({})) == []
    bad = {**report({}), "provenance": {"commit": "xyz"}}
    problems = provenance_problems(bad)
    assert len(problems) >= 3
    assert not gate.compare(bad, {"metrics": {}}, {}).passed
    dirty = {**report({}), "provenance": {**GOOD_PROV, "dirty": True}}
    assert provenance_problems(dirty, require_clean=True) and not provenance_problems(dirty)


def test_dvc_hashes_are_read_from_the_lock_file(tmp_path: Path) -> None:
    lock = tmp_path / "dvc.lock"
    lock.write_text(
        yaml.safe_dump(
            {"stages": {"s": {"outs": [{"path": "data/raw/x.parquet", "md5": "abc", "size": 1}]}}}
        )
    )
    assert dvc_hashes(lock) == {"data/raw/x.parquet": "abc"}
    assert dvc_hashes(tmp_path / "missing.lock") == {}


def test_real_provenance_has_commit_models_and_prompts() -> None:
    p = provenance()
    assert (
        len(p["commit"]) == 40
        and p["models"]["llm"]
        and set(p["prompts"]) == set(prompts.RENDERERS)
    )
    assert provenance_problems(build_report("ci", {}, p)) == []


# ---- runner and E1 ----------------------------------------------------------------------------


def fake_registry() -> Registry:
    reg = Registry()

    @reg.register("fine", tier=1)
    def fine() -> SuiteResult:
        return SuiteResult(n=3, metrics={"b": 0.25, "a": 1.0 / 3})

    @reg.register("needs_data", tier=1)
    def needs_data() -> SuiteResult:
        raise Skip("no private data here")

    @reg.register("broken", tier=1)
    def broken() -> SuiteResult:
        raise ValueError("boom")

    @reg.register("slow_local", tier=2)
    def slow_local() -> SuiteResult:
        return SuiteResult(n=1, metrics={"x": 1.0})

    return reg


def test_one_broken_suite_does_not_hide_the_others() -> None:
    out = run_suites(fake_registry(), max_tier=1)
    assert set(out) == {"fine", "needs_data", "broken"}  # tier 2 not run at tier 1
    assert out["fine"]["status"] == "ok" and out["fine"]["metrics"] == {"a": 0.333333, "b": 0.25}
    assert out["needs_data"] == {"tier": 1, "status": "skipped", "reason": "no private data here"}
    assert out["broken"]["status"] == "error" and "ValueError" in out["broken"]["reason"]
    assert "slow_local" in run_suites(fake_registry(), max_tier=2)
    assert list(run_suites(fake_registry(), 2, only=["fine"])) == ["fine"]


def test_registering_a_suite_name_twice_is_an_error() -> None:
    reg = fake_registry()
    with pytest.raises(ValueError):
        reg.register("fine", tier=1)(lambda: SuiteResult(0, {}))


def test_two_runs_give_identical_metric_json() -> None:
    a = build_report("ci", run_suites(fake_registry(), 1), GOOD_PROV)
    b = build_report("ci", run_suites(fake_registry(), 1), GOOD_PROV)
    assert deterministic_part(a) == deterministic_part(b)
    assert "created_at" in a["meta"] and "created_at" not in deterministic_part(a)


def test_the_real_tier1_suites_are_deterministic() -> None:
    from triage.evalsys.report import REGISTRY

    assert deterministic_part(
        build_report("ci", run_suites(REGISTRY, 1), GOOD_PROV)
    ) == deterministic_part(build_report("ci", run_suites(REGISTRY, 1), GOOD_PROV))


# ---- prompt versions (E7) ---------------------------------------------------------------------


def test_the_committed_prompt_record_matches_the_code() -> None:
    assert prompts.verify(load_record()) == []
    cur = prompts.current()
    assert set(cur) == {"answer", "rewrite", "planner", "summary"}
    assert all(len(v["sha256"]) == 64 for v in cur.values())


def test_changed_prompt_text_under_the_same_version_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = {"answer": {"p3": prompts.current()["answer"]["sha256"]}}
    monkeypatch.setattr(
        prompts, "RENDERERS", {"answer": lambda: ("p3", [{"role": "system", "content": "edited"}])}
    )
    problems = prompts.verify(record)
    assert len(problems) == 1 and "without a new version" in problems[0]
    monkeypatch.setattr(
        prompts, "RENDERERS", {"answer": lambda: ("p4", [{"role": "system", "content": "edited"}])}
    )
    assert "not in the record" in prompts.verify(record)[0]


def test_the_prompt_record_is_append_only() -> None:
    old = {"answer": {"p3": "aaa"}}
    assert prompts.append_only(old, {"answer": {"p3": "aaa", "p4": "bbb"}}) == []
    assert "changed" in prompts.append_only(old, {"answer": {"p3": "zzz"}})[0]
    assert "removed" in prompts.append_only(old, {"answer": {}})[0]
    assert "removed" in prompts.append_only(old, {})[0]


# ---- E8: privacy ------------------------------------------------------------------------------


def test_scan_finds_personal_data_and_ignores_example_addresses() -> None:
    assert privacy.scan_text("write to jane.roe@corp.io") and privacy.scan_text("ping @someperson")
    assert privacy.scan_text("key ghp_" + "a" * 30) and privacy.scan_text("sk-" + "b" * 30)
    assert privacy.scan_text("a@example.com 12 x@users.noreply.github.com no mentions here") == []


def test_scan_paths_respects_the_allowlist(tmp_path: Path) -> None:
    f = tmp_path / "pii.json"
    f.write_text('{"x": "fake@corp.io"}')
    assert privacy.scan_paths([tmp_path])
    assert privacy.scan_paths([tmp_path], allow=[f.as_posix()]) == []


def test_committed_eval_files_hold_no_personal_data_and_no_data_is_tracked() -> None:
    assert (
        privacy.scan_paths(
            [Path("eval"), Path(".github")], allow=["eval/golden/synthetic_pii.json"]
        )
        == []
    )
    assert privacy.tracked_data_files() == []


# ---- the written files ------------------------------------------------------------------------


def test_every_released_metric_has_a_tolerance_with_a_reason() -> None:
    tol = yaml.safe_load(Path("eval/tolerances.yaml").read_text(encoding="utf-8"))
    rel = json.loads(Path("eval/release.json").read_text(encoding="utf-8"))
    for key in rel["metrics"]:
        assert key in tol["metrics"], key
    for key, spec in tol["metrics"].items():
        assert isinstance(spec["tolerance"], (int, float)) and spec["tolerance"] >= 0, key
        assert spec.get("reason"), key
        assert spec.get("direction", "higher") in ("higher", "lower"), key


def test_record_path_constant_points_at_the_committed_file() -> None:
    assert PROMPT_RECORD == Path("eval/prompt_hashes.json") and PROMPT_RECORD.exists()


# ---- the command line -------------------------------------------------------------------------


def write(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_gate_command_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tol = tmp_path / "tol.yaml"
    tol.write_text(yaml.safe_dump(TOL))
    rel = write(tmp_path / "rel.json", REL)
    good = write(tmp_path / "good.json", report({"s": ok(score=0.85, errors=0.0)}))
    bad = write(tmp_path / "bad.json", report({"s": ok(score=0.50, errors=0.0)}))
    args = ["eval", "gate", "--release", str(rel), "--tolerances", str(tol)]
    assert main([*args, "--report", str(good)]) == 0
    assert main([*args, "--report", str(bad), "--summary-file", str(tmp_path / "s.md")]) == 1
    assert "FAILED" in (tmp_path / "s.md").read_text(encoding="utf-8")
    assert "FAIL" in capsys.readouterr().out


def test_prompts_and_privacy_commands_pass_on_the_repository() -> None:
    assert main(["eval", "prompts"]) == 0
    assert main(["eval", "privacy"]) == 0
    assert main(["eval", "list"]) == 0


# ---- a pull request cannot move the goalposts ------------------------------------------------

BASE_REL = {"metrics": {"s.score": 0.8, "s.errors": 0.0}}
BASE_TOL = {
    "metrics": {
        "s.score": {"tolerance": 0.02},
        "s.errors": {"tolerance": 0.0, "direction": "lower"},
    },
    "advisory": [],
}


def test_new_metrics_are_fine_but_edits_to_existing_entries_are_flagged() -> None:
    rel_new = {"metrics": {**BASE_REL["metrics"], "t.new": 1.0}}
    tol_new = {"metrics": {**BASE_TOL["metrics"], "t.new": {"tolerance": 0.0}}, "advisory": []}
    assert gate.baseline_changes(BASE_REL, rel_new, BASE_TOL, tol_new) == []
    lowered = {"metrics": {"s.score": 0.5, "s.errors": 0.0}}
    assert (
        "release value changed" in gate.baseline_changes(BASE_REL, lowered, BASE_TOL, BASE_TOL)[0]
    )
    removed = {"metrics": {"s.score": 0.8}}
    assert "removed" in gate.baseline_changes(BASE_REL, removed, BASE_TOL, BASE_TOL)[0]
    looser = {"metrics": {**BASE_TOL["metrics"], "s.score": {"tolerance": 0.5}}, "advisory": []}
    assert (
        "tolerance entry changed" in gate.baseline_changes(BASE_REL, BASE_REL, BASE_TOL, looser)[0]
    )
    advisory = {**BASE_TOL, "advisory": ["s.score"]}
    assert "made advisory" in gate.baseline_changes(BASE_REL, BASE_REL, BASE_TOL, advisory)[0]


def test_a_pull_request_is_held_to_the_base_branch_baseline() -> None:
    """Editing release.json to match a worse number must not make a regression pass."""
    worse_rel = {"metrics": {"s.score": 0.5, "s.errors": 0.0}}  # the edited, lowered baseline
    release, tol = gate.effective_baseline(BASE_REL, worse_rel, BASE_TOL, BASE_TOL)
    assert release["metrics"]["s.score"] == 0.8
    candidate = report({"s": ok(score=0.5, errors=0.0)})
    assert not gate.compare(candidate, release, tol).passed  # the base baseline still applies
    assert gate.compare(candidate, worse_rel, BASE_TOL).passed  # (what the edit alone would allow)


def test_gate_command_blocks_an_unaccepted_baseline_edit(tmp_path: Path) -> None:
    base_rel = write(tmp_path / "base_rel.json", BASE_REL)
    base_tol = tmp_path / "base_tol.yaml"
    base_tol.write_text(yaml.safe_dump(BASE_TOL))
    pr_rel = write(tmp_path / "rel.json", {"metrics": {"s.score": 0.5, "s.errors": 0.0}})
    pr_tol = tmp_path / "tol.yaml"
    pr_tol.write_text(yaml.safe_dump(BASE_TOL))
    cand = write(tmp_path / "cand.json", report({"s": ok(score=0.5, errors=0.0)}))
    args = [
        "eval", "gate", "--report", str(cand), "--release", str(pr_rel),
        "--tolerances", str(pr_tol), "--base-release", str(base_rel),
        "--base-tolerances", str(base_tol),
    ]  # fmt: skip
    assert main(args) == 1  # held to the base baseline, and the edit itself is reported
    assert (
        main([*args, "--accept-baseline-change"]) == 0
    )  # the label: the PR's own baseline applies


def test_the_embedding_id_in_provenance_matches_the_model_table() -> None:
    from triage.dedup.embed import MODELS
    from triage.evalsys.report import LOCAL_EMBEDDING_ID

    assert LOCAL_EMBEDDING_ID == MODELS["bge-base"].hf_id


def test_the_tier1_path_does_not_import_torch() -> None:
    """The CI gate job has no torch: provenance and the tier 1 suites must work without it."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from triage.evalsys.report import REGISTRY, provenance\n"
        "from triage.evalsys import cli, suites_tier1, suites_tier2\n"
        "provenance()\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)  # noqa: S603
    assert r.returncode == 0, r.stderr[-500:]
