"""Phase 5.2: `triage eval ...` (list, ci, all, gate, prompts, privacy)."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

from triage import prompts
from triage.evalsys import gate, privacy, suites_builtin, suites_tier1, suites_tier2
from triage.evalsys.report import REGISTRY, build_report, provenance, run_suites

REPORTS = Path("eval/reports")
TIER_REPORTS = ["eval/reports/tier2_latest.json", "eval/reports/tier3_latest.json"]
RELEASE = Path("eval/release.json")
TOLERANCES = Path("eval/tolerances.yaml")
WATCH = Path("eval/watch.yaml")
SYNTHETIC_PII = "eval/golden/synthetic_pii.json"  # the only file allowed to hold fake PII

_ = (suites_builtin, suites_tier1, suites_tier2)  # importing them registers their suites


def add_parser(sub: Any) -> None:
    ev = sub.add_parser("eval", help="evaluation suites, the metric gate and the prompt record")
    es = ev.add_subparsers(dest="eval_cmd", required=True)
    es.add_parser("list", help="list the registered suites")
    for name, hlp in (
        ("ci", "tier 1 suites (no private data)"),
        ("all", "tiers 1 and 2 (needs data and models)"),
        ("live", "tiers 1 to 3 (also calls the model service: costs money)"),
    ):
        p = es.add_parser(name, help=hlp)
        p.add_argument("--out", type=Path, default=None)
        p.add_argument("--only", action="append", help="run only this suite (repeatable)")
    g = es.add_parser("gate", help="compare a report with the last release")
    g.add_argument("--report", type=Path, required=True)
    g.add_argument("--release", type=Path, default=RELEASE)
    g.add_argument("--tolerances", type=Path, default=TOLERANCES)
    g.add_argument("--require-clean", action="store_true")
    g.add_argument("--base", help="git ref: also require a tier-2 report when watched paths change")
    g.add_argument("--summary-file", type=Path, help="write the Markdown table here too")
    g.add_argument("--base-release", type=Path, help="release.json of the base branch")
    g.add_argument("--base-tolerances", type=Path, help="tolerances.yaml of the base branch")
    g.add_argument(
        "--accept-baseline-change",
        action="store_true",
        help="allow edits to existing release or tolerance entries (the CI label)",
    )
    rl = es.add_parser("release", help="write the gated metrics of a report into release.json")
    rl.add_argument("--report", type=Path, required=True)
    rl.add_argument("--release", type=Path, default=RELEASE)
    rl.add_argument("--tolerances", type=Path, default=TOLERANCES)
    pr = es.add_parser("prompts", help="check the prompt record against the code")
    pr.add_argument("--record", type=Path, default=suites_builtin.PROMPT_RECORD)
    pr.add_argument("--base-file", type=Path, help="the record on the base branch (append-only)")
    pr.add_argument("--register", action="store_true", help="append the current versions")
    es.add_parser("privacy", help="scan eval files and workflows for personal data and secrets")


def onnx_identity() -> dict[str, str]:
    """The sha256 of the label model file, so a tier 2 report names the exact model it scored."""
    import hashlib

    from triage.mcp_server.labels import onnx_path

    path = onnx_path()
    if not path.exists():
        return {}
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return {"label_model_onnx_sha256": h.hexdigest()}


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _changed(base: str) -> list[str]:
    r = subprocess.run(  # noqa: S603, S607 - fixed arguments, git from PATH
        ["git", "diff", "--name-only", f"{base}...HEAD"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    return [x for x in r.stdout.splitlines() if x.strip()]


def run(args: argparse.Namespace) -> int:
    cmd = args.eval_cmd
    if cmd == "list":
        for name, (tier, _fn) in REGISTRY.suites.items():
            print(f"tier {tier}  {name}")
        return 0
    if cmd in ("ci", "all", "live"):
        tier = gate.REPORT_TIERS[cmd]
        extra = onnx_identity() if tier >= 2 else {}
        report = build_report(cmd, run_suites(REGISTRY, tier, args.only), provenance(extra))
        names = {"ci": "ci_latest.json", "all": "tier2_latest.json", "live": "tier3_latest.json"}
        out = args.out or (REPORTS / names[cmd])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
        for name, s in report["suites"].items():
            detail = s.get("metrics") if s["status"] == "ok" else s.get("reason")
            print(f"{name:28s} {s['status']:8s} {detail}")
        print(f"report written to {out}")
        # a broken suite always fails the command; a skipped one fails it only for tier 1, where
        # everything must run (tier 2 and 3 suites may need files that are not on this machine)
        bad = [
            n
            for n, s in report["suites"].items()
            if s["status"] == "error" or (cmd == "ci" and s["status"] != "ok")
        ]
        return 1 if bad else 0
    if cmd == "gate":
        tol = yaml.safe_load(args.tolerances.read_text(encoding="utf-8")) or {}
        release = _load(args.release)
        notes: list[str] = []
        if args.base_release and args.base_tolerances:
            base_rel = _load(args.base_release)
            base_tol = yaml.safe_load(args.base_tolerances.read_text(encoding="utf-8")) or {}
            notes = gate.baseline_changes(base_rel, release, base_tol, tol)
            if not args.accept_baseline_change:  # held to the base branch's baseline
                release, tol = gate.effective_baseline(base_rel, release, base_tol, tol)
        res = gate.compare(_load(args.report), release, tol, args.require_clean)
        if notes and not args.accept_baseline_change:
            res.problems += [f"baseline edited without acceptance: {n}" for n in notes]
        elif notes:
            print("baseline edits accepted by label:", "; ".join(notes))
        if args.base and WATCH.exists():
            watch = yaml.safe_load(WATCH.read_text(encoding="utf-8")) or {}
            why = gate.report_required(_changed(args.base), watch.get("paths") or [], TIER_REPORTS)
            if why:
                res.problems.append(why)
        text = gate.table(res)
        print(text)
        if args.summary_file:
            args.summary_file.write_text(text + "\n", encoding="utf-8")
        return 0 if res.passed else 1
    if cmd == "release":
        rep = _load(args.report)
        tol = yaml.safe_load(args.tolerances.read_text(encoding="utf-8")) or {}
        flat, _ = gate.flatten(rep)
        keep = {k: v for k, v in flat.items() if k not in set(tol.get("advisory") or [])}
        missing = [k for k in keep if k not in (tol.get("metrics") or {})]
        if missing:
            print("no tolerance written for:", ", ".join(missing))
            return 1
        old = _load(args.release) if args.release.exists() else {}
        merged = {**(old.get("metrics") or {}), **keep}  # keep what this report did not run
        out = {
            "note": "Metric values of the last release; see eval/tolerances.yaml. Written by "
            "`triage eval release`; a change to this file is visible in the pull request.",
            "commit": rep["provenance"]["commit"],
            "measured_on_dirty_tree": bool(rep["provenance"].get("dirty")),
            "metrics": dict(sorted(merged.items())),
        }
        args.release.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(f"{len(keep)} metrics written to {args.release}")
        return 0
    if cmd == "prompts":
        record = suites_builtin.load_record(args.record)
        if args.register:
            cur = prompts.current()
            for name, c in cur.items():
                have = record.setdefault(name, {})
                if c["version"] in have and have[c["version"]] != c["sha256"]:
                    print(f"{name} {c['version']}: changed text under the same version; bump it")
                    return 1
                have[c["version"]] = c["sha256"]
            args.record.parent.mkdir(parents=True, exist_ok=True)
            args.record.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
            print(f"record written to {args.record}")
            return 0
        problems = prompts.verify(record)
        if args.base_file and args.base_file.exists():
            problems += prompts.append_only(_load(args.base_file), record)
        for p in problems:
            print("PROBLEM:", p)
        print("prompt record OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    if cmd == "privacy":
        roots = [Path("eval"), Path(".github")]
        problems = privacy.scan_paths(roots, allow=[SYNTHETIC_PII])
        problems += [f"tracked file under data/: {x}" for x in privacy.tracked_data_files()]
        for p in problems:
            print("PROBLEM:", p)
        print("no personal data found" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    return 2
