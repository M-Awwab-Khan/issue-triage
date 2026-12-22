"""Phase 7.3 / rule O3: tracing overhead, measured on the server (run it there with python3).

One job at a time is put on the Redis stream for an existing issue of the test repository; the
worker's `triage_job_duration_seconds` histogram (read straight from the worker's metrics port
before and after) gives that single job's duration. Blocks alternate between tracing on and tracing
off (`TRACING=off`, the worker container is recreated at each switch and three unmeasured warm-up
jobs run first), so slow drift of the machine or of GitHub hits both modes alike.

It also reads the engine time (`total_ms` in the worker log line of each job), the part of the job
that carries the three step spans. Reports medians and the difference; it decides nothing.

    python3 overhead.py --repo OWNER/REPO --issues 38,39,40 --blocks 4 --per-block 8
Modes: `on`, `off`, and `down` (rule O5): tracing on but the exporter points at a closed port of the
collector, so every export fails; the collector itself is not touched.
    python3 overhead.py --repo OWNER/REPO --issues 38,39 --modes on,down,on,down --per-block 8
Needs: docker compose in ~/triage/deploy, the worker running, `.deploy/current` holding the tag.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path

DEPLOY = Path.home() / "triage" / "deploy"
IMAGE = "ghcr.io/m-awwab-khan/issue-triage"


def sh(cmd: str, env: dict[str, str] | None = None) -> str:
    e = {**os.environ, **(env or {})}
    return subprocess.run(  # noqa: S602 (fixed commands, no user input)
        cmd, shell=True, check=True, capture_output=True, text=True, cwd=DEPLOY, env=e
    ).stdout


def compose_env() -> dict[str, str]:
    return {"IMAGE": IMAGE, "TAG": (DEPLOY / ".deploy" / "current").read_text().strip()}


def worker_ip() -> str:
    return sh(
        "docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' deploy-worker-1"
    ).strip()


def read_hist(ip: str) -> tuple[float, int]:
    text = urllib.request.urlopen(f"http://{ip}:9101/metrics", timeout=5).read().decode()  # noqa: S310
    s = float(re.search(r"^triage_job_duration_seconds_sum (\S+)", text, re.M).group(1))  # type: ignore[union-attr]
    c = int(float(re.search(r"^triage_job_duration_seconds_count (\S+)", text, re.M).group(1)))  # type: ignore[union-attr]
    return s, c


def push(repo: str, number: int) -> None:
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    stamp = f"bench-{uuid.uuid4().hex[:8]}"
    sh(
        f"docker exec deploy-redis-1 redis-cli XADD triage:jobs '*' repo {repo} issue_number {number} "
        f"source_stamp {stamp} created_at {now} source bench"
    )


def one_job(ip: str, repo: str, number: int) -> float:
    s0, c0 = read_hist(ip)
    push(repo, number)
    deadline = time.time() + 90
    while time.time() < deadline:
        s1, c1 = read_hist(ip)
        if c1 > c0:
            return s1 - s0
        time.sleep(0.05)
    raise RuntimeError("job did not finish in 90 s")


OVERRIDE = "o5.override.yml"


def start_worker(mode: str) -> str:
    env = compose_env() | ({"TRACING": "off"} if mode == "off" else {})
    files = ""
    if mode == "down":
        (DEPLOY / OVERRIDE).write_text(
            "services:\n  worker:\n    environment:\n"
            "      OTEL_EXPORTER_OTLP_ENDPOINT: http://otel-collector:4399\n"
        )
        files = f"-f docker-compose.yml -f {OVERRIDE} "
    sh(f"docker compose {files}--env-file .env up -d --no-deps --force-recreate worker", env)
    last = ""
    for _ in range(120):
        time.sleep(1)
        try:
            ip = worker_ip()
            read_hist(ip)
            return ip
        except Exception as e:  # noqa: BLE001 (still starting)
            last = type(e).__name__
    raise RuntimeError(f"worker did not come up ({last})")


def error_jobs(ip: str) -> int:
    text = urllib.request.urlopen(f"http://{ip}:9101/metrics", timeout=5).read().decode()  # noqa: S310
    m = re.search(r'^triage_worker_jobs_total\{outcome="error"\} (\S+)', text, re.M)
    return int(float(m.group(1))) if m else 0


def engine_ms(since: str) -> list[float]:
    log = sh(f"docker logs deploy-worker-1 --since {since} 2>&1")
    return [float(m) for m in re.findall(r"job ok .* total_ms=([0-9.]+)", log)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--issues", required=True)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--modes", default="", help="e.g. on,down,on,down (overrides --blocks)")
    ap.add_argument("--per-block", type=int, default=8)
    a = ap.parse_args()
    issues = [int(x) for x in a.issues.split(",")]
    order = a.modes.split(",") if a.modes else ["on", "off"] * a.blocks
    kinds = sorted(set(order))
    jobs: dict[str, list[float]] = {m: [] for m in kinds}
    eng: dict[str, list[float]] = {m: [] for m in kinds}
    errors: dict[str, int] = dict.fromkeys(kinds, 0)
    k = 0
    for block, mode in enumerate(order):
        ip = start_worker(mode)
        for _ in range(3):  # warm-up (the first job loads the models), not measured
            one_job(ip, a.repo, issues[k % len(issues)])
            k += 1
        since = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        for _ in range(a.per_block):
            jobs[mode].append(one_job(ip, a.repo, issues[k % len(issues)]))
            k += 1
        eng[mode] += engine_ms(since)
        errors[mode] += error_jobs(ip)
        print(f"block {block} mode={mode} done", flush=True)
    start_worker("on")  # leave the server as deployed: tracing on, collector reachable
    (DEPLOY / OVERRIDE).unlink(missing_ok=True)
    out: dict[str, object] = {}
    for m in kinds:
        out[m] = {
            "n": len(jobs[m]),
            "job_median_ms": round(statistics.median(jobs[m]) * 1000, 1),
            "job_mean_ms": round(statistics.mean(jobs[m]) * 1000, 1),
            "engine_n": len(eng[m]),
            "engine_median_ms": round(statistics.median(eng[m]), 1) if eng[m] else None,
            "error_jobs": errors[m],
        }
    base = "off" if "off" in kinds else "on"
    other = [m for m in kinds if m != base]
    for m in other:
        d = statistics.median(jobs[m]) * 1000 - statistics.median(jobs[base]) * 1000
        out[f"job_median_diff_ms_{m}_vs_{base}"] = round(d, 1)
        out[f"job_median_diff_pct_{m}_vs_{base}"] = round(
            100 * d / (statistics.median(jobs[base]) * 1000), 2
        )
    out["raw_job_ms"] = {m: [round(x * 1000, 1) for x in jobs[m]] for m in jobs}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
