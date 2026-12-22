"""Phase 6.7 / rule D5: end-to-end latency on the owner's TEST repository.

Creates N synthetic issues (written for this test, not copied from Godot) in the test repository at
spaced times, then measures for each one the time from the issue's `created_at` to the moment the
labels AND the comment exist, using GitHub's own timestamps (the comment's `created_at` and the
`labeled` events), so the clock of this PC does not enter the result. The report holds numbers and
issue numbers, no issue text.

Needs the stack running (poller + worker) and, in the environment or .env: GITHUB_WRITE_TOKEN,
GITHUB_OWNER, GITHUB_WRITE_REPOS. It refuses to run against any repository that is not in
GITHUB_WRITE_REPOS and owned by GITHUB_OWNER. Usage:
    python scripts/phase6/d5_latency.py --count 12 --spacing 50 --out eval/reports/d5_latency.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from typing import Any

import httpx
from dotenv import load_dotenv

API = "https://api.github.com"
MARKER = "<!-- issue-triage:report:v1 -->"

ISSUES: list[tuple[str, str]] = [
    (
        "Editor crashes when importing a glTF scene with skinned meshes",
        "Godot 4.3 stable, Windows 11, Vulkan (Forward+), NVIDIA GeForce RTX 3060.\n\n"
        "Steps: drag a .glb file with a skeleton into the FileSystem dock. The editor freezes "
        "for a few seconds and then closes. The output ends with:\n"
        'ERROR: Condition "!skin.is_valid()" is true.\n',
    ),
    (
        "AudioStreamPlayer pops when the stream loops on Android",
        "Godot 4.2.2, Android 13, Pixel 7. A short looping .ogg has an audible click at the loop "
        "point. The same project on desktop is fine. Audio bus has no effects.",
    ),
    (
        "RigidBody3D tunnels through thin StaticBody3D at high speed",
        "Godot 4.3, Linux, Godot Physics. A fast RigidBody3D (speed about 80) passes through a "
        "0.1 m thick wall even with continuous collision detection enabled.",
    ),
    (
        "TileMapLayer erase_cell does not update the navigation region",
        "4.3 stable. After calling erase_cell the NavigationServer2D still returns paths through "
        "the removed tile until the scene is reloaded.",
    ),
    (
        "GDScript: typed array of custom class reports a wrong type in the debugger",
        "Godot 4.2.1 on macOS 14. `var items: Array[Item] = []` shows as Array in the debugger "
        "but `items.get_typed_class_name()` returns Item. Parser error when passing it to a "
        "function expecting Array[Item] with `@export`.",
    ),
    (
        "Control node loses focus after the window is resized in a SubViewport",
        "Godot 4.3, Windows 10. A LineEdit inside a SubViewportContainer loses keyboard focus "
        "whenever the window is resized. Focus mode is set to All.",
    ),
    (
        "Shader compile error with an uniform array on the OpenGL compatibility renderer",
        "Godot 4.3, Compatibility renderer, Intel UHD 620, Ubuntu 24.04. A spatial shader with "
        "`uniform vec4 colors[8];` fails to compile: `ERROR: Uniform arrays are not supported`. "
        "It works on Forward+.",
    ),
    (
        "Export to Web fails with a missing template error on 4.3",
        "Godot 4.3 stable, Windows 11. Export > Web shows `No export template found at the "
        "expected path: web_release.zip`. Templates were installed through the editor.",
    ),
    (
        "AnimationTree transition does not reset when the state machine is restarted",
        '4.2.2. Calling `travel("Idle")` while already in Idle replays the transition '
        "from the last blend position. Expected the transition to stay put.",
    ),
    (
        "C#: signal declared in a generic base class is not connectable from the editor",
        "Godot 4.3 .NET, Windows 11. A [Signal] delegate declared in a generic base node class "
        "does not appear in the Node dock, so it cannot be connected without code.",
    ),
    (
        "InputMap action stays pressed after the gamepad is disconnected",
        "Godot 4.3, Windows 11, Xbox controller over Bluetooth. Holding a button and turning the "
        'controller off leaves Input.is_action_pressed("jump") true until another press.',
    ),
    (
        "Proposal: show a warning when a scene has a duplicate unique node name",
        "It is easy to end up with two nodes using the same `%Name` in one scene and the editor "
        "silently picks one. A warning in the scene tree dock would help.",
    ),
]


def parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--spacing", type=float, default=50.0, help="seconds between new issues")
    ap.add_argument("--wait", type=float, default=300.0, help="max seconds to wait per issue")
    ap.add_argument("--out", default="eval/reports/d5_latency.json")
    args = ap.parse_args()
    load_dotenv(".env")
    token = os.environ.get("GITHUB_WRITE_TOKEN", "")
    owner = os.environ.get("GITHUB_OWNER", "")
    repos = [r.strip() for r in os.environ.get("GITHUB_WRITE_REPOS", "").split(",") if r.strip()]
    if not token or not owner or len(repos) != 1:
        print(
            "need GITHUB_WRITE_TOKEN, GITHUB_OWNER and exactly one GITHUB_WRITE_REPOS",
            file=sys.stderr,
        )
        return 2
    repo = repos[0]
    if repo.split("/")[0].lower() != owner.lower():
        print("refusing: the test repository is not owned by GITHUB_OWNER", file=sys.stderr)
        return 2
    if args.count > len(ISSUES):
        print(f"at most {len(ISSUES)} issues", file=sys.stderr)
        return 2
    client = httpx.Client(
        base_url=API,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        timeout=30.0,
    )

    created: list[dict[str, Any]] = []
    for i in range(args.count):
        title, body = ISSUES[i]
        r = client.post(f"/repos/{repo}/issues", json={"title": title, "body": body})
        r.raise_for_status()
        d = r.json()
        created.append({"number": d["number"], "created_at": d["created_at"]})
        print(f"created #{d['number']} at {d['created_at']}", flush=True)
        if i + 1 < args.count:
            time.sleep(args.spacing)

    rows: list[dict[str, Any]] = []
    for c in created:
        n, t0 = c["number"], parse(c["created_at"])
        deadline = time.time() + args.wait
        row: dict[str, Any] = {"issue": n, "created_at": c["created_at"], "status": "timeout"}
        while time.time() < deadline:
            comments = client.get(f"/repos/{repo}/issues/{n}/comments").json()
            ours = [x for x in comments if MARKER in str(x.get("body", ""))]
            if ours:
                events = client.get(
                    f"/repos/{repo}/issues/{n}/events", params={"per_page": 100}
                ).json()
                labeled = [e for e in events if e.get("event") == "labeled"]
                comment_at = parse(ours[0]["created_at"])
                label_at = max((parse(e["created_at"]) for e in labeled), default=None)
                done = max(comment_at, label_at) if label_at else comment_at
                row.update(
                    status="ok",
                    comment_after_s=(comment_at - t0).total_seconds(),
                    labels_after_s=(label_at - t0).total_seconds() if label_at else None,
                    latency_s=(done - t0).total_seconds(),
                    labels=sorted(e["label"]["name"] for e in labeled),
                    our_comments=len(ours),
                )
                break
            time.sleep(5)
        rows.append(row)
        print(row, flush=True)

    ok = sorted(r["latency_s"] for r in rows if r["status"] == "ok")
    summary: dict[str, Any] = {"n": len(rows), "answered": len(ok), "repo": repo}
    if ok:
        summary |= {
            "median_s": statistics.median(ok),
            "p95_s": ok[min(len(ok) - 1, int(round(0.95 * (len(ok) - 1))))],
            "max_s": ok[-1],
            "min_s": ok[0],
        }
    out = {"summary": summary, "rows": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
