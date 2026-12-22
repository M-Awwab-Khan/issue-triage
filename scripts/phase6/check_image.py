"""Phase 6.5 / rule D3: inspect a built image. Usage: python scripts/phase6/check_image.py IMAGE

Checks (all must hold, exit 1 otherwise):
- it runs as a non-root user;
- its file list outside installed packages has no `.env`, no `*.onnx`, no `data/` content, no key
  or certificate file (matches inside site-packages are counted and printed, not failed);
- its configured environment has no secret-shaped value (names such as *_TOKEN, *_KEY, *_SECRET,
  *PASSWORD with a non-empty value; a token prefix such as ghp_/github_pat_/sk-);
- it declares a health check.
Prints the size and the number of files. Reads the image only; it does not start it.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

FORBIDDEN_PATH = re.compile(
    r"(^|/)\.env($|\.)|\.onnx$|(^|/)data/(interim|raw|processed|external)/|\.pem$|\.key$|id_rsa|\.p12$"
)
SECRET_NAME = re.compile(r"(TOKEN|KEY|SECRET|PASSWORD|PASSWD)", re.I)
# Public material that is not a secret: the CA bundle that ships with the OS image, and the
# python base image's GPG_KEY (the 40-hex fingerprint of the key that signs Python releases).
PUBLIC_PATH = re.compile(
    r"^(etc/ssl/certs/|usr/share/ca-certificates/|usr/lib/ssl/|etc/ca-certificates)"
)
PUBLIC_ENV = {"GPG_KEY": re.compile(r"^[0-9A-F]{40}$")}
SECRET_VALUE = re.compile(r"(ghp_|gho_|github_pat_|sk-|xox[bp]-|AKIA)[A-Za-z0-9_\-]{8,}")


def run(*args: str) -> bytes:
    return subprocess.run(args, check=True, capture_output=True).stdout  # noqa: S603


def main(image: str) -> int:
    info = json.loads(run("docker", "image", "inspect", image))[0]
    cfg = info["Config"]
    problems: list[str] = []

    user = cfg.get("User", "")
    if user in ("", "0", "root"):
        problems.append(f"runs as root (User={user!r})")
    if not cfg.get("Healthcheck"):
        problems.append("no HEALTHCHECK")
    for item in cfg.get("Env") or []:
        name, _, value = item.partition("=")
        if name in PUBLIC_ENV and PUBLIC_ENV[name].match(value):
            continue
        if (SECRET_NAME.search(name) and value) or SECRET_VALUE.search(value):
            problems.append(f"secret-shaped environment entry: {name}")

    cid = run("docker", "create", image).decode().strip()
    try:
        tar = subprocess.run(  # noqa: S603
            ["docker", "export", cid],  # noqa: S607
            check=True,
            capture_output=True,
        ).stdout
    finally:
        run("docker", "rm", cid)
    listing = (
        subprocess.run(  # noqa: S603, S607
            ["tar", "-tf", "-"],  # noqa: S607
            input=tar,
            check=True,
            capture_output=True,  # noqa: S607
        )
        .stdout.decode("utf-8", "replace")
        .splitlines()
    )
    matches = [p for p in listing if FORBIDDEN_PATH.search(p)]
    # Files inside installed packages are third-party (the onnx package ships test models, certifi
    # ships cacert.pem); the rule is about OUR files, so they are counted and shown, not failed.
    third_party = [p for p in matches if "/site-packages/" in p or PUBLIC_PATH.match(p)]
    bad = [p for p in matches if p not in set(third_party)]
    problems += [f"forbidden file: {p}" for p in bad[:20]]

    print(f"image {image}")
    print(f"  size: {info['Size'] / 1e6:.0f} MB, files: {len(listing)}, user: {user or 'root'}")
    print(
        f"  third-party files matching the patterns (site-packages and the OS CA bundle, not failed): {len(third_party)}"
    )
    print(f"  healthcheck: {'yes' if cfg.get('Healthcheck') else 'no'}")
    for p in problems:
        print(f"  PROBLEM: {p}")
    print("  OK" if not problems else "  FAILED")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
