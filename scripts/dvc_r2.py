"""Run a `dvc` command with the Cloudflare R2 credentials from `.env` (never printed, never stored).

DVC's S3 backend reads AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY from the environment, while this
project keeps the R2 values in `.env` under R2_* names (see `.env.example`). This wrapper loads `.env`,
maps the names for the child process only, and runs dvc with your arguments:

    python scripts/dvc_r2.py push -r r2 clean
    python scripts/dvc_r2.py pull -r r2 clean
    python scripts/dvc_r2.py status -c -r r2

On Kaggle or Colab, set the same four R2_* names as secrets or environment variables and run this
script the same way. The bucket must stay private: it holds issue text.
"""

from __future__ import annotations

import os
import subprocess
import sys

from dotenv import load_dotenv

REQUIRED = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")


def main() -> int:
    load_dotenv()
    missing = [k for k in REQUIRED if not os.environ.get(k)]
    if missing:
        print(f"missing in the environment or .env: {', '.join(missing)}", file=sys.stderr)
        return 2
    env = os.environ.copy()
    env["AWS_ACCESS_KEY_ID"] = env["R2_ACCESS_KEY_ID"]
    env["AWS_SECRET_ACCESS_KEY"] = env["R2_SECRET_ACCESS_KEY"]
    env.setdefault("AWS_DEFAULT_REGION", "auto")  # R2 has no regions; "auto" is its placeholder
    cmd = [sys.executable, "-m", "dvc", *sys.argv[1:]]  # arguments come from the person running it
    return subprocess.run(cmd, env=env, check=False).returncode  # noqa: S603


if __name__ == "__main__":
    sys.exit(main())
