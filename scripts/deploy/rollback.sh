#!/usr/bin/env bash
# Redeploy a previous tag. Usage: rollback.sh <tag>   (one command, as promised in rule D7)
# With no argument it goes back to the recorded previous tag.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$here/lib.sh"

tag="${1:-$(cat "$STATE_DIR/previous" 2>/dev/null || true)}"
[ -n "$tag" ] || { echo "usage: rollback.sh <tag> (no previous tag is recorded)" >&2; exit 2; }
cur="$(current_tag)"

if apply_tag "$tag"; then
  record "$tag" "$cur"
  echo "rolled back to $tag (was: ${cur:-none})"
else
  echo "rollback to $tag failed" >&2
  exit 1
fi
