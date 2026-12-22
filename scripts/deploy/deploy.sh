#!/usr/bin/env bash
# Deploy one image tag (a commit SHA). Usage: deploy.sh <tag>
# If the new tag does not become healthy, the previous tag is restored and the script fails, so a
# bad release does not stay up. See lib.sh for the environment.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$here/lib.sh"

tag="${1:?usage: deploy.sh <tag>}"
prev="$(current_tag)"

if apply_tag "$tag"; then
  record "$tag" "$prev"
  apply_monitoring || echo "warning: monitoring did not start (the application is deployed)" >&2
  echo "deployed $tag (previous: ${prev:-none})"
  exit 0
fi

echo "deploy of $tag failed" >&2
if [ -n "$prev" ] && [ "$prev" != "$tag" ]; then
  echo "restoring $prev" >&2
  if apply_tag "$prev"; then
    echo "restored $prev" >&2
  else
    echo "RESTORE FAILED: services are down, intervene" >&2
  fi
fi
exit 1
