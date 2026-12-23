#!/usr/bin/env bash
# Shared by deploy.sh and rollback.sh (Phase 6.6, rule D7). Sourced, not run.
#
# Environment (all optional):
#   IMAGE           image name without the tag      (default: issue-triage)
#   COMPOSE_DIR     folder holding docker-compose.yml (default: the repository's deploy/)
#   ENV_FILE        file Compose reads for variables  (default: $COMPOSE_DIR/.env)
#   SKIP_PULL=1     do not pull (a local Docker host with images already built)
#   HEALTH_TIMEOUT  seconds to wait for the services to be healthy (default 300)
set -euo pipefail

SERVICES=(api worker poller)
COMPOSE_DIR="${COMPOSE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../deploy" && pwd)}"
ENV_FILE="${ENV_FILE:-$COMPOSE_DIR/.env}"
export IMAGE="${IMAGE:-issue-triage}"
STATE_DIR="$COMPOSE_DIR/.deploy"

compose() {
  docker compose -f "$COMPOSE_DIR/docker-compose.yml" --env-file "$ENV_FILE" "$@"
}

# Start (or switch) the application services on one tag, then wait until they are healthy and
# really running that tag. Returns non-zero when they are not.
apply_tag() {
  local tag="$1"
  export TAG="$tag"
  if [ -z "${SKIP_PULL:-}" ]; then
    compose pull "${SERVICES[@]}"
  fi
  compose up -d --no-build "${SERVICES[@]}"
  wait_healthy "$tag"
}

# Monitoring (Prometheus, Grafana) is started after the app and does not decide success: a
# monitoring failure is reported, never a reason to roll the application back.
apply_monitoring() {
  # A changed bind-mounted config file does not make Compose recreate a container, so the services
  # are recreated when the checksum of the observability files differs from the last deploy's.
  local sumfile="$STATE_DIR/observability.sha" now old=""
  now="$(find "$COMPOSE_DIR/observability" -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
  [ -f "$sumfile" ] && old="$(cat "$sumfile")"
  if [ "$now" != "$old" ]; then
    compose up -d --force-recreate monitor feedback alertmanager loki tempo otel-collector prometheus grafana || return 1
    mkdir -p "$(dirname "$sumfile")" && printf '%s\n' "$now" >"$sumfile"
  else
    compose up -d monitor feedback alertmanager loki tempo otel-collector prometheus grafana || return 1
  fi
  compose kill -s HUP prometheus >/dev/null 2>&1 || true # pick up a changed scrape config
}

wait_healthy() {
  local tag="$1" deadline=$((SECONDS + ${HEALTH_TIMEOUT:-300}))
  while [ "$SECONDS" -lt "$deadline" ]; do
    local ok=1
    for svc in "${SERVICES[@]}"; do
      local cid status image
      cid="$(compose ps -q "$svc" | head -n1)"
      if [ -z "$cid" ]; then ok=0; break; fi
      status="$(docker inspect -f '{{.State.Health.Status}}' "$cid" 2>/dev/null || echo none)"
      image="$(docker inspect -f '{{.Config.Image}}' "$cid" 2>/dev/null || echo none)"
      if [ "$status" != "healthy" ] || [ "${image##*:}" != "$tag" ]; then ok=0; break; fi
    done
    if [ "$ok" = 1 ]; then return 0; fi
    sleep 5
  done
  echo "services are not healthy on tag $tag after ${HEALTH_TIMEOUT:-300}s" >&2
  return 1
}

current_tag() { cat "$STATE_DIR/current" 2>/dev/null || true; }

record() {  # record <new current> <previous>
  mkdir -p "$STATE_DIR"
  printf '%s\n' "$1" >"$STATE_DIR/current"
  if [ -n "${2:-}" ]; then printf '%s\n' "$2" >"$STATE_DIR/previous"; fi
}
