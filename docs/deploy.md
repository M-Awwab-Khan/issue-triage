# Deploying the service (Phase 6.6)

Status: the images are built (arm64) and pushed to GHCR by CI. The server is an Oracle Ampere A1 machine; how it was set up, step by step, is in [oracle-server.md](oracle-server.md). Whether a push to `main` deploys is stated in `docs/results.md`, not here. Until you set `DEPLOY_ENABLED` to `true` the deploy job is skipped, and nothing here claims that a push to `main` deploys.

## What CI does
- Every pull request that touches the image (Dockerfile, dependencies, `src/`, `configs/`, `deploy/`, the deploy scripts) builds the image and runs `scripts/phase6/check_image.py` on it (rule D3). It pushes nothing and has no secrets.
- Every push to `main` builds, checks and pushes `ghcr.io/<owner>/issue-triage:<commit sha>`. There is no `latest` tag: each deployment names the commit it runs.
- The `deploy` job runs only on `main`, only when the repository variable `DEPLOY_ENABLED` is exactly `true`, and in the `production` environment (add required reviewers there if you want a manual approval).

## Server setup (once)
1. A Linux host with Docker and the Compose plugin, a user for deployment, and a folder, for example `/srv/issue-triage`.
2. In that folder: a `.env` with the variable names from `.env.example` (real values, file mode 600), and the models copied to `../data/interim` relative to the Compose file (the label model and the two issue and docs indexes); `docker-compose.yml` mounts them read-only.
3. Log the server in to GHCR with a token that can only read packages: `echo <token> | docker login ghcr.io -u <user> --password-stdin` (a classic token with `read:packages`, created for this purpose; it lives on the server, not in GitHub).
4. Put a TLS reverse proxy in front of `127.0.0.1:8000` (not built here) and set `TRUST_PROXY=true` only behind your own proxy.

## GitHub settings (once)
- Secrets: `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY` (a key used only for this), `DEPLOY_KNOWN_HOSTS` (the output of `ssh-keyscan <host>` checked against the host's real fingerprint; the job refuses unknown hosts).
- Variables: `DEPLOY_PATH` (the folder above) and, last, `DEPLOY_ENABLED=true`.

## Deploy and roll back by hand
```
bash scripts/deploy/deploy.sh <commit sha>     # pulls, starts, waits for healthy; restores the previous tag if the new one is not healthy
bash scripts/deploy/rollback.sh <commit sha>   # redeploys an earlier tag (no argument: the recorded previous tag)
```
The scripts record the current and previous tag in `.deploy/`. Both need the services `api`, `worker` and `poller` to become `healthy` on the requested tag; otherwise they fail.

## What is not covered
Database migrations (the tables are created on start and only ever added to), backups of Postgres, TLS, a log shipper and alerts (Phase 7).
