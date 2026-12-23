# The Oracle server: how it was set up (Phase 6.8)

A runbook written as it was done, so it can be repeated or read later. Every command ran from the owner's Windows laptop over SSH, except where it says "GitHub" or "OCI".

## 0. What we had and what that means
- **Machine:** Oracle Cloud Always Free `VM.Standard.A1.Flex`, 2 OCPU, 12 GB RAM, 64 GB boot volume, Ubuntu 24.04, public IP `150.136.77.204`, region `us-ashburn-1`.
- **A1 is ARM (aarch64), not x86.** This is the one fact that changed the plan. Our CI built `linux/amd64` images (the `ubuntu-latest` runner is x86), and an amd64 image does not run natively on ARM. Check with `uname -m` before anything else.
- **Two firewalls.** Oracle has the cloud firewall (the VCN *security list*, outside the machine) and the machine's own `iptables`. Both must allow a port. Out of the box only port 22 is allowed in both.

## 1. Install Docker and Git
Docker's own apt repository (not Ubuntu's older `docker.io` package), so Compose v2 and buildx come with it:
```
sudo apt-get install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt-get update && sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker ubuntu     # run docker without sudo after the next login
```
`$(dpkg --print-architecture)` prints `arm64` here, so apt picks the ARM packages by itself.

## 2. Open the ports (both firewalls)
We need 443 (the GitHub webhook, HTTPS) and 80 (Let's Encrypt proves we own the name by calling port 80 once).
- **Cloud firewall (OCI CLI).** The VM's network card sits in a subnet, and the subnet has a security list. `security-list update` *replaces* the whole rule list, so first read the current rules, append the new ones, then write the list back (otherwise the SSH rule would be removed):
  ```
  oci compute vnic-attachment list -c <tenancy> --instance-id <instance>   # find the VNIC
  oci network vnic get --vnic-id <vnic>                                    # find the subnet
  oci network subnet get --subnet-id <subnet>                              # find the security list
  oci network security-list get ...  > rules.json   # add tcp 80 and 443 from 0.0.0.0/0
  oci network security-list update --security-list-id <id> --ingress-security-rules file://rules.json
  ```
- **Machine firewall.** Insert the accept rule *before* the final REJECT rule (order matters in iptables) and save it so it survives a reboot:
  ```
  sudo iptables -I INPUT 5 -p tcp -m multiport --dports 80,443 -m state --state NEW -j ACCEPT
  sudo sh -c 'iptables-save > /etc/iptables/rules.v4'
  ```
Ports 8000 (the API), 5432 (Postgres) and 6379 (Redis) stay closed to the internet: Compose binds them to `127.0.0.1` only.

## 3. TLS with Caddy
Caddy is a web server that gets and renews a Let's Encrypt certificate by itself. It needs a *name*, not a bare IP. `150-136-77-204.sslip.io` is a free public DNS service that resolves a name containing an IP back to that IP, so no domain purchase is needed (a real domain can replace it later by changing one line).
```
sudo apt-get install -y caddy          # from Caddy's apt repository
sudo install -m 644 Caddyfile /etc/caddy/Caddyfile && sudo systemctl reload caddy
```
The Caddyfile (`deploy/server/Caddyfile` in this repository) forwards **only** `/webhook/github` and `/health` to the API on `127.0.0.1:8000`. `/triage`, `/ask` and `/metrics` have no login, so they are not reachable from the internet. Anything else gets a 404. `TRUST_PROXY=true` is set in the server's `.env` because the API now sits behind our own proxy (it then trusts `X-Forwarded-For` for the per-client rate limit).

## 4. Folder layout and the models
```
/home/ubuntu/triage/            (mode 700)
  deploy/                        the Compose file, deploy scripts, and .env (mode 600)
  data/interim/onnx/model_fp32.onnx
  data/interim/rag/{answers_tau.json, corpus.jsonl, emb_bge-base.npz, issue_docs.jsonl, issue_emb_bge-base.npz}
  data/interim/dedup/{minilm-ft-s42.pt, similar_index.npz}   the similar-issue search (2026-12-24)
```
The similar-issue search uses the fine-tuned MiniLM (`minilm-ft-s42.pt`, 91 MB) and an index of every issue in the dataset (`similar_index.npz`, about 100 MB: vectors, issue numbers and creation times, no text). Build the index on the laptop with `python scripts/phase6/build_similar_index.py` and copy both files with `tar | ssh tar` before the release that needs them: the `api` readiness check and the worker read them. **The index is static**: it runs to the dataset date (2026-12-13), and issues created later are not suggested until it is rebuilt and copied again. The older 4.4b files stay for the docs search and the MCP tool.
`docker-compose.yml` mounts `../data/interim` (relative to `deploy/`) read-only. The images hold code only (rule D3). Only the six files the service reads were copied, about 650 MB, streamed with `tar | ssh tar` (one connection, no temporary archive).

## 5. The server's `.env`
Built from the laptop's `.env` by a script that prints names only, never values, and copied with `scp` to `deploy/.env`, mode 600. Two values are generated fresh for the server: `POSTGRES_PASSWORD` and `WEBHOOK_SECRET` (random). `WATCH_REPOS=godotengine/godot,<test repo>`: Godot is polled read-only (shadow mode), and the test repository is the only place writes go (`GITHUB_WRITE_REPOS`, owner check in code).

## 6. CI builds ARM images
`release.yml` now runs the `image` job on `ubuntu-24.04-arm`, a native arm64 GitHub runner (free for public repositories). The alternative, building arm64 on the x86 runner with QEMU emulation, is several times slower for a torch image. `uv.lock` already contained an aarch64 wheel for CPU torch, so no dependency change was needed. Consequence: the image runs on arm64 only (not on the laptop's Docker Desktop, which is x86; local development still builds from the Dockerfile).

## 7. Letting GitHub deploy (the SSH key and the settings)
- A new SSH key pair used for nothing else: `ssh-keygen -t ed25519`. The public half was appended to the server's `~/.ssh/authorized_keys` with `no-port-forwarding,no-agent-forwarding,no-X11-forwarding` in front. The private half went straight into the GitHub secret `DEPLOY_SSH_KEY` (`gh secret set ... < key`) and the local copy was deleted.
- `DEPLOY_KNOWN_HOSTS` holds the server's host key from `ssh-keyscan`. Its fingerprint was compared with the one read from the server over the already-trusted SSH session (`ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`), so an impostor cannot be silently trusted. The job uses `StrictHostKeyChecking=yes`.
- Other settings: secrets `DEPLOY_HOST`, `DEPLOY_USER`; variable `DEPLOY_PATH=/home/ubuntu/triage/deploy`; environment `production`; and last, the variable `DEPLOY_ENABLED=true`.
- **Pulling the image:** the deploy job logs the *server* in to GHCR with the workflow's own `GITHUB_TOKEN` (permission `packages: read`), sent over SSH on stdin. That token dies when the job ends, so no long-lived registry token sits on the server.

## 8. GitHub webhook on the test repository
Created with `gh api repos/<owner>/<test repo>/hooks`: payload URL `https://150-136-77-204.sslip.io/webhook/github`, content type JSON, event `issues` only, secret = the server's `WEBHOOK_SECRET` (read on the server and piped, never displayed). Godot cannot get a webhook (not ours), so it stays on the poller.

## Day-to-day
```
ssh -i <key> ubuntu@150.136.77.204
cd ~/triage/deploy && docker compose --env-file .env ps
docker compose --env-file .env logs -f worker
bash deploy/rollback.sh <commit sha>          # one command back to an older image
```
After a reboot Docker starts the containers again (`restart: unless-stopped`); Caddy and the iptables rules persist.

## Monitoring: Prometheus and Grafana (Phase 7.2)
- **What runs:** two more containers in the same Compose file, `prometheus` (scrapes the app every 15 s, keeps 15 days) and `grafana` (dashboards). Both listen on `127.0.0.1` only, so nothing new is open to the internet (rule O7). The three application processes expose their own metrics inside the Compose network: the API on `/metrics` (port 8000), the worker on port 9101 and the poller on port 9102. Those two ports are not published to the host. The worker and the poller are separate processes from the API, which is why each serves its own registry.
- **Config in the repository:** `deploy/observability/` (`prometheus.yml`, `rules.yml`, Grafana datasource and dashboard providers) and the dashboards as JSON in `deploy/observability/dashboards/`, generated by `scripts/phase7/make_dashboards.py` (edit the short Python list, not the JSON). CI copies `deploy/observability` next to the Compose file; `deploy.sh` then starts both containers and sends Prometheus a reload signal (`kill -s HUP`) so a changed scrape config is picked up. A monitoring failure prints a warning but never rolls the application back.
- **Password:** `GRAFANA_ADMIN_PASSWORD` in the server's `.env` (generated on the server with `head -c 18 /dev/urandom | base64`, never printed). Compose refuses to start without it, on purpose, so Grafana can never come up with the default `admin` password.
- **Open Grafana from your PC (an SSH tunnel):**
  ```
  ssh -i <key> -N -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 ubuntu@150.136.77.204
  ```
  Leave that window open, then browse to http://localhost:3000 (user `admin`; read the password on the server with `grep GRAFANA_ADMIN_PASSWORD ~/triage/deploy/.env`) and http://localhost:9090 for raw Prometheus queries. `-L local:127.0.0.1:remote` forwards your PC's port to the server's own loopback, through the encrypted SSH connection, so the page is never on the public internet.
- **A trap that was avoided:** a Compose variable with `:?` (required) breaks the *whole* file when missing, so the server's `.env` and the laptop's `.env` both got the new variable before anything was deployed.

## Tracing: OpenTelemetry Collector and Tempo (Phase 7.3)
- **What a trace is:** a tree of timed steps (spans) that share one trace id. Here one trace follows an issue from the webhook (or the poller) through the queue and the worker to the GitHub write, even though those run in different processes at different times.
- **How the trace crosses the queue:** when the webhook or the poller enqueues a job, `JobQueue.enqueue` copies the current span's identity into the job as a `traceparent` field (the W3C Trace Context format: version, trace id, parent span id, flags) and the enqueue time. The worker reads it back, records a `queue.wait` span that starts at the enqueue time, and runs the job under a `worker.job` span whose parent is the enqueuing span. Both ends only ever see ids and a time, never issue text. With `TRACING=off` the field is simply not added.
- **Spans you will see in one trace:** `webhook.receive` (or `poller.enqueue`), `queue.wait`, `worker.job`, `ingest.fetch` (+ the GitHub GET as an httpx span), `triage.classify` (with `model.version`), `triage.extract`, `dup.search` (embedding and search in one call, so there is no separate `dup.embed`), the SQL insert, and `github.write` (+ its httpx calls). The API adds server spans for requests (not for `/health`, `/ready`, `/metrics`, which Prometheus polls).
- **Where it goes:** the app exports OTLP over HTTP to `otel-collector:4318` (inside the Compose network), the collector batches and forwards to `tempo:4317`, Grafana reads Tempo (datasource `Tempo`). Traces are kept 7 days. Nothing is published to the internet; Tempo's query port is on `127.0.0.1:3200` for the tunnel.
- **Look at a trace:** open Grafana through the SSH tunnel (see above), **Explore**, choose **Tempo**, query type **Search**, service `triage-worker` (or `triage-api`, `triage-poller`), run it, click a trace. Or paste a trace id.
- **Turning tracing off:** set `TRACING=off` in the server's `.env` and recreate the three services (`docker compose --env-file .env up -d api worker poller`). Used for the overhead measurement (rule O3).
- **Deliberate choices:** Redis is not auto-instrumented (the worker waits on Redis once a second, which would create about 86,000 spans a day; the queue hop is traced by hand as above). The poller's list calls are suppressed (a trace for every poll, mostly "304 Not Modified", would bury the real ones). Exceptions are recorded as a type name only, because an exception message can contain the issue text. Spans leave through a bounded background queue with a 3-second export timeout, so a slow or dead collector can lose spans but cannot slow or fail a job (rule O5).

## LLM tokens, cost and latency (Phase 7.4)
- **Where:** `src/triage/service/llm_obs.py` wraps the answer pipeline's model function. Around every call it makes an `llm.generate` span (provider, model, prompt version, purpose, input and output tokens, computed cost, finish reason; never the messages or the reply) and updates Prometheus: `llm_tokens_total{provider,direction,purpose}`, `llm_cost_usd_total{provider,purpose}`, `llm_requests_total{...,outcome}`, `llm_request_duration_seconds` and `llm_unpriced_requests_total`. The answer pipeline also gets a `rag.retrieve` span (query length, chunks, top score).
- **The cost is computed, not billed.** It is `input tokens x input price + output tokens x output price`, from `configs/llm_prices.json` (the wiro.ai list prices already recorded in `results.md`: $0.06 and $0.36 per million tokens). If the provider changes its prices the file must be edited; a model with no row adds no cost and is counted in `llm_unpriced_requests_total`, so a missing price shows up instead of looking like a free call. The `cost` field in the provider's reply is not used because it was sometimes empty.
- **Which endpoint:** only `/ask` calls the model (the rewrite of a follow-up question, and the answer). `/triage` and the worker never do, so the queue path costs nothing per issue.
- **Try it on the server** (`/ask` is not public, so run it on the machine itself; the question is a docs question, not issue text):
  ```
  curl -N -X POST http://127.0.0.1:8000/ask -H 'content-type: application/json' -d '{"message": "How do I connect a signal in GDScript?"}'
  ```
  then open the dashboard "Triage LLM: tokens, cost and latency" or query `llm_cost_usd_total` in Prometheus.

## Logs with trace ids: Loki (Phase 7.5)
- **What:** every log line of the api, worker and poller carries `trace_id=<32 hex>` (a dash outside a span), also in `docker logs`. The same lines are pushed to Loki (`LOKI_URL=http://loki:3100`, 7 days of retention, port 3100 on 127.0.0.1 only) by `src/triage/service/logs.py`. If Loki is down the lines are dropped, not waited for.
- **Find the logs of a trace:** in Grafana, Explore, choose Tempo, open the trace, click the logs button; or in Loki run `{service="triage-worker"} |= "<trace id>"`. From a log line, click the `trace_id` link to open the trace.
- **Privacy:** the application logs ids, counts and outcomes only; exceptions are shipped by type name, never the message or traceback. The canary test of Phase 7 covers the log lines of every container.

## Alerts: Prometheus rules, Alertmanager and Discord (Phase 7.6)
- **Flow:** Prometheus evaluates `observability/rules.yml` every 30 s and sends firing alerts to Alertmanager (`127.0.0.1:9093`), which groups them and posts to the Discord channel webhook. A resolved alert is posted too.
- **The webhook URL** is `ALERT_WEBHOOK_URL` in the server `.env` (mode 600). The Alertmanager container writes it to a file in memory at start; if it is empty the container logs `ALERT_WEBHOOK_URL not set` and alerts stay visible only in Prometheus and Grafana. After changing the value: `docker compose --env-file .env up -d --force-recreate alertmanager`. If the URL ever leaks, delete the webhook in Discord (channel, Integrations, Webhooks) and create a new one.
- **Test the rules** (no server needed): `docker run --rm --entrypoint promtool -v "$PWD/deploy/observability:/t:ro" prom/prometheus:v3.5.0 test rules /t/rules_test.yml`.
- **Fire one on purpose:** `docker compose --env-file .env stop worker`; within about 2 minutes `ProcessDown` arrives in Discord; `docker compose --env-file .env start worker` and the RESOLVED message follows.

## Live quality: the `monitor` service and the replay (Phase 8.2)
- **What it does:** the `monitor` container (same image, `python -m triage.monitor.live`) looks every 10 minutes for Godot issues that the service triaged and that have passed their label cutoff (3 days after creation plus 1 day of slack). For each it reads the issue's label events from GitHub (read-only, the read token), rebuilds the human labels with the same function the offline dataset uses, and stores the prediction and the truth in the `live_scores` table (label names only, 180 days). It then recomputes macro-F1 for areas and types over the last 7 and 30 days and serves them as gauges on port 9103 (Prometheus job `monitor`). Dashboard: "Triage quality: live against offline".
- **Which repositories:** the watched ones minus the ones in `GITHUB_WRITE_REPOS`. The test repository is never scored: its labels come from this project's own writer.
- **Two sources, never mixed:** `source="live"` is what the service triaged itself; `source="replay"` is recent, already labelled issues run through the model now. Replay fills the gap until enough live issues are old enough; it is not a prospective measurement.
- **Run a replay** (on the server, where the model is; about 4 s per issue; the issue text is read into memory and never stored):
  ```
  cd ~/triage/deploy
  docker compose --env-file .env run --rm --no-deps monitor python -m triage.monitor.replay --repo godotengine/godot --start 2026-10-01 --end 2026-12-15
  ```
  Re-running continues where it stopped (finished issues are skipped). It stops on a GitHub rate limit.
- **Numbers shown are withheld when the sample is small:** fewer than 30 scored issues hides the overall value, fewer than 10 true positives hides a class. A missing line means "too few", not zero.

## Limits and costs
- Always Free means no charge within the free allowance, but Oracle can reclaim idle Always Free instances (it watches CPU, network and memory use). A running poller keeps it busy.
- One server, no backups of Postgres, no alerting (Phase 7). Logs stay on the machine.
- The ARM CPU is not the laptop CPU: latencies measured here are the ones that count for the server, see `docs/results.md`.

## What happened on the first real deploy (lessons)
- The first CI push of the arm64 image failed with `unknown blob` at the last layer of `docker push`. Re-running only the failed job fixed it (`gh run rerun <id> --failed`). Registry errors like this are usually transient: retry once before changing anything.
- The deploy was started with `gh workflow run release.yml --ref main` after setting `DEPLOY_ENABLED=true`, because the merge itself had happened while the variable was still off.
- Check from outside the server, not only inside: `curl https://<name>/health` should answer, and `/triage` and `/metrics` should give 404.
- Git Bash on Windows rewrites arguments that look like Unix paths (`/home/ubuntu/...` became `C:/Program Files/Git/home/...` when setting the `DEPLOY_PATH` variable). Run such commands with `MSYS_NO_PATHCONV=1`.
- Test it live: `python scripts/phase6/d5_latency.py` creates issues in the test repository and times the answers (12 issues: median 5 s).

## Feedback page and the blind rating (Phase 8.5)

The `feedback` service publishes on `127.0.0.1:8090` of the server only; Caddy does not forward it.
From your own PC open a tunnel and then a browser:

    ssh -i <key> -N -L 8090:127.0.0.1:8090 ubuntu@150.136.77.204
    http://localhost:8090            review recent issues (approve, correct, flag)
    http://localhost:8090/rate       the blind rating: 100 seeded issues, model output hidden

Use `localhost:8090` or `127.0.0.1:8090` exactly (the page refuses any other Host header). The
healthcheck requests `/health` with a local Host header.
Report after rating (on the server, in `~/triage/deploy`):

    TAG=$(cat .deploy/current) IMAGE=ghcr.io/m-awwab-khan/issue-triage \
      docker compose --env-file .env run --rm --no-deps monitor python -m triage.feedback.report

`IMAGE` and `TAG` are needed: without them compose looks for `issue-triage:local`, which does not exist
on the server. (`.deploy/current` holds the deployed commit; check the path with `ls ~/triage/deploy/.deploy`.)

Stop the tunnel when done. Ratings and corrections hold labels and issue numbers, no text.
