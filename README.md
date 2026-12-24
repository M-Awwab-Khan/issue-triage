# issue-triage

An end-to-end ML system that triages GitHub issues. It reads issues from a large open-source repository (`godotengine/godot`) and tries to: label them, extract version and system fields, find similar earlier issues, summarise long threads, and answer how-to questions from the docs with citations. It is a portfolio project, built phase by phase, with every result written down together with its limits.

It is not a product. It runs in shadow mode on a small server: it reads `godotengine/godot` read-only and never writes to it. It writes labels and comments only to a sandbox repository owned by the author, where a signed webhook and a poller trigger it.

## What is in here

| Phase | What was built | Where to read the numbers |
|---|---|---|
| 0 | Issue ingestion into Postgres, a DVC-versioned dataset, time-based splits | `docs/results.md` (Phase 0 and 1 entries) |
| 1 | Classical baselines (TF-IDF with logistic regression, LightGBM) for type and area labels | `docs/results.md` |
| 2 | A multi-head ModernBERT (area, type, flags) trained on Kaggle GPUs, LoRA comparison, ONNX export, calibration | `docs/results.md`, `docs/model-cards/` |
| 3 | Duplicate detection (fine-tuned MiniLM), field extraction (rules versus a trained tagger), thread summarisation with a judge | `docs/results.md` ("Phase 3 CLOSED") |
| 4 | Retrieval over the Godot docs, grounded answers with citations and an abstain gate, an agent (evaluated and rejected), a FastAPI service with Postgres memory and SSE events, an MCP server | `docs/results.md` ("Phase 4 CLOSED") |
| 5 | An evaluation system: golden sets, a metric gate with written tolerances, prompt versioning; CI blocks a merge that fails it | `docs/results.md`, `docs/decisions.md` |
| 6 | A service (queue, worker, poller, signed webhook, shadow results table), a Docker image built by CI and deployed on an Oracle arm64 server | `docs/results.md` (Phase 6 entries), `docs/oracle-server.md` |
| 7 | Observability: traces, metrics, logs, four dashboards, alerts delivered to a chat channel | `docs/results.md` ("Phase 7 roll-up") |
| 8 | Live quality scoring, drift checks, a burst alert, a feedback page with a blind rating, one retraining cycle | `docs/results.md` ("Phase 8 roll-up") |

The last open item in `docs/PLAN.md` is the write-up (Phase 9), which this README is part of.

## Results in short

Every number below comes from `docs/results.md`, which also records the split, dataset hash, run id or commit, and the limits. Intervals are 95% bootstrap intervals.

- **Area labels (28 areas, 2025 test period):** the ModernBERT model scores macro-F1 0.670 [0.657, 0.680], against 0.635 for a balanced logistic regression (paired difference +0.035 [+0.025, +0.045]). The type head (macro-F1 0.371) is weak and is not claimed to beat its baseline (0.360).
- **CPU latency missed its target:** the best int8 ONNX p95 is 624 ms per issue against a 100 ms goal. This is recorded as a miss.
- **Duplicates:** a fine-tuned MiniLM first stage raised MRR from 0.416 to 0.496 on 700 held-out 2025 queries; rerankers were evaluated and rejected. **It serves the "similar earlier issues" suggestions since 2026-12-24** (before that, off-the-shelf bge-base over a smaller index did). On the same 700 queries the served path gives MRR 0.496, against 0.067 for the old path (mostly because the old index lacked most known duplicates) and 0.419 for bge-base over the same full index (paired difference +0.076 [+0.054, +0.097]).
- **Field extraction:** widened rules reach exact micro-F1 0.829 on 150 fresh issues whose reference labels were made by a model, not by a person. A ModernBERT tagger trained on the rules' labels did not beat them (0.776).
- **Docs answers:** on held-out questions the pipeline answered 75.5% of answerable questions and declined 98.6% of questions the docs cannot answer; every shown answer passes a programmatic citation check. Answer quality is model-judged; no human rated it. On real bug reports it answers 23% and retrieval is the bottleneck (page-level MRR about 0.2).
- **An agent was built and rejected:** a LangGraph planner with tools was worse than the plain pipeline (answer rate 0.687 against 0.755) and about 9 times slower, so it is not used.
- **Service and tools:** follow-up questions rewritten with conversation memory find the right source far more often (0.833 against 0.133, 30 held-out follow-ups). The MCP server exposes five read-only tools and matched the project's own model code on 100 of 100 issues.
- **Prompt injection** was tested at four layers (answers, the agent, stored conversation history, the summary tool). Counts and upper bounds are in `docs/results.md`; with samples of 10 to 40 an observed zero still leaves an upper bound of about 7% to 26%, and a guard test with a model that obeys every instruction shows real gaps (11 of 40 attacks get through a rule-based guard).

- **Deployment (Phase 6):** on the sandbox repository, a new issue was triaged in a median of 5 s through the signed webhook (p95 6 s, max 11 s, 12 of 12 triaged; synthetic issues from one author). There is **no latency number for Godot yet**. A push to `main` builds an arm64 image and deploys it; the automatic restore after a failed deploy was shown on local Docker only, not on the real server.
- **Observability (Phase 7):** a trace runs from the webhook to the GitHub write (13 of 13 complete traces); no issue text was found in traces, metrics or logs in the canary runs. Stopping the worker produced an alert in the chat channel after 80 s. The tracing-overhead rule was **not met** in its official run (+9.2%; later runs -4.8% and +4.9%, noise as large as the effect).
- **Live quality (Phase 8):** the live scoring code reproduces the offline scores exactly (difference 0.0 on 9,034 area-labelled test issues). On a replay of 939 recent Godot issues, the 30-day area macro-F1 is 0.6715 [0.559, 0.706] (181 issues), inside the range the model had on same-size offline windows (0.614 to 0.755). This is a replay, not live traffic: the first live scores arrive from 2026-12-26.
- **Drift and bursts (Phase 8):** body length of incoming issues drifted from 2026-09 (population stability index 0.27 to 0.33) with no visible loss of quality. The drift test fails one power check (a surge in one rare area is mostly missed). A plain "28-day mean + 2 sd" burst alert caught 7 of 7 real events in 2025-2026 with 1.28 false alarms a month; no learned detector beat it, so that is what runs. None of these alerts has fired live yet.
- **Label correctness (Phase 8):** the owner labelled 100 issues blind. The model and the maintainers disagree with the owner by similar amounts (area micro-F1 0.752 [0.701, 0.806] for the model, 0.775 [0.729, 0.818] for the maintainers), so some of the offline error is label noise.
- **Retraining (Phase 8):** one cycle trained a challenger on issues to 2026-09-30 and compared it with the served model on 797 later issues. Area macro-F1 +0.014 [-0.011, +0.035], type macro-F1 -0.029 [-0.099, +0.011]: the promotion rule was not met, so it was **not promoted**. Its area precision@1 and micro-F1 were higher (not part of the rule, so not used to override it). The pipeline is scripts and a runbook, not a scheduler.

Negative results are kept next to their baselines on purpose. The full list of rules that were not met is in the "Phase 4 CLOSED" entry.

## Architecture

```
GitHub issues ──> Postgres ──> DVC dataset (raw, processed; private, not in git)
                                   │
              ┌────────────────────┼─────────────────────────────┐
              ▼                    ▼                             ▼
     classifiers (Phase 1-2)   duplicates, fields,        docs corpus (godot-docs, pinned commit)
     ONNX multi-head model     summaries (Phase 3)           │ chunks, BM25 / dense retrieval
              │                    │                         ▼
              │                    │              answer pipeline: retrieve ─ abstain gate ─
              │                    │              generate ─ citation check ─ guard (fail closed)
              ▼                    ▼                         │
        MCP server (stdio, read-only tools)        FastAPI service: SSE events,
                                                    Postgres conversation memory (30-day retention)

evaluation system (Phase 5): golden sets ─ suites ─ report with provenance ─ metric gate

serving (Phases 6-8), shadow mode:
  GitHub webhook (signed) + poller ─> Redis queue ─> worker (triage pipeline) ─> Postgres results
                                                          │                          │
        OpenTelemetry ─> Tempo / Prometheus / Loki ─> Grafana, Alertmanager ─> chat  │
        monitor: live scoring, drift, burst watch <───────────────────────────────────┘
        feedback page (SSH tunnel only): review and blind rating
```

## Quick start

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), and Docker for Postgres. Most of the data is private and is not in this repository, so a fresh clone can run the tests and the public evaluation suites but cannot reproduce the trained models or the real-issue results.

```bash
uv sync
cp .env.example .env        # names only; fill in your own values, never commit .env
uv run pytest               # tests; the ones that need Postgres or private data skip themselves
uv run ruff check src tests scripts && uv run mypy src
```

Public evaluation suites (no private data, about 30 seconds). They need the docs corpus, rebuilt from the pinned `godot-docs` commit:

```bash
mkdir -p data/external/godot-docs && cd data/external/godot-docs
git init -q && git remote add origin https://github.com/godotengine/godot-docs.git
git fetch --depth 1 origin a272665d44635ec24da0d73835198b3273c58053 && git checkout -q FETCH_HEAD
cd ../../.. && uv run python scripts/phase4/build_corpus.py
uv run triage eval ci        # run the tier 1 suites
uv run triage eval gate --report eval/reports/ci_latest.json   # compare with eval/release.json
```

The service and the MCP server need the private files described in `docs/mcp.md` and a `WIRO_API_KEY`:

```bash
uv run uvicorn --factory triage.serve.app:default_app --host 127.0.0.1   # SSE service
claude mcp add issue-triage --scope local -- <path-to-python> -X utf8 -m triage.mcp_server   # see docs/mcp.md
```

## Screenshots

Taken on 2026-12-24 from the running server (Grafana over an SSH tunnel, last 6 hours). They show what the system looks like; the numbers are in `docs/results.md`.

**One trace from the webhook to the GitHub write** (sandbox repository; 18 spans, 2.95 s; the GitHub write is the longest bar):

![A trace from the webhook to the GitHub write](docs/img/trace-webhook-to-github.png)

**Live against offline quality.** The quality lines come from a replay of 939 recent Godot issues, not from live traffic; the two drift panels say "No data" because the 14-day window holds fewer than 100 issues so far:

![Quality dashboard](docs/img/grafana-quality.png)

**Service health** (every target scraped; the warnings panel is empty because nothing warned in that window):

![Service dashboard](docs/img/grafana-service.png)

**Queue, jobs and latency**, with the worker and poller log (the log shows repository names and HTTP status, no issue text):

![Ingest dashboard](docs/img/grafana-ingest.png)

**What the model predicts** (suggested areas, predicted type, confidence, abstentions):

![Model dashboard](docs/img/grafana-model.png)

**The feedback page** (reachable only through an SSH tunnel). The issue title and body are replaced by a placeholder in this image; the page itself shows them:

![Feedback page](docs/img/feedback-review.png)

Not shown: the LLM cost dashboard (it shows zero model calls in that window) and the alert messages in the chat channel.

## Evaluation system

`triage eval` has three tiers. Tier 1 uses only public or synthetic inputs and is deterministic, so it can run on every pull request. Tier 2 (`triage eval all`) needs the private data and the models. Tier 3 (`triage eval live`) also calls the model service and costs money. A gate compares a report with the last release (`eval/release.json`) using written tolerances (`eval/tolerances.yaml`); a metric that drops beyond its tolerance, or a suite that is missing, fails. Model-judged metrics gate only if the judge has been shown to agree with human ratings, and today none has. Prompts are registered with a version and a hash (`eval/prompt_hashes.json`); changing a prompt without a new version fails the check. The design, the tolerances and the reasons are in `docs/decisions.md` ("Phase 5 design").

## Repository layout

```
src/triage/
  ingest/ data/ eda/ features/ train/ models/ eval/   data, baselines, metrics
  nn/ dedup/ ner/ threads/                            Phase 2 and 3 models and tools
  rag/ agent/ serve/ mcp_server/                      Phase 4: answers, agent, service, MCP
  evalsys/ prompts.py                                 Phase 5: suites, gate, prompt registry
  service/ monitor/ feedback/                         Phases 6-8: queue and worker, live quality, drift, feedback page
configs/            label mapping, training and evaluation settings
eval/               golden sets, tolerances, release baseline, prompt record
deploy/             Compose stack, observability config (rules, dashboards), server scripts
scripts/            one script per experiment step (phase0 ... phase8)
notebooks/          the Kaggle training notebooks
docs/               PLAN.md, decisions.md, results.md, model cards, setup pages
showcase/           a static site that explains the project (not deployed; see showcase/README.md)
tests/
```

## Data and privacy

The raw issue data is public text from GitHub but contains usernames, emails and logs, so the local copy is kept private: `data/` is git-ignored, DVC tracks it with a private remote, and nothing derived from issue text is committed except aggregate numbers. Text sent to model services is scrubbed first (the scrubber masks emails, tokens, IP addresses, home paths and usernames; names written in prose are not found). Secrets live in `.env` or the environment and are never printed. The project never writes to the target repository.

## Limits to keep in mind

- Several reference sets were written by a model and read through, not corrected, by a person (field extraction, the question sets); this is stated wherever those numbers appear.
- The model judge was not shown to agree with human ratings on faithfulness, so judged scores are advisory.
- Small samples: many injection and follow-up tests have 10 to 40 cases.
- Third-party model and service terms (the language model service, Azure embeddings, the base models) have not been reviewed for any use beyond evaluation; check them before reusing this work. Summaries of such terms in the docs were produced by an AI assistant.
- CI (GitHub Actions) runs lint, tests and the tier 1 evaluation gate on every pull request; a change to a watched model path also needs a refreshed tier 2 report made locally, because CI has no private data.
- The similar-issue index is static (every issue up to 2026-12-13): newer issues cannot be suggested until it is rebuilt by hand, and the quality number is for duplicate queries on one repository.
- One server, one author, one target repository. The system has only triaged the sandbox repository and a replay of Godot issues; it has no prospective quality number on Godot yet.
- No authentication beyond the webhook signature and the SSH tunnel to the dashboards and the feedback page; there is no user-facing traffic.
- Label correctness was rated by one person on 100 issues; the drift and burst alerts are tested on history and replays, not seen firing live.

## Documents

- `docs/PLAN.md`: the plan and the status of every step
- `docs/decisions.md`: every decision that changed the plan, newest first, with reasons and alternatives
- `docs/results.md`: every result with its split, hashes and limits
- `docs/mcp.md`: setting up the MCP server
- `docs/oracle-server.md`: the server, the deploy, the dashboards and how to reach them
- `docs/dvc-remote.md`: the DVC remote
- `docs/model-cards/`: the model card of the ModernBERT classifier

## Licence

No licence has been chosen yet, so by default all rights are reserved. Add a `LICENSE` file before reusing the code.
