# issue-triage

An end-to-end ML system that triages GitHub issues. It reads issues from a large open-source repository (`godotengine/godot`) and tries to: label them, extract version and system fields, find similar earlier issues, summarise long threads, and answer how-to questions from the docs with citations. It is a portfolio project, built phase by phase, with every result written down together with its limits.

It is not a product and it is not deployed. It runs locally, in shadow mode: it never writes to GitHub.

## What is in here

| Phase | What was built | Where to read the numbers |
|---|---|---|
| 0 | Issue ingestion into Postgres, a DVC-versioned dataset, time-based splits | `docs/results.md` (Phase 0 and 1 entries) |
| 1 | Classical baselines (TF-IDF with logistic regression, LightGBM) for type and area labels | `docs/results.md` |
| 2 | A multi-head ModernBERT (area, type, flags) trained on Kaggle GPUs, LoRA comparison, ONNX export, calibration | `docs/results.md`, `docs/model-cards/` |
| 3 | Duplicate detection (fine-tuned MiniLM), field extraction (rules versus a trained tagger), thread summarisation with a judge | `docs/results.md` ("Phase 3 CLOSED") |
| 4 | Retrieval over the Godot docs, grounded answers with citations and an abstain gate, an agent (evaluated and rejected), a FastAPI service with Postgres memory and SSE events, an MCP server | `docs/results.md` ("Phase 4 CLOSED") |
| 5 | An evaluation system: golden sets, a metric gate with written tolerances, prompt versioning (in progress) | `docs/results.md`, `docs/decisions.md` |

Phases 6 and later in `docs/PLAN.md` (deployment, observability, monitoring, a feedback loop) are not built.

## Results in short

Every number below comes from `docs/results.md`, which also records the split, dataset hash, run id or commit, and the limits. Intervals are 95% bootstrap intervals.

- **Area labels (28 areas, 2025 test period):** the ModernBERT model scores macro-F1 0.670 [0.657, 0.680], against 0.635 for a balanced logistic regression (paired difference +0.035 [+0.025, +0.045]). The type head (macro-F1 0.371) is weak and is not claimed to beat its baseline (0.360).
- **CPU latency missed its target:** the best int8 ONNX p95 is 624 ms per issue against a 100 ms goal. This is recorded as a miss.
- **Duplicates:** a fine-tuned MiniLM first stage raised MRR from 0.416 to 0.496 on 700 held-out 2025 queries; rerankers were evaluated and rejected.
- **Field extraction:** widened rules reach exact micro-F1 0.829 on 150 fresh issues whose reference labels were made by a model, not by a person. A ModernBERT tagger trained on the rules' labels did not beat them (0.776).
- **Docs answers:** on held-out questions the pipeline answered 75.5% of answerable questions and declined 98.6% of questions the docs cannot answer; every shown answer passes a programmatic citation check. Answer quality is model-judged; no human rated it. On real bug reports it answers 23% and retrieval is the bottleneck (page-level MRR about 0.2).
- **An agent was built and rejected:** a LangGraph planner with tools was worse than the plain pipeline (answer rate 0.687 against 0.755) and about 9 times slower, so it is not used.
- **Service and tools:** follow-up questions rewritten with conversation memory find the right source far more often (0.833 against 0.133, 30 held-out follow-ups). The MCP server exposes five read-only tools and matched the project's own model code on 100 of 100 issues.
- **Prompt injection** was tested at four layers (answers, the agent, stored conversation history, the summary tool). Counts and upper bounds are in `docs/results.md`; with samples of 10 to 40 an observed zero still leaves an upper bound of about 7% to 26%, and a guard test with a model that obeys every instruction shows real gaps (11 of 40 attacks get through a rule-based guard).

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

## Evaluation system

`triage eval` has three tiers. Tier 1 uses only public or synthetic inputs and is deterministic, so it can run on every pull request. Tier 2 (`triage eval all`) needs the private data and the models. Tier 3 (`triage eval live`) also calls the model service and costs money. A gate compares a report with the last release (`eval/release.json`) using written tolerances (`eval/tolerances.yaml`); a metric that drops beyond its tolerance, or a suite that is missing, fails. Model-judged metrics gate only if the judge has been shown to agree with human ratings, and today none has. Prompts are registered with a version and a hash (`eval/prompt_hashes.json`); changing a prompt without a new version fails the check. The design, the tolerances and the reasons are in `docs/decisions.md` ("Phase 5 design").

## Repository layout

```
src/triage/
  ingest/ data/ eda/ features/ train/ models/ eval/   data, baselines, metrics
  nn/ dedup/ ner/ threads/                            Phase 2 and 3 models and tools
  rag/ agent/ serve/ mcp_server/                      Phase 4: answers, agent, service, MCP
  evalsys/ prompts.py                                 Phase 5: suites, gate, prompt registry
configs/            label mapping, training and evaluation settings
eval/               golden sets, tolerances, release baseline, prompt record
scripts/            one script per experiment step (phase0 ... phase5)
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
- CI (GitHub Actions) runs lint, tests and the tier 1 evaluation gate on every pull request; there is no deployment, authentication or monitoring yet (Phase 6).

## Documents

- `docs/PLAN.md`: the plan and the status of every step
- `docs/decisions.md`: every decision that changed the plan, newest first, with reasons and alternatives
- `docs/results.md`: every result with its split, hashes and limits
- `docs/mcp.md`: setting up the MCP server
- `docs/dvc-remote.md`: the DVC remote
- `docs/model-cards/`: the model card of the ModernBERT classifier

## Licence

No licence has been chosen yet, so by default all rights are reserved. Add a `LICENSE` file before reusing the code.
