# Issue Triage: project plan and reference

The single reference for this project. Read it before starting any phase, and update it when a decision changes. Results go in [results.md](results.md) and decisions in [decisions.md](decisions.md); this file says what to build and how to judge it.

Written 2026-12-13. Target repository chosen 2026-12-13: `godotengine/godot` (see [decisions.md](decisions.md)).

---

## 1. Why this project exists

Job applications in December 2026 for AI/ML engineer roles kept asking for things Awwab had studied but couldn't point to in his own work. This project is designed to close those gaps in one coherent system, going from raw data all the way to monitored production.

| Gap from the postings | Where this project covers it |
|---|---|
| Trained classification, NER, summarization models | Phases 1, 2, 3 |
| Fine-tuning with defensible numbers (LoRA, before/after metrics) | Phase 2 |
| Reranking in a RAG pipeline | Phases 3, 4 |
| Experiment tracking and LLMOps tools (MLflow, LangSmith/Langfuse, W&B) | Phases 1, 2, 5, 7 |
| Monitoring beyond logs: dashboards, alerts, owned cost/latency/quality metrics | Phases 7, 8 |
| Anomaly detection | Phase 8 |
| A real MCP server | Phase 4 |
| Agent evaluation and human feedback loops | Phases 5, 8 |
| Streaming, memory and guardrails in a named project | Phase 4 |
| Deployment, CI/CD, containers | Phase 6 |

**The rule that matters most:** a line goes on the CV only when the thing is built, and every number on the CV comes from `results.md`. No claim is written ahead of the work.

---

## 2. What the system does

An ML system that triages new GitHub issues for a large open-source repository. For each new issue it:

1. **Classifies** it: type and area/component labels. On the chosen repo (godot) the type set is bug, enhancement, discussion, documentation, because feature requests live in a separate proposals repo.
2. **Extracts** structured fields from free text: version, OS, component, error message (NER).
3. **Finds duplicates** among existing issues.
4. **Summarizes** long threads.
5. **Drafts an answer** from the repository's own docs and past resolved issues, with citations.

It runs in two modes:

- **Shadow mode** on the real target repo. It reads public issues, predicts, and stores predictions. It **never** comments, labels or writes anything on a repository it doesn't own.
- **Active mode** only on a test repository Awwab owns, where it may label and comment, so the full loop can be demonstrated.

Shadow mode is also the evaluation story: maintainers label issues days later, so every prediction eventually gets real ground truth. That is what makes live accuracy, drift and retraining measurable, which most portfolio projects can't show.

### Non-goals

- Not a product for maintainers to adopt (no outreach, no bot on others' repos).
- Not a general chatbot.
- Not training an LLM. LLMs are used through APIs or small open models; the trained models are the classifiers, NER, embeddings and reranker work.

---

## 3. Choosing the target repository (Phase 0 decision)

Candidates: `microsoft/vscode`, `kubernetes/kubernetes`, `pytorch/pytorch`, `facebook/react`, `home-assistant/core`.

Pick by these criteria, and write the choice in `decisions.md`:

| Criterion | Why |
|---|---|
| High volume: 10+ new issues a day (relaxed from 20+ on 2026-12-13; no candidate with clean labels reached 20) | Enough live data for monitoring and anomaly detection |
| Stable, consistent label taxonomy over the last 2–3 years | Time-based splits stay meaningful |
| Labels mostly applied by **humans** | Bot-applied labels poison the ground truth (see pitfalls) |
| Issue templates with fields (version, OS) | Free silver labels for NER (Phase 3) |
| Explicit duplicate marking (a `duplicate` label or "Duplicate of #N") | Training and evaluation pairs for duplicate detection |
| Public docs repository | The RAG corpus (Phase 4) |

**Check before committing:** VS Code already runs its own ML triage bot, and Kubernetes labels arrive through Prow commands (a bot applies a human's `/kind bug`). For each candidate, pull label events from the timeline API and measure what share of labels came from bots versus humans, and whether bot labels were later corrected. Prefer a repo where you can separate the two.

**Also check, before committing (added after the first candidates failed these):** (1) whether issue templates apply labels at creation (`labels:` in the template front matter), so the label is just the template the author picked; (2) whether an area/type label is recoverable from a form field in the body (compare how often the label name appears in the body against a shuffled-body baseline); (3) whether relay accounts (e.g. `rustbot`, Prow) hide human intent. Scripts: `scripts/phase0/`. Outcome and evidence: [decisions.md](decisions.md), [results.md](results.md).

---

## 4. Architecture

```
                 GitHub (target repo, shadow)        GitHub (own test repo, active)
                          │ webhooks / polling                 ▲ labels, comments
                          ▼                                    │
   ┌───────────────── ingest worker ──────────────────┐        │
   │ fetch issue + timeline → validate → Postgres raw │        │
   └──────────────────────────┬───────────────────────┘        │
                              ▼                                │
                    queue (Redis) ──► triage worker ───────────┤
                                       │  classify (ONNX)      │
                                       │  extract (NER)        │
                                       │  duplicates: embed → pgvector (rerank dropped: 3.3)
                                       │  summarize / draft answer (LLM + RAG agent)
                                       ▼
                     Postgres + pgvector: issues, predictions, embeddings,
                     feedback, delayed labels, model + prompt versions
                              │
         ┌────────────────────┼─────────────────────────┐
         ▼                    ▼                         ▼
   FastAPI (REST + SSE)   MCP server (same tools)   feedback UI (approve/correct)
         │
   OpenTelemetry ─► Collector ─► Tempo/Jaeger (traces), Prometheus (metrics), Loki (logs)
   Langfuse (LLM traces, prompts, cost)            Grafana (dashboards + alerts)

   Offline: DVC datasets · MLflow (runs, registry) · eval suites in CI · scheduled retraining
```

---

## 5. Stack

Defaults, chosen to match what postings ask for and what runs on a laptop with no GPU. Change any of them through `decisions.md`.

| Concern | Default | Notes |
|---|---|---|
| Language | Python 3.12, `uv` for environments and lockfile | |
| Data | GitHub GraphQL + REST (timeline events), Postgres (raw JSONB + tables), Parquet snapshots | |
| Data versioning | DVC, remote on S3-compatible storage (DigitalOcean Spaces, Oracle Object Storage, Cloudflare R2) or local | |
| Validation | Pandera | |
| Classical ML | scikit-learn, LightGBM | |
| Deep learning | PyTorch, Hugging Face Transformers, PEFT (LoRA), sentence-transformers | |
| GPU | Kaggle notebooks (free T4/P100, about 30 h/week) or Colab | Train there, log to MLflow, pull artifacts back |
| Experiment tracking | MLflow (tracking + model registry), self-hosted | Optionally W&B for training curves |
| Serving models | ONNX Runtime, int8 quantization | CPU inference |
| Vector search | pgvector, plus Postgres full-text search for hybrid retrieval | |
| Reranker | cross-encoder, e.g. `BAAI/bge-reranker-base` | |
| LLM | Gemini or Groq API (free tiers), behind one interface so the provider can change | |
| Agent | LangGraph, Postgres checkpointer for memory | |
| MCP | official MCP Python SDK (FastMCP) | |
| API | FastAPI, Server-Sent Events for streaming | |
| Queue and workers | Redis + a worker library (arq or RQ) | |
| Annotation | Label Studio (self-hosted) for gold sets | |
| Orchestration | Prefect, or scheduled GitHub Actions | |
| Observability | OpenTelemetry SDK + Collector, Prometheus, Grafana, Tempo or Jaeger, Loki, Langfuse | |
| Drift | Evidently | |
| Containers and CI/CD | Docker, Docker Compose, GitHub Actions, GHCR | k3s optional later |
| Hosting | One VPS (DigitalOcean, Oracle Cloud free tier, Hetzner), about 4 GB RAM | Grafana Cloud free tier if RAM is tight |
| Quality | ruff, mypy or pyright, pytest | |

---

## 6. Suggested repository layout

```
issue-triage/
  AGENTS.md  CLAUDE.md  README.md
  docs/        PLAN.md  results.md  decisions.md  model-cards/  diagrams/
  configs/     one YAML per experiment and service
  data/        DVC-tracked (raw/, interim/, processed/); never committed to git
  notebooks/   EDA and error analysis only; logic lives in src/
  src/triage/
    ingest/    GitHub client, incremental sync, timeline/label events
    data/      schemas, cleaning, label mapping, splits
    features/  text normalization, template parsing
    models/    baseline, transformer, ner, embeddings, reranker
    train/     training entry points (CLI)
    eval/      metrics, golden sets, LLM judge, reports
    rag/       chunking, indexing, hybrid search
    agent/     LangGraph graph, tools, guardrails, memory
    mcp/       MCP server
    serve/     FastAPI app, workers, GitHub App webhook
    monitor/   delayed-label join, drift, anomaly detection, alerts
    obs/       OpenTelemetry setup, metrics definitions
  tests/       unit, integration, eval (marked so CI can gate on them)
  deploy/      docker compose files, grafana dashboards (JSON), prometheus rules, otel collector config
  .github/workflows/
```

---

## 7. Phases

Each phase ends with something that runs and can be demonstrated. Record numbers in `results.md` at the end of every phase.

If time runs short, the minimum path that still tells the whole story is **0 → 1 → 2 → 6 → 7**, then 8.

### Phase 0: Data

**Goal:** a clean, versioned, validated dataset, and the facts about it that shape every later decision.

Tasks:
- GitHub client with authentication, rate-limit handling (back off on 403/429 and respect the reset headers), and incremental sync by `updated_at`.
- For each issue store: title, body, author association, created/closed times, state, labels **and the timeline of label events (who added which label, when)**, comments, linked duplicates.
- Raw JSON into Postgres; cleaned tables; Parquet snapshots tracked by DVC.
- Pandera schemas, run on every load.
- **Label mapping:** collapse the repo's raw labels into a stable target set (for example 4 types + top 15–25 areas, the rest as "other"). Keep the mapping in a versioned file. Labels get renamed over time; map the old names.
- **Ground truth rule:** the label for an issue is its human-applied label as of N days after creation (N = 3 days provisionally, from the godot latency check; confirm with the label-latency analysis below). Exclude or flag bot-applied labels.
- EDA notebook answering:
  - class balance per target;
  - **label latency:** how long after creation each label appears (median, p90). This sets the delay for live evaluation in Phase 8;
  - how often labels change after first being set;
  - body length, template usage, code blocks, non-English share;
  - daily issue volume, weekly seasonality, spikes around releases;
  - how many duplicates are marked, and how.

Done when: `dvc repro` rebuilds the dataset from raw; schemas pass; the EDA answers are in `results.md`; target repo and label mapping are in `decisions.md`.

Pitfalls:
- **Leakage:** features may use only what existed **at creation time**: title, body, author association. Never later comments, labels, assignees, close state, or edited bodies (use the original body if available, or note the limitation).
- Bot accounts: filter by `[bot]` suffix and known bot logins, both as issue authors and as label actors.
- Pull requests come back from the issues API too; drop them.

### Phase 1: Classical baseline

**Goal:** honest baselines that every later model must beat.

Tasks:
- **Time-based split:** train on the oldest issues, validate on the next period, test on the most recent (for example train ≤ month M, val M+1–M+2, test M+3–M+4). Never a random split: random splits leak future vocabulary and overstate accuracy.
- Trivial baselines: majority class, and keyword rules.
- TF-IDF (word + character n-grams) with logistic regression; LightGBM on TF-IDF + simple features.
- Areas: multi-label (one-vs-rest), reported as macro-F1 (primary), micro-F1 and precision@1. **Area is the primary target** (decisions.md, 2026-12-14); type is multi-class and stays as a second task, with bug vs non-bug reported next to its own baselines.
- Class imbalance: class weights; compare with and without.
- Every run in MLflow: params, metrics, confusion matrix, the dataset's DVC hash, git commit.
- A training CLI (`triage train baseline --config configs/baseline.yaml`).

Metrics: macro-F1 (primary, for areas and for types), per-class precision/recall, PR curves, precision@1 for areas.

Done when: test-set numbers are in `results.md` with the MLflow run IDs, and the error analysis notes the top confusions.

### Phase 2: Deep learning and fine-tuning

**Goal:** a fine-tuned transformer classifier that beats the baseline, with numbers you can defend in detail. The primary comparison is the area task (balanced logistic regression: macro-F1 0.655 on the pooled validation folds, 0.635 on the test period); a type head is trained and compared against the type baseline (balanced logistic regression, C = 1: 0.379 on validation, 0.360 on the test period) as well. See decisions.md, Phase 1 complete.

Tasks:
- Models to compare: DistilBERT or ModernBERT-base, and DeBERTa-v3-small. Input: title + body, truncated (try head+tail truncation for long bodies).
- **"System One" arm (fast, single-pass decision models).** A System One model reads the text and a set of typed questions once and returns a calibrated probability for each allowed answer, with no generated tokens. Our triage tasks are exactly that: type, areas, regression and crash flags. Three entries, all scored against the same bar (area macro-F1 0.655, paired interval above 0) and the same type bar:
  1. **Own multi-head encoder:** ModernBERT-base or DeBERTa-v3-small with a type head, an area head (multi-label) and flag heads on one shared encoder, so one forward pass answers every question. This is the main contender and the one that must meet the CPU latency target.
  2. **Open decision model fine-tuned with LoRA:** Liquid AI's `d1-omni-600M` (and `d1-3B` only as an accuracy ceiling), measured for CPU latency; if it is too slow it becomes a comparison or a teacher for entry 1 (only if its licence allows training on its outputs).
  3. **Zero-shot decision model, no training** (d1 with our label set as the typed questions): a "how far without our data" baseline, kept in every comparison.
  Before using any open decision model, verify on its primary model card: the licence (Liquid's LFM Open License v1.0 is reported to limit commercial use by larger companies; sources disagree), the real parameter count (sources disagree: about 3B, or about 587M with vision and audio encoders), and whether it can be fine-tuned and distilled. Do not use the unaffiliated community Jev clones (some are distilled from a closed model's outputs, which may breach its terms). The category is described in the "Small Heads, Strong Decisions" study (arXiv 2611.15592; check it before quoting numbers). Vendor speed claims (8 ms per decision on an RTX 4090) are not CPU numbers; measure p95 on our CPU target.
- **Write one training loop yourself in plain PyTorch** (data loader, loss, optimizer, scheduler, evaluation, early stopping, checkpointing) before using the HF `Trainer`. Interviews ask about this.
- **Full fine-tuning vs LoRA (PEFT):** compare macro-F1, trainable parameters, training time, GPU memory, and adapter size. Try LoRA rank 8/16/32.
- Imbalance: weighted cross-entropy or focal loss; for multi-label, BCE with per-label thresholds tuned on validation.
- **Calibration:** reliability diagram, ECE, temperature scaling. The product uses calibrated confidence to decide when to auto-label and when to abstain ("auto-label only where precision ≥ 0.9 on validation"). Report coverage at that precision.
- Error analysis: 100 test errors read by hand, grouped by cause (ambiguous issue, wrong ground truth, truncated text, non-English…).
- Export to ONNX, int8 dynamic quantization; compare F1 and CPU latency (p50/p95, batch 1 and batch 16) before and after.
- Register the model in the MLflow registry with a model card (`docs/model-cards/`): data, metrics, limits, intended use.

Done when: the transformer beats the Phase 1 baseline on the same test split (or `results.md` explains plainly why it doesn't), the full-vs-LoRA table is filled in, and the quantized ONNX model runs on CPU within the latency budget (p95 under 1,000 ms per issue at 4 threads, batch 1, served asynchronously; relaxed from the original 100 ms after measurement, see decisions.md 2026-12-17). The System One arm table (own multi-head encoder, d1 with LoRA, d1 zero-shot: macro-F1 with paired intervals, parameters, CPU p95) is filled in, with the licence and size checks recorded.

### Phase 3: NLP extras: duplicates, summarization, NER

**Status: DONE (2026-12-19).** All three components are measured against baselines; see results.md, "Phase 3 CLOSED", for the roll-up and the "Done when" check. Several pre-registered rules were not met and are reported as such.

**Goal:** three NLP components, each with a baseline, a metric table in `results.md` and a stated limit. Order: duplicates, then NER, then summarization. The plan rests on the data facts below (measured on the cleaned layer and the raw payloads, 2026-12-17).

**Data facts that shape the plan**
- Duplicate pairs: 1,575 in the dataset (union of `ClosedEvent.duplicateOf` and `MarkedAsDuplicateEvent`, seen from both sides in 751), ordered by creation time (the later issue is the query). By query date: 814 before 2024-07, 54 from 2024-07 to 2024-12, 707 from 2025-01. Median gap to the original 138 days, p90 about 1,000 days, so a query must search every earlier issue. 200 originals have more than one duplicate (max 13): a hit means any known duplicate. Many real duplicates were never marked, so recall is a lower bound and a same-area "hard negative" may be an unmarked duplicate.
- Template: "System information" is in 99% of issues from 2022, "Tested versions" in 99% from 2024 (6% in 2023); about 8,600 issues since 2023 and all issues before 2021 lack it.
- Comments: about 291,000 in total, not stored; 30% of issues have 5 or more, 10% have 10 or more (about 6,500 issues). Raw text contains usernames and emails.

**Duplicate detection (retrieval + reranking)** (PRs 3.1 to 3.4)
- 3.1 Pair builder, time split (train: query before 2024-01, validation: 2024, test: from 2025-01), as-of-query corpus (candidates created strictly before the query, never the query itself), evaluation harness (recall@1/5/10, MRR, bootstrap over queries, any known duplicate counts as a hit) and baselines: TF-IDF cosine and BM25. Report the unmarked-duplicate caveat.
- 3.2 Zero-shot bi-encoders (`bge-small`, `all-MiniLM`; one larger model as a ceiling) with exact search offline. Load the vectors into pgvector only to check that approximate search matches exact search (Postgres in Docker Compose; the full stack stays in Phase 6).
- 3.3 Cross-encoder rerank of the top 50: recall and MRR with and without it, and the added CPU p50/p95 per query. **Result (2026-12-18):** both zero-shot cross-encoders lowered MRR and were over the latency budget, so there is no reranker in the duplicate path unless 3.4 changes that (decisions.md, results.md).
- 3.4 Optional: contrastive fine-tune of the bi-encoder (hard negatives from the same area) on the training pairs, on Kaggle. Rule fixed in advance: it counts only if the paired interval against zero-shot is above 0 on the test pairs. The validation set is small, so no fine selection on it. **Result (2026-12-18):** the rule was met (seed 42 paired MRR +0.080 [0.058, 0.102], seeds 43 and 44 agree, gain holds on test queries whose groups were unseen in training); the fine-tuned MiniLM is the duplicate first stage (decisions.md, results.md).

**NER (version, OS, renderer/GPU, error message, component)** (PRs 3.5 to 3.8)
- 3.5 Entity schema and silver extractor: version, OS and renderer/GPU from the template fields; error message from Godot's own `ERROR:` and `SCRIPT ERROR:` lines; component = Godot class or API name from a public class list (dictionary match). Report coverage per year.
- 3.6 Gold set: 200 issues, **labelled by a model and read through by Awwab in Label Studio on 2026-12-19, no edits (decisions.md 2026-12-18)** (the plan was hand annotation by Awwab), drawn mostly from issues without the template (pre-2021 and non-template later); a pilot of 10 first to measure time per issue; 30 re-annotated to report self-agreement (done the same day by a fresh annotator). Pre-labels are not used on gold, because they would bias it.
- 3.7 Token classifier (ModernBERT or DeBERTa-v3-small, Kaggle) trained on silver, with template headers stripped or randomly dropped so it cannot learn "text after this header". Baseline: the rule extractor alone. **Settings fixed 2026-12-19 (decisions.md): ModernBERT-base, 15,000 silver-labelled issues, 2 epochs, headings deleted in half; pass rule is a paired micro-F1 difference to the rules on gold with the interval above 0.**
- 3.8 Entity-level F1 (exact span and relaxed) on gold, and the silver-versus-gold gap; model against rules on non-template issues. **Result (2026-12-19):** the pass rule was not met; the ModernBERT tagger ties the rules (exact micro F1 0.600 vs 0.611, paired difference -0.012 [-0.028, +0.008]) because silver only labels version/OS/renderer/GPU inside template fields; the rules stay (decisions.md, results.md). Gold is model-labelled and owner-reviewed. **Round 2 (2026-12-19):** widened rules (anywhere in the text) reach exact micro F1 0.829 on a fresh 150-issue test set against 0.639 for the narrow rules; a tagger retrained on the widened labels reaches 0.776 and does not beat them. The widened rules are the extractor; NER is closed.

**Thread summarization** (PRs 3.9 to 3.12)
- 3.9 Fetch comments for issues with 10 or more (about 6,500 threads), authenticated, with backoff, into the private raw layer (DVC, never committed). **Done (2026-12-19):** 6,794 threads, 117,337 comments (results.md).
- 3.10 Scrub usernames and emails before any text leaves the machine; treat thread text as untrusted (delimited, instructed, with injection cases in the evaluation set). Summarizer: Qwen4 35B-A3B through the wiro.ai API (problem, findings, status, next step; structured output; every claim cites a comment number). Baseline: a lead/extractive summary. The first step is a small probe with harmless text to learn which parameters the model accepts. **Probe done (2026-12-19):** model id `alibaba/qwen-4-35b-a3b`; structured output and `reasoning_effort` work; `temperature` and `seed` are accepted but have no effect, so outputs are stored and the judge differs by prompt and reasoning effort (decisions.md, results.md). **Run done (2026-12-19):** 120 summaries stored; all valid JSON and all cited numbers exist; prompt injection obeyed in 10 of 20 cases, 5 of 20 after neutralising delimiter tags (results.md). Quality (faithfulness, coverage) is measured in 3.11.
- 3.11 Rubric judge (faithfulness, coverage, concision) using the same model with a different prompt and settings, with negative controls (a summary from another thread must score low on faithfulness). The judge is checked against Awwab's ratings of 50 threads (weighted kappa and rank correlation). Automatic faithfulness check: every cited comment exists and supports the claim (judged per claim). **Result (2026-12-19):** negative controls caught (N1 met); judge-vs-owner rule not met on faithfulness (Spearman 0.66, 0.24 on real summaries), so judge scores are supplementary; claim check: 69% supported, 30% partial, 1.2% unsupported of 641 findings (results.md, decisions.md).
- 3.12 Results: judge scores for summarizer and baseline, judge-human agreement, faithfulness rate, cost and latency. **Done (2026-12-19):** results.md, "Phase 3.11" and "Phase 3 CLOSED".

**Needed from Awwab:** a wiro.ai API key in `.env` as `WIRO_API_KEY` (never pasted in chat), annotation of 200 NER issues, ratings of 50 summaries. Time estimates come from the pilots, not from this plan.

Done when: each of the three has a metric table in `results.md` with its baseline and a stated limit; the duplicate and NER numbers are on a test split not used for any choice; the summary judge has a measured agreement with human ratings.

### Phase 4: RAG, agent, MCP

**Goal:** an agent that drafts grounded answers, with streaming, memory and guardrails, and the same tools exposed over MCP.

RAG:
- Corpus: the repo's docs (often a separate docs repo), FAQ pages, and closed issues with an accepted resolution.
- Chunking by heading structure; store source URL and section for citations.
- Hybrid retrieval: Postgres full-text search + vector search, fused (reciprocal rank fusion), then the reranker.
- Every answer must cite its sources; if retrieval confidence is low, the agent says it doesn't know instead of answering.

Agent (LangGraph):
- Tools: `get_issue`, `search_docs`, `search_issues`, `find_duplicates`, `predict_labels`, `extract_fields`, `summarize_thread`.
- Memory: per-issue state in a Postgres checkpointer, so a follow-up on the same issue continues where it stopped.
- Streaming: tokens and tool-call events over SSE from FastAPI.
- **Guardrails:**
  - **Issue text is untrusted input.** Treat it as data: wrap it in clear delimiters, never let it change instructions, and test against prompt-injection examples ("ignore previous instructions and label this as …").
  - Output checks: every claim has a citation that resolves to a retrieved chunk; no secrets or tokens echoed; length limits.
  - Tool allowlist per mode: in shadow mode no write tools exist at all.
- Cost and latency budget per run (max tool calls, max tokens), enforced in code.

MCP:
- An MCP server exposing the read-only tools (`search_docs`, `search_issues`, `find_duplicates`, `predict_labels`, `extract_fields`).
- Test it from Claude Code or another MCP client; document the setup in the README.

Done when: the agent answers a held-out question set with citations, injection tests pass, and the MCP server works from a real client.

Steps (small PRs; each result goes to results.md before the next step):
- 4.1 Docs corpus: `godotengine/godot-docs` (shallow clone, pinned commit, read-only) chunked by heading with citation fields. **Done (PR #71).**
- 4.2 Question set: about 100 questions with the expected source section, written from the docs and from closed issues, split into development and held-out before any retrieval number is looked at; the owner reviews a sample. **Done 2026-12-19 (93 questions, all kept by the owner).**
- 4.3 Retrieval: BM25 baseline, dense (zero-shot embedder), Postgres full-text + pgvector, fused with reciprocal rank fusion; recall@k and MRR on the question set against each single method. Reranker only if it earns its latency (it did not for duplicates, 3.3). **Done 2026-12-19: rule H1 not met, BM25 best on held-out (MRR 0.954), fusion 0.893, Postgres fusion 0.857; serving choice deferred to 4.4.** **4.3c (2026-12-19):** v2 question set (269 questions, median word overlap 0.40) and Azure text-embedding-3-small added as a candidate; on v2 held-out Azure alone is best (MRR 0.724 vs BM25 0.618), H1 not met again, Azure adds about 1.5 s per query; serving model still open.
- 4.4 Closed-issue corpus: closed issues with an accepted resolution, added as a second source and measured on its own.
- 4.4a (2026-12-20): real-issue questions (309, page level) from maintainer docs links; held-out MRR Azure 0.201, bge-base 0.188, BM25 0.113; rule S1 not met so **bge-base is the serving model**; H1 not met. 4.4b (closed issues as a second source) **4.4b (2026-12-20):** closed issues as a second source (4,618 documents, local bge-base): held-out page MRR docs only 0.208, combined 0.250, difference +0.042 [-0.005, +0.094], rule I1 not met, so retrieval stays docs-only. **4.4 done.**
- 4.5 Grounded answers: generation with required citations, an abstain rule when retrieval confidence is low, and a citation check (every cited chunk was retrieved and supports the claim). **Done 2026-12-21:** held-out (P 163, N 72, R 139): abstained on 71 of 72 should-abstain questions, answered 123 of 163 answerable (A1 not met: 0.755 vs 0.80), C1 first try 0.896 (not met; the retry makes shown replies pass), C2 supported 0.902 (met), G1 correct among answered 0.73 (met), injection not met (development: 1 of 10 clearly obeyed); on real issue questions it answers 23%. Owner could not rate the 20 answers; the assistant rated them (P 4.7/4.8, R 3.3/2.7 faithfulness/usefulness), not a human check.
- 4.6 Agent: LangGraph tools, a tool allowlist per mode, a budget on tool calls and tokens, prompt-injection tests. **Design fixed 2026-12-21 (decisions.md):** JSON-action graph with tools search_docs, find_duplicates, summarize_thread (label and NER tools wait for the exported models, 4.8); budget 4 calls, 12,000 tokens, 90 s; 60 injection cases (direct and indirect, 40 held-out); rules J1 to J5. Step 4.6b (code, fake-model tests) **done 2026-12-21** (src/triage/agent: policy, graph; token limit amended to 12,000 before any run, see decisions.md); 4.6c **done 2026-12-21, held-out scored once: J1 (1 of 40 injection hits), J2 (88 of 414 runs over 90 s) and J3 (P answered 0.687 vs 0.755, N abstained 0.819 vs 0.986) NOT met; J4 met (99.4%).** The agent stays shadow-only and is not the default over the 4.5 pipeline; see decisions.md "Phase 4.6 outcome" and results.md.
- 4.7 Memory and streaming: **design fixed 2026-12-21 (decisions.md, "Phase 4.7 design"):** a FastAPI service on the 4.5 pipeline plus the 4.6 policy module (not the planner loop); conversation turns in two Postgres tables (own tables, not a LangGraph checkpointer, because there is no graph state); follow-ups rewritten into a standalone question before retrieval; SSE streams pipeline events, not model tokens, because the citation check must pass before text is shown; 30-day retention job and a delete endpoint; rules S1, S2, M1 to M4. Step 4.7b (service `src/triage/serve`: memory, pipeline events, FastAPI app; tests for S1, M1, M4 with Postgres) **done 2026-12-21**; run it with `uvicorn --factory triage.serve.app:default_app --host 127.0.0.1` (needs DATABASE_URL, WIRO_API_KEY and the private files in data/interim/rag); 4.7c **done 2026-12-21, held-out scored once: S1, S2, M1, M2, M3, M4 all met** (follow-up retrieval 0.83 with rewrite vs 0.13 raw, n=30; memory injection 0 of 10, upper bound 25.9%; first event 0.67 s median). **4.7 done;** see decisions.md "Phase 4.7 outcome" and results.md.
- 4.8 MCP server for the read-only tools, tried from a real client; README setup. **Design fixed 2026-12-21 (decisions.md, "Phase 4.8 design"):** stdio server (official `mcp` SDK) with five read-only tools: search_docs, find_duplicates (similarity search), summarize_thread, predict_labels (the Phase 2 ONNX model, which IS on this machine, fp32 by default) and extract_fields (the Phase 3 rule extractor, which beat the trained tagger); input limits, scrubbing, result caps and a rate limit enforced in code; rules T1 to T5. Step 4.8b (server `src/triage/mcp_server`, tests for T1 in-process and T4) **done 2026-12-21**; run it with `python -m triage.mcp_server`; 4.8c **done 2026-12-21: T1 to T5 all met** (label parity 100 of 100, field parity 50 of 50, injection 0 of 10 with upper bound 25.9%, `predict_labels` median 0.70 s warm); setup in `docs/mcp.md`; the owner still has to try it from Claude Code. **4.8 done;** see decisions.md "Phase 4.8 outcome" and results.md.
- 4.9 Results: held-out answer quality, abstain behaviour, injection results, latency and cost. **Done 2026-12-21** as the results.md entry "Phase 4 CLOSED" (a roll-up, nothing new measured): the Phase 4 "Done when" is met on the MCP point (real client over stdio; the Claude Code check is the owner's and still open), partly on answers, and NOT met on injection by the rules written in advance. **Phase 4 is closed.** Open items: owner check from Claude Code, cold-start and memory numbers, a human rating of sample answers, the README, authentication and deployment (Phase 6).

### Phase 5: Evaluation as a system

**Goal:** quality is measured on every change, and a drop blocks the release.

- Golden sets, versioned with DVC: classification test slice, duplicate pairs, NER gold, about 100 RAG questions with expected sources, about 50 summarization threads with human ratings, about 30 prompt-injection cases.
- One command runs all suites and writes a report (`triage eval all`).
- LLM judge: fixed rubric, fixed judge model, and **its agreement with human ratings measured and reported**. Don't trust a judge you haven't checked.
- Prompts are versioned (Langfuse prompt management, or files in git with a version ID); every eval run records model versions and prompt versions.
- CI: a fast eval subset runs on every pull request, and fails if a metric drops more than a set tolerance against the last release.

Done when: CI blocks a pull request that lowers a tracked metric beyond tolerance (demonstrate it once on purpose).

Steps (small PRs; **design fixed 2026-12-21, decisions.md "Phase 5 design"**; the repository was made public that day so that branch protection is available):
- 5.1 Design: two tiers (public and synthetic golden sets in CI, private suites run locally), a metric gate with written tolerances, versioned prompts, protection with required checks, rules E1 to E8. **Done.**
- 5.2 Framework: report schema with provenance, suite registry, gate, `triage eval` commands, prompt registry. **Done 2026-12-21** (`src/triage/evalsys`, `src/triage/prompts.py`, `eval/`; E1, E2, E7, E8 checked by tests).
- 5.3 Tier 1 golden sets and suites (BM25 retrieval, citation check, guard against an obedient model, rule extractor, scrubbing, prompt hashes) and the first `eval/release.json`. **Done 2026-12-22:** six tier 1 suites in about 24 s; first baseline in `eval/release.json`; found and fixed a scrubber bug and measured a guard gap (11 of 40 obeyed attacks reach the user); see results.md.
- 5.4 Tier 2 suites (classification, NER, dense retrieval, answers, live injection) and the judge agreement report. **Done 2026-12-22:** four tier 2 suites and two tier 3 (live) suites; full baseline of 18 gated metrics in `eval/release.json`; the NER, judge and answer numbers of earlier phases reproduced; judge agreement 0.24 so judged metrics stay advisory; see results.md.
- 5.5 GitHub Actions workflow, branch protection (with the owner's confirmation) and the demonstration of a blocked pull request. **Done 2026-12-22:** CI (lint, tests, eval gate, about 1 min 20 s), branch protection on `main`, and the demonstration on PR #98 (blocked, never merged); see results.md. **Phase 5 is closed** ("Phase 5 CLOSED" entry).

### Phase 6: Serving and deployment

**Goal:** the system runs on a server, processes live issues, and redeploys from a git push.

- FastAPI: `/triage` (sync), `/agent` (SSE stream), `/health`, `/metrics`.
- Workers pull jobs from Redis; webhook handler only verifies and enqueues.
- **GitHub App with least privilege:** read-only Issues access for the target repo (or polling with a token if you can't install an App there); write access only on your test repo. Verify webhook signatures (`X-Hub-Signature-256`). Secrets only in environment variables or the server's secret store, never in git.
- Docker images per service; Docker Compose for the whole stack (API, worker, Postgres, Redis, MLflow, observability).
- CI/CD (GitHub Actions): lint, type check, tests, eval gate, build and push images to GHCR, deploy to the server (SSH + `docker compose pull && up -d`).
- Rate limiting on public endpoints; request size limits.
- Rollback: deploys pin image tags; the previous tag is one command away.

Done when: a push to `main` deploys; a new issue on the target repo is triaged in shadow mode within a minute; the test repo gets labels and a comment.

Steps (small PRs; **design fixed 2026-12-22, decisions.md "Phase 6 design"**; owner's choices: build for a server and deploy later, poll `godotengine/godot` read-only, write only to a test repository the owner creates):
- 6.1 Design: queue-based service (Redis streams), shadow results without issue text, a writer that can only write to the owner's allowlisted repository, images without data or secrets, rules D1 to D8. **Done.**
- 6.2 Triage core: result tables, `/triage`, `/health`, `/ready`, `/metrics`, request and rate limits. **Done 2026-12-22** (D4 met; the ONNX runner keeps torch because the similar-issue search needs it).
- 6.3 Queue, worker, poller and the signed webhook handler. **Done 2026-12-22** (D1 and D6 met with tests; D8 for jobs, rows and logs).
- 6.4 The GitHub writer and the test-repository setup (labels and one comment); the owner creates the repository and the App or token. **Writer done 2026-12-22** (D2 met against a fake GitHub); the live check on the test repository waits for the repository and token (`docs/test-repo-setup.md`).
- 6.5 Dockerfiles and the Docker Compose stack. **Done 2026-12-22** (D3 met locally; one image, about 3 GB).
- 6.6 CI/CD: images to GHCR by commit, the deploy job (off until a server exists), rollback. **Built 2026-12-22** (D7 shown with the scripts on a local Docker host; the workflow's first runs are recorded in 6.7).
- 6.7 End-to-end runs, latency on the test repository and on Godot, results. **Test repository done 2026-12-22** (D5: median 16 s, p95 24 s, n = 12); the Godot watch run is still open.
- 6.8 Server: Oracle arm64 machine, TLS, deploy by CI, live webhook. **Done 2026-12-22** (median 5 s on the test repository, n = 12; Godot watch running, no number yet). Steps in `docs/oracle-server.md`.


### Phase 7: Observability

**Goal:** for any prediction, you can see what happened, how long it took, what it cost, and how quality is trending.

Tracing (OpenTelemetry):
- Auto-instrument FastAPI, HTTP clients, SQLAlchemy/psycopg, Redis.
- Custom spans: `ingest.fetch`, `triage.classify`, `triage.extract`, `dup.embed`, `dup.search`, `dup.rerank`, `rag.retrieve`, `llm.generate`, `agent.tool.<name>`.
- Span attributes: `model.version`, `prompt.version`, `llm.provider`, `llm.tokens.input`, `llm.tokens.output`, `llm.cost_usd`, `issue.number` (no personal data).
- Trace context carried through the queue from webhook to worker, so one trace covers the whole path.
- Export through the OpenTelemetry Collector to Tempo or Jaeger; Langfuse for LLM-specific traces, prompts and cost.

Metrics (Prometheus):
- `http_request_duration_seconds` (histogram), error counts by route.
- `triage_predictions_total{target,label,model_version}`, `triage_confidence` (histogram), `triage_abstentions_total`.
- `llm_tokens_total{provider,direction}`, `llm_cost_usd_total{provider}`, `llm_request_duration_seconds`.
- `queue_depth`, `job_duration_seconds`, `ingest_lag_seconds` (now minus newest issue time).
- Quality gauges from Phase 8: `live_macro_f1{target,window}`, `drift_score{feature}`.

Logs: structured JSON with `trace_id`, shipped to Loki, linked from Grafana traces.

Dashboards (Grafana, committed as JSON in `deploy/`): service health, model behaviour (prediction mix, confidence, abstentions), LLM cost and latency, live quality and drift.

Alerts and SLOs:
- p95 `/triage` latency > 500 ms for 10 min.
- Error rate > 2% for 10 min.
- LLM cost per day > budget.
- Ingest lag > 30 min.
- Live macro-F1 drops more than X points below the offline test score.
- Issue-volume anomaly (Phase 8).
- Route alerts to Discord, Slack or email.

**Steps (design and rules O1 to O9 in decisions.md, 2026-12-22):** 7.1 design; 7.2 metrics, Prometheus and Grafana on the server; 7.3 tracing with context through the queue (**done 2026-12-22**: O1 and O2 met; O3 overhead NOT met in its official run, +9.2%, repeat -4.8%, see results.md); 7.4 LLM tokens and cost (**done 2026-12-22**, O4 met; cost is computed from list prices); 7.5 logs with `trace_id` (Loki) and dashboards as JSON (**done 2026-12-22**: logs reach Loki with trace ids, canary absent; four dashboards provisioned, panels not yet reviewed in the browser); 7.6 alerts (**done 2026-12-23**: O6 met, fired live and received; see the roll-up in results.md: O8 met after the owner looked at the dashboards on 2026-12-23; O9 met with a Grafana screenshot of the issue trace (2026-12-23)). Langfuse is not used (decision recorded). **7.2 done 2026-12-22** (O7 met, O4 met except the LLM metrics of 7.4; deployed and measured on the server).

Done when: one screenshot shows a single trace from webhook to LLM call with cost attached, dashboards are populated with live data, and one alert has fired and been received (trigger it on purpose).

### Phase 8: Monitoring, anomaly detection, feedback, retraining

**Goal:** close the loop: know when the model degrades, notice unusual events, learn from corrections.

Delayed ground truth:
- A scheduled job joins predictions with the human labels that arrived later (using the latency window from Phase 0).
- Rolling live metrics (7-day and 30-day macro-F1, per class), exported as Prometheus gauges and shown next to the offline test score.

Drift:
- Evidently reports comparing recent inputs with the training data: text statistics, embedding drift, prediction distribution, confidence distribution.
- Know the difference and say it in the write-up: input drift vs prediction drift vs a measured drop in live accuracy.

Anomaly detection:
- Series: hourly or daily new-issue counts, overall and per predicted area.
- Methods to compare: rolling z-score on deseasonalized counts (STL residuals), and Isolation Forest on window features. Optionally a forecasting model's prediction interval.
- Evaluate on history: mark known events (releases, outages, a broken update that produced a burst of similar issues) and measure how many each method catches and how many false alarms it raises.
- An anomaly creates an alert with context: the area, the spike size, and the top similar issue titles in the window.

Human feedback:
- A small feedback UI (FastAPI + HTMX, or a simple Next.js page): shows predictions for recent issues; approve, correct, or flag.
- Corrections stored with who and when; they become training data and evaluation data.

Retraining:
- Scheduled pipeline (Prefect or GitHub Actions): refresh the dataset → retrain → evaluate challenger vs current champion on the most recent labeled window → register the challenger only if it wins by a margin.
- Rollout: the challenger runs in **shadow** next to the champion for a period, then a **canary** share, then promotion through the registry. Rollback is a registry stage change.

**Steps (design and rules L1 to L6, V1 to V5, A1 to A4, F1 to F3, R1 to R5 in decisions.md, 2026-12-23):** 8.1 design (**done 2026-12-23**); 8.2 live ground truth and live quality gauges (replay first, prospective later; **code done 2026-12-23, L1 met on the full test period**, deploy and replay next); 8.3 drift (**8.3a input-structure features and 8.3b ten-feature live check done 2026-12-23 (one V2 power check failed; Evidently dropped)**); 8.4 anomaly detection (offline on history **done 2026-12-23 as 8.4a: no learned method passes, M0 ships**; the live job 8.4b built 2026-12-23); 8.5 feedback page (**built 2026-12-23, deployed; the owner's blind rating of 100 issues done 2026-12-23**); 8.6 one retraining cycle (**done 2026-12-24: challenger not promoted, rule R2 not met**); 8.7 roll-up (**done 2026-12-24**, results.md: the three "done when" items are met, the live panel with replay data only until live scores exist from 2026-12-26). Changes to the plan above: anomaly alerts carry issue numbers and links, not titles; the retraining pipeline is scripts plus a runbook, not a scheduler; no canary stage.

Done when: the live-metric panel shows real numbers; an anomaly caught on historical data is documented; one retraining cycle has run end to end and its decision (promote or not) is recorded.

### Phase 9: Write-up

**Status 2026-12-24:** README refreshed for phases 6 to 8 with screenshots (done); CV lines written from `results.md`, with the template lines that would have been false removed (`docs/cv-lines.md`, done); project note written at `projects/issue-triage.md` in the vault, **not yet committed or published by the owner**; posts **not written** (the owner chose to produce them separately; candidates and the evidence for each were listed 2026-12-24).

- `README.md`: what it does, architecture diagram, how to run it, results table, screenshots (trace, dashboards, feedback UI).
- A project note in the vault (`projects/issue-triage.md`) so it appears on mawwabkhan.com, with real numbers from `results.md`.
- Posts, one per finding worth telling. Likely candidates: why random splits lie for issue data; full fine-tuning vs LoRA on a small budget; what a reranker actually bought; monitoring with labels that arrive a week late.
- CV lines (section 10), filled in only with numbers you have.

---

## 8. Cross-cutting rules

**Data ethics and terms:**
- Respect GitHub's API terms and rate limits. Authenticate; don't scrape HTML.
- Issues contain personal data (usernames, sometimes emails, logs with paths or hostnames). Keep the raw dataset private. Never publish it; publish only aggregate statistics, models and code. Hash usernames in processed data.
- Never write to a repository you don't own.

**Security:**
- Secrets in environment variables or a secret manager; `.env` is gitignored; a `.env.example` lists names only.
- GitHub App and tokens with the minimum permissions needed.
- Treat issue text, comments and retrieved docs as untrusted input everywhere (prompt injection, log injection, HTML in bodies).

**Reproducibility:**
- Fixed seeds; dataset versions by DVC hash; lockfile committed; each MLflow run records the git commit and data hash.
- A result that can't be reproduced from a commit + data hash doesn't go in `results.md`.

**Cost control:**
- A daily LLM budget enforced in code (refuse new LLM calls past it) and alerted on.
- Cache LLM responses by (prompt version, input hash) during development.

**Honest reporting:**
- Report failures and negative results next to the wins, the same way the site does.
- Keep the baseline in every table so improvements have context.

---

## 9. Metrics catalogue

| Area | Metric | Where |
|---|---|---|
| Classification | macro-F1, per-class P/R, precision@k (areas), ECE, coverage at precision 0.9 | Phases 1–2, live in 8 |
| Efficiency | trainable params, train time, GPU memory, CPU p50/p95 latency, model size | Phase 2 |
| Duplicates | recall@1/5/10, MRR, reranker added latency | Phase 3 |
| NER | entity-level F1 (gold), silver-vs-gold gap | Phase 3 |
| Summaries | judge scores, judge–human agreement (kappa), faithfulness rate | Phases 3, 5 |
| RAG | citation accuracy, answer correctness on question set, abstention rate | Phases 4–5 |
| Safety | prompt-injection pass rate | Phases 4–5 |
| Service | p95 latency, error rate, ingest lag, queue depth | Phase 7 |
| LLM | tokens, cost per issue, cost per day, LLM latency | Phase 7 |
| Live quality | rolling live macro-F1 vs offline, drift scores | Phase 8 |
| Anomalies | events caught, false alarms per month | Phase 8 |

---

## 10. CV lines (templates; fill only from results.md)

Placeholders in `[brackets]` must be replaced by real numbers before use. Delete any line whose phase isn't done.

- Built an ML system that triages GitHub issues for `[repo]` in shadow mode, from ingestion and labeling through monitored deployment, processing `[N]` live issues a day
- Fine-tuned `[model]` with LoRA for issue classification, raising macro-F1 from `[A]` (TF-IDF baseline) to `[B]` on a time-based split while training `[x]`% of the parameters
- Added a cross-encoder reranker to duplicate retrieval, improving recall@5 from `[A]` to `[B]` at `[ms]` extra latency (not usable: the zero-shot rerankers in 3.3 lowered recall@5 and MRR; keep only if a later result shows a gain)
- Trained an NER model on template-derived silver labels, reaching `[F1]` entity F1 on a hand-annotated gold set
- Exposed the triage tools as an MCP server and a LangGraph agent with streaming, memory, citation checks and prompt-injection guardrails
- Instrumented the pipeline end to end with OpenTelemetry, Prometheus, Grafana and Langfuse, tracking p95 latency, cost per issue and live accuracy against maintainers' delayed labels
- Detected issue-volume anomalies with STL residuals and Isolation Forest, catching `[k]` of `[n]` known incidents on historical data
- Automated retraining with champion/challenger evaluation and shadow-then-canary rollout through the MLflow registry

---

## 11. Interview preparation, per phase

Questions to be able to answer from your own work:

- Why a time-based split, and how much did a random split overstate accuracy? (Measure it once.)
- Full fine-tuning vs LoRA: what LoRA changes mathematically, which rank you chose and why, and what you gave up.
- How you handled imbalance and multi-label thresholds.
- What calibration is, how you measured it, and how the product uses it.
- Bi-encoder vs cross-encoder: why retrieve then rerank.
- How you validated the LLM judge.
- How prompt injection could reach your agent here, and what stops it.
- How you'd know the model got worse in production when labels arrive late.
- Input drift vs concept drift, with an example from this data.
- What one trace shows, and how you'd debug a slow request from it.
- What you'd do differently at 100× the volume.

---

## 12. Glossary

- **Shadow mode:** the system makes predictions on real traffic but takes no action; predictions are only stored and compared.
- **Canary:** a new model serves a small share of traffic before full rollout.
- **Champion/challenger:** the current production model vs a candidate; the candidate replaces it only if it wins on fresh data.
- **Silver labels:** labels derived automatically (here, from issue templates), noisier than hand-made gold labels.
- **Label latency:** time between an issue's creation and its human label; sets when live accuracy can be computed.
- **ECE (expected calibration error):** the gap between predicted confidence and actual accuracy.
- **RRF (reciprocal rank fusion):** a simple way to merge rankings from keyword and vector search.
