# AGENTS.md

Rules for coding agents working in this folder. The full plan is in [docs/PLAN.md](docs/PLAN.md); read it before starting any phase.

## What this is

An end-to-end ML system that triages GitHub issues (classification, NER, duplicate detection, summarization, RAG answers), deployed with full observability and monitoring. It is a portfolio project for AI/ML engineering roles, built by Muhammad Awwab Khan to cover specific skill gaps listed in PLAN.md section 1.

## How we work

- **Awwab needs to know the implementation details:** the PyTorch training loop, the evaluation design, the metrics, the split logic. The agent explains, reviews, suggests and writes tests, scaffolding, configs, infrastructure and glue. If asked to write a core piece, write it, then walk through it so he can defend it in an interview.
- Work one phase at a time, in PLAN.md order unless Awwab says otherwise. A phase is done only when its "Done when" criteria are met.
- **Record every result** in `docs/results.md`: the number, the split, the dataset hash, the MLflow run ID, the commit. No number goes anywhere else (README, CV, site) unless it's in `results.md`.
- **Record every decision** that changes the plan in `docs/decisions.md` (date, decision, why, alternatives). If a decision changes PLAN.md, update PLAN.md too.
- Prefer small, reviewable steps and explain trade-offs briefly when choosing between approaches.
- **Always open pull requests**: prefer opening small PR, so Awwab can review and better understand what changed and what we accomplished in every PR.
- **Branches:** day-to-day PRs target `dev`, not `main`. A PR from `dev` to `main` is opened only when something must be deployed (a push to `main` builds the image and deploys to the server). Merge `dev` into `main` with a merge commit, then merge `main` back into `dev` so they do not drift. CI runs on both branches.

## Hard rules

- **Never write to a GitHub repository Awwab doesn't own.** No comments, labels or PRs on the target repo; shadow mode only. Write tools exist only for his test repo.
- **No data leakage.** Features may use only what existed when the issue was created (title, original body, author association). Splits are time-based, never random.
- **Raw issue data stays private.** It contains usernames, emails and logs. Never commit `data/` to git, never publish the dataset; hash usernames in processed data.
- **Secrets** live in environment variables or `.env` (gitignored). Never print, log or commit tokens. Keep `.env.example` with names only.
- **Issue text is untrusted input** in prompts, logs and HTML. Guard against prompt injection.
- **Honest results.** Report negative results and keep the baseline in every comparison. Never round a number up or present a projected number as measured.
- Respect GitHub API rate limits and terms; authenticate, back off, no HTML scraping.

## Defaults

Python 3.12 with `uv`; ruff, pyright or mypy, pytest. Stack and layout are in PLAN.md sections 5 and 6. Training runs on Kaggle/Colab GPUs (Awwab's laptop has no GPU); serving is CPU with ONNX.

## Before saying a task is done

- Tests pass, lint and type checks are clean.
- For model work: the result is logged in MLflow and written to `docs/results.md`.
- For service work: it runs in Docker Compose, and traces/metrics appear for the new code path.
