# Decisions

One entry per decision that shapes the project. Newest first.

Format:

```
## YYYY-MM-DD · decision in one line
- Why:
- Alternatives considered:
- Consequences:
```

---

## Open decisions

- Label mapping: the final target set (starting point in the 2026-12-13 target-repo entry below; finalize against the dataset)
- Hosting provider for the server
- LLM provider for summaries and the agent

## 2026-12-13 · Duplicate pairs: union of both sides, direction from creation time
- Why: GitHub records a duplicate on both issues differently. The duplicate carries `ClosedEvent.duplicateOf` (only when closed with reason duplicate, 783 pairs), and the original carries `MarkedAsDuplicateEvent` with `duplicate` (1,603 pairs). Together 1,635 pairs, spread across all years, versus 778 recent-only pairs from the closed side alone. In 843 of the in-dataset pairs the named original is newer than the duplicate, so the label does not give the direction.
- Alternatives considered: closed-side only (cleanest semantics, but 2025-2026 only); mining "Duplicate of #N" from comments (needs comments, not stored yet, can add pairs later).
- Consequences: the Phase 3 pair builder orders each pair by creation time (later issue = query, earlier = target) and reports how many pairs came from each side. Pairs are an outcome, never a feature. `outcome_closed_as_duplicate` means stateReason DUPLICATE only.

## 2026-12-13 · Dataset versioning: DVC with a local remote, pipeline stages instead of pointer files
- Why: every number in results.md must point to a restorable dataset hash. DVC records `data/raw` and `data/processed` as stage outputs in `dvc.yaml` and `dvc.lock`; the data stays out of git. The remote is a local folder (`C:/Users/mawwa/dvc-remote/issue-triage`, configured in the uncommitted `.dvc/config.local`) because Phase 0-1 needs no cloud access.
- Alternatives considered: S3-compatible remote now (Cloudflare R2, Backblaze B2; needs account and keys); Google Drive remote (fiddly auth from notebooks); `dvc add` pointer files (DVC silently collected no stages once `data/` was re-included in `.gitignore`, so I kept the strict blanket `/data/` ignore and used stages).
- Consequences: a cloud remote is required before Phase 2 (Kaggle/Colab cannot reach a local folder); switching is `dvc remote add` plus `dvc push`, hashes do not change. DVC analytics are disabled. `HASH_SALT` is not a tracked input, so changing it changes author hashes without DVC noticing. Refresh the raw export after a sync with `dvc repro -f export_raw`.

## 2026-12-13 · Raw storage: Postgres 17 + pgvector in Docker Compose from Phase 0
- Why: the plan's final stack is Postgres + pgvector, the pgvector/pgvector:pg17 image was already available locally, and starting there avoids a later SQLite-to-Postgres migration. Raw layer = one JSONB row per issue plus a per-repo sync watermark.
- Alternatives considered: SQLite + Parquet until Phase 6 (simpler, but a migration later).
- Consequences: DB bound to 127.0.0.1 only, password in `.env`; schema applied by `ensure_schema` (plain SQL, `CREATE IF NOT EXISTS`); a migration tool is deferred until the schema starts changing.

## 2026-12-13 · Ground-truth window N = 3 days (confirmed by sensitivity check)
- Why: on godot the first human type/area label arrives a median ~5 h after creation, p90 ~36 h (results.md, provenance check). 3 days covers the p90 with margin. Not yet measured: later label changes and the full-history latency distribution.
- Alternatives considered: 7 days (safer for slow labels, but delays Phase 8 live evaluation); 1 day (misses the p90).
- Sensitivity (issues created 2024+, n=17,059; results.md): reading labels at N=3 captures 93% of the final single-type coverage (71.2% of 76.4%) and 94% of area coverage (83.4% of 89.0%). N=7 adds about 2 points more (73.3%, 85.8%) but delays every live evaluation by 4 more days; N=1 loses 12 points of type coverage (63.8%).
- Consequences: Phase 8 evaluates predictions against labels as of 3 days after creation. About 7% of issues get their type label after day 3 and are treated as unlabeled; this is a stated limitation, not hidden. Revisit if the full EDA shows the tail changing.

## 2026-12-13 · Target repository: godotengine/godot
- Why: it is the only candidate where type and area labels are human-applied after creation, with no bot and no template-applied or form-derivable label. Type labels 95% and area labels 95% added by maintainers after the author files the issue, median ~5 h (results.md). Taxonomy stable over 12 quarters with no renames; 80-86% of issues have a type label and 85-93% an area (`topic:*`) label. Duplicates well marked (829 closed as duplicate, 6,626 with "duplicate of" in comments). The bug form has version and system-information fields for NER silver labels, and godot-docs is a public docs repo for RAG.
- Alternatives considered (evidence in results.md):
  - home-assistant/core: area label bot-applied and 99.8% recoverable from the form's docs link; no type labels.
  - pytorch/pytorch: labeling shifted to bots (74-95% of label events from Feb 2026) and an LLM triage agent now labels at creation; labels are another model's predictions.
  - rust-lang/rust: type labels 72% come from the issue template the author picks.
  - microsoft/PowerToys: type 87% template-applied; area label present in the body 84% vs 7% baseline (form dropdown).
  - flutter/flutter: only repo above 20 issues a day, but few type labels (16% of issues).
  - kubernetes (5.8/day, labels relayed by Prow), vscode (runs its own ML triage bot), react (0 issues in 30 days, unverified).
- Consequences:
  - Volume is ~12 issues/day now (about 20/day in 2024), below the 20+/day criterion in PLAN.md; the criterion is relaxed to 10+/day. Live monitoring remains viable but with thinner daily counts.
  - Labeling is concentrated: one account (AThousandShips) is the top labeler in 10 of 12 sampled quarters (31-79% of type/area events; top 3 account for 66-91%; 8-15 distinct labelers per quarter). Report this limit in the model card; models learn the maintainers' labeling habits.
  - Feature requests mostly live in the separate godot-proposals repo, so "feature request" is not a class in this repo.
  - Shadow mode only: godot is not our repo, so no writes of any kind.
- Label mapping starting point (to finalize): type = single-label {bug, enhancement, discussion, documentation} on issues having one of them; `regression`, `crash`, `usability`, `performance` as secondary multi-label flags; area = multi-label over `topic:*` (28 live labels; drop `topic:visualscript`, `topic:codestyle`, `topic:tests`) plus optionally `platform:*`. Class balance is heavy: bug ~70%, enhancement/documentation 2-7%.

## 2026-12-13 · Check label provenance and form-derivability before choosing a repo
- Why: three of the first candidates had labels that a bot, an issue template or a form field produced, which would have made the classification target circular. Added as a standing Phase 0 check in PLAN.md.
- Alternatives considered: accept raw label counts at face value (what the original criteria implied).
- Consequences: `scripts/phase0/` holds the reproducible checks; every future target change must pass them.

## 2026-12-13 · Project domain: GitHub issue triage
- Why: free, continuous real data, and human labels that arrive days later, which makes live accuracy, drift and retraining measurable.
- Alternatives considered: customer support tickets (closer to automation roles, but no delayed ground truth after deployment).
- Consequences: shadow mode on a public repo, active mode only on an owned test repo.
