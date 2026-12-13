# Results

Every number used anywhere (README, CV, site, posts) comes from this file. One entry per result.

Format:

```
## YYYY-MM-DD · Phase N · what was measured
- Metric: value (split, n)
- Baseline for comparison: value
- Dataset: DVC hash · Commit: sha · MLflow run: id
- Notes: anything that limits the result
```

---

## 2026-12-13 · Phase 0 · bot vs human label events, candidate repos
- Metric: share of LABELED events applied by bot actors (latest ~300 issues per repo older than 30 days; GraphQL timeline)
  - microsoft/vscode: 45.3% (671 events; top bot vs-code-engineering)
  - kubernetes/kubernetes: 88.1% (1396 events; kubernetes-prow, which relays human `/kind` commands, so true human intent is not separable from this count alone)
  - pytorch/pytorch: 85.1% (1983 events; github-actions, pytorch-bot)
  - facebook/react: 23.9% (310 events)
  - home-assistant/core: 54.0% (450 events; github-actions, home-assistant)
- Metric: new issues per day over the 30 days before 2026-12-13 (search `is:issue created:>=`)
  - vscode 76.7 · kubernetes 5.8 · pytorch 46.7 · react 0 (suspicious, unverified; check whether issues are enabled/moved) · home-assistant 45.5
- Dataset: none (exploratory sample, not stored) · Commit: see PR · MLflow run: n/a
- Notes: bot classification = GraphQL actor type Bot, or login ending `[bot]`/`-bot`. Sample is the latest issues, so it reflects current labeling practice, not 2-3 year history. Bot labels may have been later corrected by humans; not measured yet.

## 2026-12-13 · Phase 0 · home-assistant/core label provenance and duplicate marking
- Metric: label events by actor class, 636 issues created before 2026-11-13 (latest first; script `scripts/phase0/ha_label_check.py`)
  - bot `home-assistant`: 304 events, almost all `integration: <name>` (area) labels
  - human: 330 events: `no-stale` 16, `needs-more-information` 14, `custom integration` 11, plus `integration: <name>` corrections (e.g. alexa_devices 7, tuya 7), `question` 4
  - bot `github-actions`: 125 events, `no-stale` 118 (stale-bot housekeeping, not a target)
- Metric: repo-wide label counts: `bug` 218, `duplicate` 162, `integration: zha` 1974
- Metric: duplicate marking: closed with stateReason DUPLICATE 812; closed issues with "duplicate of" in comments 3343 (search counts, overlap not removed)
- Sample stateReasons: COMPLETED 298, open 293, NOT_PLANNED 25, DUPLICATE 18, REOPENED 2
- Dataset: none · Commit: see PR · MLflow run: n/a
- Notes: (1) No type labels (bug/feature/question/docs) appear in the sample; `bug` is rare repo-wide, so the PLAN.md 4-way type target is likely not available here. (2) Area labels are mostly bot-applied. Inference, not yet verified: the bot parses the issue form's integration field, which would make the area label a function of the body text, i.e. a weak, near-tautological target; humans only appear as corrections. (3) Duplicates are well marked via stateReason and comments, so duplicate-pair training data looks plentiful.

## 2026-12-13 · Phase 0 · home-assistant area label is recoverable from the issue form
- Metric: 99.8% (418/419) of bot-applied `integration:` labels match the integration slug in the form's docs link (`home-assistant.io/integrations/<slug>`); 75.7% match the free-text "Integration causing the issue" name (836 issues created before 2026-11-13; 655 (78.3%) use the bug form; 419 of those carry a bot area label; script `scripts/phase0/ha_area_leak_check.py`)
- Dataset: none · Commit: see PR · MLflow run: n/a
- Notes: confirms the area label is a near-deterministic function of text present at creation, so area accuracy on template issues measures form parsing, not triage skill. Fixing the bot's labelling workflow itself was not located in `.github/workflows` (it is an external bot). `detect-duplicate-issues.yml` runs AI duplicate detection after an `integration:` label is added and applies a `potential-duplicate` label, so that label must not be treated as human ground truth.

## 2026-12-13 · Phase 0 · pytorch/pytorch label provenance
- Metric: label events by actor, 618 issues created before 2026-11-13 (`scripts/phase0/pt_label_check.py`)
  - bot `github-actions`: 2942 events (bot-triaged 553, triage review 280, triaged 244, oncall: pt2 144, module: correctness (silent) 140, enhancement 68, module: * many)
  - bot `pytorch-bot`: 234 · human: 650 (triaged 157, actionable 95, module: xpu 51, high priority 39, `bot-mislabeled` 10)
  - labels `bug` and `duplicate` do not exist on the repo (0 issues); closed with stateReason DUPLICATE 506; "duplicate of" in closed-issue comments 1341
- Metric: bot share of label events by creation month, first 100 issues of each month (`scripts/phase0/pt_provenance_by_month.py`): 2025-12 15.5%, 2026-01 15.5%, 2026-02 73.5%, 03 85.2%, 04 81.6%, 05 88.1%, 06 83.5%, 07 95.2%, 08 79.4%, 09 94.5%, 10 92.3%, 11 81.6%
- Dataset: none · Commit: see PR · MLflow run: n/a
- Notes: labeling shifted from mostly human to mostly bot in Feb 2026. The repo's `issue-triage.yml` (first commit 2026-10-29) plus `issue-triage-pi.yml` run an LLM agent at issue creation that applies labels; earlier automation behind the Feb step is not identified. Bot labels are another model's predictions, not ground truth; humans only correct them (`bot-mislabeled`). Spot-checked 2 issues against the REST timeline API: counts match. Unexplained: 10 of 12 months total exactly 310 events (not truncation: no issue exceeded the 50-event window, 100 issues returned); treat monthly shares as indicative. Sample is the first 100 issues of each month, not random.

## 2026-12-13 · Phase 0 · wider repo survey (volume, provenance, type labels, duplicates)
- Method: `scripts/phase0/repo_survey.py`; ~200-240 latest issues older than 30 days per repo; volume = issues created in the 30 days before 2026-12-13; "type label" = label name matching bug/feature/enhancement/question/docs/regression/crash/C-bug/kind/type patterns; bot = GraphQL actor type Bot or login ending `[bot]`/`-bot` (relay accounts that are plain Users, e.g. `rustbot`, are NOT detected as bots).
- Results (issues/day | labeled | bot share of label events | issues with a type label | duplicates: closed-as-duplicate / "duplicate of" in comments):
  - rust-lang/rust: 12.7 | 100% | 0% (rustbot User = 405 of 1306 events) | 67% | 636 / 4234
  - godotengine/godot: 13.1 | 100% | 0% | 79% | 829 / 6626
  - flutter/flutter: 22.1 | 97% | 0% | 16% | 1595 / 9132
  - microsoft/PowerToys: 13.9 | 97% | 12% (microsoft-github-policy-service, github-actions) | 56% | 2505 / 15418
  - apache/airflow: 10.9 | 77% | 0% | 59% | 96 / 408
  - bevyengine/bevy: 4.1 | 97% | 0% | 86% | 80 / 270
  - tauri-apps/tauri: 1.9 | 77% | 0% | 71% | 113 / 278
  - ollama/ollama: 7.7 | 60% | 0% | 51% | 724 / 113
  - grafana/grafana: 9.3 | 100% | 44% (type labels mostly bot: 68 of 102) | 40% | 132 / 1694
  - langchain-ai/langchain: 5.9 | 100% | 75% | 63% | 38 / 92
  - huggingface/transformers: 8.1 | 45% | 7% | 41% | 18 / 240
  - zed-industries/zed: 8.3 | 100% | 10% | 1% | 1736 / 2192
  - vercel/next.js: 5.2 | 92% | 100% | 1% | 316 / 1136
  - hashicorp/terraform: 0.7 | 95% | 1% | 89% | 76 / 865
  - nodejs/node: 6.3 | 34% | 1% | 10% | 78 / 953
  - denoland/deno: 2.0 | 2% | 0% | 0% | 92 / 779
- Dataset: none · Commit: see PR · MLflow run: n/a
- Notes: shortlist for deeper checks: godotengine/godot, rust-lang/rust, flutter/flutter, microsoft/PowerToys. Still unchecked for them: whether area labels are derivable from a form field (PowerToys' form has an area dropdown), what relay accounts like `rustbot` apply versus true human intent, and label latency. Volumes are below the PLAN.md 20+/day target except flutter (22.1); the target should be revisited in decisions.md. Not every repo in the survey was a candidate with a docs repo; docs availability not yet checked.

## 2026-12-13 · Phase 0 · shortlist provenance, latency and form-derivability (godot, rust, flutter, PowerToys)
- Method: `scripts/phase0/provenance_check.py`; ~250 latest issues older than 30 days per repo. Template-applied = label added by the issue author within 60 s of creation (GitHub issue-template `labels:`). Area regexes: godot `topic:*`, rust `T-*`, flutter `team-*|platform-*|framework|engine`, PowerToys `Product-*`. Body-derivability = share of area labels whose name token appears in the body, against a baseline pairing each issue with another issue's area label. GraphQL `body` is the current body (may be edited).
- Results (label events: template-applied share | later-applied by other accounts; latency of first later label, median / p90):
  - godotengine/godot, type: 5% | 95%, 5.4 h / 36.4 h; area: 5% | 95%, 5.1 h / 36.0 h; area token in body 47% (baseline 22%). One account (AThousandShips) applied 188 of 256 type and 230 of 301 area events.
  - rust-lang/rust, type: 72% | 28%, 1.2 h / 15.0 h; area: 51% | 49%, 0.9 h / 10.9 h; area token in body 55% (baseline 33%). Later events dominated by `maxdexh` (35 type, 80 area).
  - flutter/flutter, type: only 45 events in 260 issues, 29% | 71%; area: 22% | 78%, 5.1 h / 43.5 h; area token in body 70% (baseline 37%). `mbcorona` 125 of 426 area events.
  - microsoft/PowerToys, type: 87% | 13%; area: 9% | 91%, 8.0 h / 656.6 h; area token in body 84% (baseline 7%). `jiripolasek` 101 and `niels9001` 45 of 165 area events.
- Dataset: none · Commit: see PR · MLflow run: n/a
- Notes: (1) rust and PowerToys type labels come from which issue template the author picked, so a type model there mostly learns the template. (2) PowerToys area labels are strongly present in the body (84% vs 7% baseline), consistent with its form's area dropdown, so they are largely derivable; not verified field by field. (3) godot has no template-applied labels and no bot, with both type and area labels added by maintainers a few hours after creation; the 47% vs 22% body signal is natural text, since its form has no area field. Risk: labeling concentrated in one account. (4) Sample is recent only and 250 issues per repo; taxonomy stability over 2-3 years is not yet checked. Bot detection still misses relay accounts such as `rustbot` (7 later events in rust sample, so a small effect here).

## 2026-12-13 · Phase 0 · godotengine/godot label taxonomy over 12 quarters (2024-Q1 to 2026-Q4)
- Method: exact GitHub search counts per quarter (`scripts/phase0/godot_taxonomy.py`, label list from `scripts/phase0/godot_labels.py`, 69 labels, 31 `topic:*`). 2026-Q4 is partial (to 2026-12-13) and its last 30 days may not be fully labeled yet. "Any topic" uses an OR over 28 topic labels (not cross-checked against a sum).
- Volume: issues created per quarter 1661, 1786, 1952, 1442 (2024); 1926, 1314, 1380, 1445 (2025); 1514, 1116, 1168, 920 (2026-Q4 partial). Declining from about 20/day (2024) to about 12/day (2026-Q4).
- Type labels, share of issues (2024-Q1 -> 2026-Q4): bug 65% -> 75%; enhancement 6% -> 3%; discussion 13% -> 5%; documentation 7% -> 2%; regression 11% -> 17%; crash 8% -> 8%; usability 3% -> 5%; performance 2% -> 3%. Any of bug/enhancement/discussion/documentation: 80-86% in every quarter.
- Area labels: any `topic:*` label 85-93% of issues per quarter. Top topics shift: editor 29% -> 33% (peak 39% in 2026-Q3), platforms ~7% (2025-Q4) -> 15% (2026-Q4), 3d 14% -> 9%, rendering 15% -> 13%.
- Taxonomy changes: no renames found among the 69 labels; additions topic:vfx (2024-06, 6 issues), topic:i18n (2025-02, 71), platform:visionos (2025-10, 6); `topic:visualscript` (347) dead since Godot 3; `feature proposal` (2265) is legacy because feature requests live in the separate godot-proposals repo. A cherrypick:* label is created per release with ~0 issues.
- Dataset: none · Commit: see PR · MLflow run: n/a
- Notes: (1) The type target is heavily imbalanced (bug about 70%, enhancement and documentation 2-7%), so macro-F1 and class weights matter. regression, crash, usability overlap with bug, so they are secondary multi-label flags, not mutually exclusive classes. (2) Label usage drifts moderately (platforms doubled, enhancement and discussion halved), which is a natural drift story for Phase 8 and a reason for the time-based split. (3) Labeler concentration over time (the single-account risk) has NOT been measured per quarter.

## 2026-12-13 · Phase 0 · godot labeler concentration per quarter
- Method: `scripts/phase0/godot_labelers.py`; first 60 issues created in each quarter (created-asc, so biased to quarter start); type + `topic:*` label events by actor, excluding the issue author's own labels within 60 s. 12 quarters, 2024-Q1 to 2026-Q4 (partial).
- Results (events | distinct actors | top-1 share | top-3 share): 2024-Q1 138|8|36%|87%; Q2 112|11|57%|87%; Q3 145|8|62%|84%; Q4 121|13|60%|75%; 2025-Q1 128|11|79%|87%; Q2 139|8|45%|80%; Q3 129|12|56%|82%; Q4 126|15|45%|68%; 2026-Q1 108|10|31%|66%; Q2 132|12|35%|76%; Q3 117|8|56%|83%; Q4 125|8|55%|91%. AThousandShips is the top labeler in 10 of 12 quarters (matheusmdx in 2026-Q2, Calinou in 2024-Q1).
- Dataset: none · Commit: see PR · MLflow run: n/a
- Notes: concentration is long-standing, not a recent artifact, but 8-15 different people label each quarter. Small sample (about 110-145 events per quarter).

## 2026-12-13 · Phase 0 · godot raw backfill complete (raw layer)
- Metric: 64,807 issues stored in `raw_issues` (open 13,498, closed 51,309), created 2014-02-09 to 2026-12-13; 287,371 timeline events (label add/remove, marked-as-duplicate, closed, reopened); 0 issues with a truncated timeline; 829 closed with stateReason DUPLICATE. Table size 138 MB.
- Check: equals GitHub's `repository.issues.totalCount` (all 64,807 / open 13,498 / closed 51,309) at the time of the check, and the duplicate count equals the search count (829). The search API read 64,800 / 13,494 / 51,306 a few hours earlier because its index lags; use `totalCount` for reconciliation.
- Dataset: raw Postgres layer, not yet a DVC snapshot (no hash) · Commit: see PR · MLflow run: n/a
- Notes: `body` is the current body, not the original (possible post-creation edits). Comments are not stored yet. Pull requests are excluded by the issues connection. The run was interrupted once by system memory pressure and resumed from the saved watermark with no data loss; an earlier first attempt lost about 19 minutes because commits were not durable (fixed, see PR #4).

## 2026-12-13 · Phase 0 · cleaned layer built (godot, mapping v1, N=3)
- Metric: 64,807 raw issues -> 64,806 kept (1 bot-authored dropped); 1,952 deleted-author issues kept (hash `deleted`); 1,103 issues have a label added by a deleted account (kept, counted); 64,750 have settled labels (created at least 3 days ago).
- Type (single label of bug/enhancement/discussion/documentation at N=3, all years): bug 36,658; enhancement 3,179; discussion 2,630; documentation 791; none 21,548, of which 2,437 are conflicts (more than one type label). Any area label: 49,924. Marked-as-duplicate or closed-as-duplicate outcome: 2,202 (829 by stateReason alone). SUPERSEDED: the 2,202 was wrong, see the 2026-12-13 correction entry below; the closed-as-duplicate count is 829.
- Per creation year, single-type share: 2014 0%, 2015 15%, 2016 62%, 2017 60%, 2018 56%, 2019 65%, 2020 68%, 2021 81%, 2022 80%, 2023 65%, 2024 67%, 2025 72%, 2026 77%. Any-area share: 2014 0%, 2015 18%, 2016 74%, 2017 67%, 2018 64%, 2019 73%, 2020 77%, 2021 92%, 2022 91%, 2023 78%, 2024 82%, 2025 83%, 2026 86%. Conflicts stay 2-6% from 2016 on.
- Replay check: labels reconstructed from the timeline at +infinity equal the issue's current type/flag/area labels for 64,776 of 64,807 issues (99.95%); the 31 differences are all labels present now that the replay missed (cause not investigated).
- Window sensitivity (issues created 2024+ and older than 45 days, n=17,059), single type / conflict / any area: N=0.25 45.4% / 3.1% / 52.9%; N=1 63.8% / 4.6% / 74.6%; N=2 69.1% / 5.2% / 80.9%; N=3 71.2% / 5.4% / 83.4%; N=7 73.3% / 5.7% / 85.8%; N=14 74.2% / 5.8% / 86.9%; N=30 75.1% / 5.9% / 87.8%; unbounded 76.4% / 6.3% / 89.0%.
- Dataset: `data/processed/issues.parquet`, file sha256 6ef2dee5362903be9d158fca9a4e0c384e91e17667519295ce5f389703e8a1fa (not yet a DVC hash) · Commit: see PR · MLflow run: n/a
- Notes: scripts `triage.data.clean`, `scripts/phase0/clean_sanity.py`, `scripts/phase0/window_sensitivity.py`. Years before 2016 have almost no labels, and 2023 dips against 2021-22, so the training window should start at 2016 at the earliest and probably 2021 or later; this is a Phase 1 split decision still open. Label usage and class balance drift by year (see the taxonomy entry). `body` is the current body and @mentions are not scrubbed (would corrupt @export-style annotations); the dataset stays private. The 2,437 conflict issues have `type` null and are excluded from the single-label type task; their combinations are not yet analyzed.

## 2026-12-13 · Phase 0 · dataset versioned with DVC
- (SUPERSEDED by the duplicate correction below, which re-exported the data with new hashes.) Dataset hashes (DVC md5, `dvc.lock`): raw `data/raw/issues.parquet` 4ee7520a0f784a3d5ad55be30649f2aa (44125305 bytes, 64,807 issues); cleaned `data/processed/issues.parquet` c80acc882df3a094a553d780971b8cf6 (48747028 bytes, 64,806 rows); report.json 6ec0aee87b1d9082840b6eac11af003f. These supersede the sha256 recorded in the cleaned-layer entry.
- Reproducibility checks: forcing `dvc repro -f export_raw` re-exported the raw layer from Postgres to the identical md5, and `dvc status` then reported up to date. The cleaned Parquet built from the raw file has the same sha256 as the one built straight from Postgres (6ef2dee5362903be9d158fca9a4e0c384e91e17667519295ce5f389703e8a1fa).
- Commit: see PR · MLflow run: n/a
- Restore check: a fresh `git clone` of the branch had no `data/`; after pointing it at the remote, `dvc pull` fetched all 3 files, their md5s matched `dvc.lock`, and `dvc status` reported up to date. Same machine and same local-folder remote, so this does not test a different machine or a cloud remote.
- Notes: remote is a local folder, see decisions.md.

## 2026-12-13 · Phase 0 · CORRECTION: duplicate outcome columns were wrong; data re-exported
- What was wrong: the cleaned layer treated any `MarkedAsDuplicateEvent` on an issue's timeline as "this issue is a duplicate". GitHub puts that event on the ORIGINAL issue (`canonical` equals the issue itself in all 1,401 cases). So `outcome_closed_as_duplicate` was 2,202 (it also counted originals) and `outcome_duplicate_of` held the issue's own number. The sync query also never requested `ClosedEvent.duplicateOf` or `MarkedAsDuplicateEvent.duplicate`, the fields that give the real link. Found while building the EDA duplicates section (no pair had an older canonical).
- Fix: sync now requests both fields; the 2,202 affected issues (829 closed-as-duplicate plus 1,401 originals, 28 in both) were re-fetched (`--refetch-duplicates`), raw re-exported, cleaned layer rebuilt. `outcome_closed_as_duplicate` now means stateReason DUPLICATE; `outcome_duplicate_of` is `ClosedEvent.duplicateOf`; new `outcome_n_duplicates_marked` counts duplicates marked on the original.
- Corrected numbers: closed as duplicate 829 (equals the upstream search count); 778 of them have a resolved original (51 do not: the target is not an Issue in this repo, cause not investigated); 1,401 issues are originals of at least one marked duplicate (561 of them also appear as originals in closed-side pairs).
- Duplicate pairs (`scripts/phase0/duplicate_pairs.py`): closed-side 783, marked-side 1,603 (2 events lack a number), overlap 751, union 1,635; 1,608 with both issues in the dataset, of which in 765 the named original is older than the duplicate (in the rest the named original is newer, so direction should come from creation time, not from the label); 1,406 distinct originals. By the duplicate's creation year: 2014 4, 2015 4, 2016 23, 2017 63, 2018 84, 2019 86, 2020 68, 2021 109, 2022 183, 2023 206, 2024 75, 2025 443, 2026 260. Closed-side pairs alone are almost all 2025-2026 (425 and 259 of 778), because GitHub's close-as-duplicate is recent.
- Dataset (DVC md5, `dvc.lock`): raw `data/raw/issues.parquet` 85e5d396ae9a25fd5e6a7c057b479937 (44,157,810 bytes, 64,807 issues); cleaned `data/processed/issues.parquet` fb077d8721b1db4a1952a95969b7414f (48,743,514 bytes, 64,806 rows). Same 64,807 issues and unchanged watermark; only timeline events of the 2,202 issues gained fields. Label results are unaffected (labels were not touched).
- Commit: see PR · MLflow run: n/a
- Notes: no model was trained on the wrong columns. Comments are still not stored, so "Duplicate of #N" text pairs are not included. Lesson: the replay test compared labels with themselves; nothing compared the duplicate fields with an outside source. The 829 now matches GitHub's own count, which is the check that would have caught it.
