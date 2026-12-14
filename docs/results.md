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

## 2026-12-13 · Phase 0 · EDA (godot, issues created 2021 or later unless stated)
- Source: `notebooks/01_eda.ipynb` (executed; every output is an aggregate) calling `src/triage/eda/metrics.py` (unit-tested). Data: the DVC hashes in the duplicate-correction entry above (raw 85e5d396..., cleaned fb077d87...). Summary JSON is produced at `data/interim/eda_summary.json` (git-ignored).
- **Class balance** (n=39,066 since 2021, labels settled): type at the 3-day cutoff: bug 25,035 (64.2%), none 9,121 (23.4%), discussion 1,651 (4.2%), conflict 1,552 (4.0%), enhancement 1,039 (2.7%), documentation 612 (1.6%). Bug share by year: 2021 71.8%, 2022 70.9%, 2023 54.7%, 2024 58.1%, 2025 64.5%, 2026 71.8%; enhancement fell 3.8% -> 1.4% and documentation 1.8% -> 0.8% (2021 -> 2026). Flags (share of issues): regression 13.4%, crash 8.8%, usability 4.5%, performance 2.2%. Areas: any area 84.6%; areas per issue 0: 15.4%, 1: 51.2%, 2: 30.0%, 3: 3.2%. Largest areas: editor 10,955, rendering 5,515, 3d 4,376, gui 3,554. Smallest: vfx 6, i18n 35, assetlib 69, multiplayer 134.
- **Label latency** (hours from creation to the first human application of each mapped label; labels ever applied only): by kind, type median 2.1 h / p90 66.5 h / p99 5,834 h, 90.3% within 3 days (n=36,771); area 1.9 h / 52.5 h / 3,509 h, 91.5% (n=52,900); flags 1.3 h / 43.8 h / 2,680 h, 92.5%. By label: bug 1.7 h / 46 h, 92.2% within 3 d; discussion 3.9 h / 166 h, 86.0%; documentation 6.9 h / 764 h, 82.1%; enhancement 5.2 h / 885 h, 79.7%; topic:editor 1.9 h / 48.8 h, 92.2%; topic:rendering 1.4 h / 31.2 h, 94.1%; topic:gdscript 1.7 h / 40.5 h, 92.4%. 15.0% of first applications happen within 3 minutes of creation (this includes labels the author set through the issue form).
- This supersedes the rough latency in the target-repo check (median ~5 h, p90 ~36 h from a 250-issue 2026 sample): the full-history figures above are larger and class-dependent. They still support N = 3 days (about 90% of type labels arrive within it).
- **Label stability** (issues since 2021, 3-day cutoff vs final state): of 32,443 issues with a type label, 11.0% have a different type set at the end, of which 7.75 points are issues with no type at the cutoff that gained one later (so about 3.2% changed an existing type); of 35,224 with an area, 9.85% changed; 8.2% of issues ever carried more than one type label; 9.9% had any mapped label removed.
- **Text**: body length chars p5/p25/median/p75/p95/p99 = 468 / 785 / 1,134 / 1,727 / 4,224 / 10,246; words median 150 (p95 458, p99 949); title median 65 chars (p95 115); empty body 0.05%. Issue-form template (all three form headings present) by year: 2016-2020 0%, 2021 57.0%, 2022 98.7%, 2023 99.1%, 2024 99.1%, 2025 99.1%, 2026 97.5%. Code blocks: 17.7% (2016) -> 34.2% (2021) -> 34.6% (2026).
- **Non-English**: of 5,976 sampled issues with enough prose (at least 80 letters after removing code, links and headings; seeded sample of 6,000), 0.03% (2 issues: Spanish, Portuguese) were confidently non-English; counting any non-English top label gives the same 0.03%. Short or code-only issues are skipped, so this is an estimate and probably a floor for the whole set.
- **Volume and seasonality**: 18.7 issues/day in 2024, 16.6 in 2025, 12.3 over the last 90 days (busiest day 58). Weekday share since 2021: Mon 13.8%, Tue 14.3%, Wed 14.7%, Thu 15.0%, Fri 14.7%, Sat 13.8%, Sun 13.7% (weak weekly pattern). 14 spike weeks by trailing-median robust z >= 3.5 (2014-12-28, 2015-01-11, 2015-01-18, 2017-08-13, 2017-09-03, 2019-03-03, 2019-03-10, 2019-03-17, 2022-01-30, 2022-09-18, 2023-09-24, 2024-08-18, 2025-12-07, 2026-02-01); only 2 fall within two weeks of a stable release.
- **Release effect** (15 minor stable releases since 2018, issues in the 7 days after vs the median 7-day count over the 28 days before): median ratio 1.28; 80% above 1.0; 60% above 1.2; the 4.x releases median 1.45 (4.0 1.32, 4.1 1.16, 4.2 1.49, 4.3 1.57, 4.4 1.45, 4.5 1.46, 4.6 1.76, 4.7 1.28); 3.x: 3.0 0.96, 3.1 0.88, 3.2 1.08, 3.3 1.18, 3.4 1.26, 3.5 1.44, 3.6 0.94. Release dates are the GitHub published dates of `X.Y-stable` tags. So releases lift volume by tens of percent but rarely enough to trip a strict spike detector.
- **Duplicates**: closed as duplicate 829 (778 with a resolved original); 1,401 issues are originals of a marked duplicate. Pairs from both sides: 1,635 (closed side 783, marked side 1,603, in both 751); 1,608 with both issues in the dataset; the named original is older in 765 and newer in 843; when older, the gap is median 140 days / p90 1,032 days; 1,406 distinct originals, 115 with more than one duplicate (max 13). Pairs by the duplicate's year: 2014 4, 2015 4, 2016 23, 2017 63, 2018 84, 2019 86, 2020 68, 2021 109, 2022 183, 2023 206, 2024 75, 2025 443, 2026 260. Share of issues closed as duplicate: 2023 0.29%, 2024 0.85%, 2025 7.5%, 2026 5.9% (GitHub's close-as-duplicate is recent).
- Dataset: see above · Commit: see PR · MLflow run: n/a
- Notes: figures were inspected after rendering and two charts that failed the check (overprinted labels; overlapping lines hiding the class difference) were redrawn. "Within N days" shares count only labels that were eventually applied, so issues that never get a type label are not in the latency denominators. Comments are not stored, so duplicate pairs mined from comment text are not included. Latency per label depends on which maintainers were active in each period and is not broken down by year here.

## 2026-12-13 · Phase 0 · what are the issues with no type label? (godot, since 2021)
- Method: `scripts/phase0/no_type_breakdown.py`. Scope: issues created 2021-01-01 or later, labels settled, no conflicting types (n=37,458). Groups: `none` = no type at the 3-day cutoff (9,121, 24.3%), `typed` = exactly one type (28,337). Denominator excludes the 1,552 conflict issues, which is why 24.3% differs from the 23.4% in the EDA entry.
- State and close reason (none vs typed): completed 50.0% vs 60.5%; not planned 22.5% vs 6.6%; duplicate 5.2% vs 1.2%; open 21.7% vs 30.9%. Closed within the 3-day window: 54.0% vs 24.4%. Closed within 1 day: 48.6% vs 16.4%.
- Text is not different: template use 93% in both, body length median 1,087 vs 1,146 chars, median comments 2 in both (mean 3.4 vs 4.0).
- Labels today: 67.0% of `none` issues carry `archived` (vs 19.7% of typed); 62.3% of `none` issues have an area label today; `needs testing` 9.7%. Typed issues more often carry `confirmed` (14.9%), `regression` (18.4%), `crash` (11.8%).
- Did a type arrive after day 3? Of the 9,121 `none` issues, 26.2% have exactly one type today, 1.6% have conflicting types, 72.2% (6,585) still have none. The late-typed share by creation year (of `none`): 2021 16.9%, 2022 16.8%, 2023 34.1%, 2024 37.8%, 2025 21.6%, 2026 6.6% (recent issues have had less time). `none` share by year: 2021 17.6%, 2022 18.4%, 2023 32.8%, 2024 28.7%, 2025 24.3%, 2026 19.1%.
- The 6,585 that never got a type: 52.6% completed, 28.3% not planned, 12.1% open, 6.8% duplicate; 67.1% were closed within 1 day; only 4.4% have zero comments.
- Dataset: DVC hashes in the duplicate-correction entry · Commit: see PR · MLflow run: n/a
- Notes: most untyped issues are not forgotten labels. They are issues maintainers closed quickly (not planned, duplicate, archived old-version reports) without needing a type, so hand-labeling them would assign types the maintainers never judged. About a quarter did get a type later (about 2,400 issues), which is recoverable for free by reading labels later for old training rows. The 2023-2024 peak looks like a labeling backlog that was partly filled in afterwards. `archived` is the repository's label for old-version issues; its exact policy was not checked.

## 2026-12-13 · Phase 1 planning · class counts per window (type task, proposed windows) [SUPERSEDED by the window-tuning entry below: that validation period was too small]
- Method: `triage train baseline --dry-run` (planning counts only, not a result): settled issues with exactly one type, purge gap applied (training issues need their label cutoff on or before the validation start). Proposed windows: val 2025-04-01 to 2025-10-01, test 2025-10-01 to the latest settled issue.
- Training window, issues (bug / discussion / documentation / enhancement): from 2016-01-01: 36,442 (30,430 / 2,298 / 709 / 3,005); from 2019-01-01: 29,151 (25,117 / 1,761 / 635 / 1,638); from 2022-01-01: 17,443 (15,156 / 1,146 / 439 / 702).
- Validation (same for every training window): 1,896 (bug 1,705, discussion 122, documentation 25, enhancement 44). Test: 4,643 (bug 4,305, discussion 196, documentation 51, enhancement 91).
- Dataset: DVC hashes in the duplicate-correction entry · Commit: see PR · MLflow run: n/a
- Notes: starting in 2022 instead of 2016 halves the training set (17.4k vs 36.4k) and cuts enhancement 4.3x (702 vs 3,005), because enhancement was far more common before feature requests moved to the proposals repo, so the old data is also a different distribution. The proposed validation period is too small for the minority classes (see decisions.md). Counts exclude issues without exactly one type.

## 2026-12-13 · Phase 1 planning · window tuning (type task, planning counts, not results)
- Method: `triage train baseline --dry-run` code path with alternative windows; settled issues with exactly one type, purge gap applied. Counts are n (bug / discussion / documentation / enhancement) unless stated.
- A (earlier proposal) val 2025-04..2025-10: val 1,896 (1,705 / 122 / 25 / 44); test from 2025-10: 4,643 (4,305 / 196 / 51 / 91).
- B val 2025-01..2025-07: val 2,334 (2,096 / 137 / 33 / 68); test from 2025-07: 5,611 (5,166 / 266 / 66 / 113).
- C val 2024-07..2025-07 (12 months): val 4,655 (4,140 / 301 / 83 / 131); same test as B.
- D val 2024-01..2025-01 (12 months): val 4,596 (3,973 / 376 / 107 / 140); test from 2025-01: 7,945 (7,262 / 403 / 99 / 181).
- Chosen proposal (E): four 6-month expanding-window validation folds, test from 2025-01 to the latest settled issue (7,945; 7,262 / 403 / 99 / 181). Folds (documentation / enhancement / discussion, n): 2023-01..2023-07 101 / 150 / 208 (2,920); 2023-07..2024-01 76 / 107 / 248 (2,872); 2024-01..2024-07 57 / 77 / 212 (2,275); 2024-07..2025-01 50 / 63 / 164 (2,321). Pooled validation: 10,388 issues (8,875 / 832 / 284 / 397).
- Training size at the last fold (val 2024-07..2025-01) by start: 2016: 32,709 (27,133 / 2,047 / 635 / 2,894); 2019: 25,418 (21,820 / 1,510 / 561 / 1,527); 2022: 13,710 (11,859 / 895 / 365 / 591). With a 2022 start the first fold trains on only 5,639 issues (5,018 / 230 / 132 / 259), so the training-start ablation is uneven in early folds.
- Dataset: DVC hashes in the duplicate-correction entry · Commit: see PR · MLflow run: n/a
- Notes: minority-class counts shrink in later folds (documentation 101 -> 50, enhancement 150 -> 63), consistent with their falling share by year. Pooling folds is for model selection only; the test period is scored once.

## 2026-12-13 · Phase 1 planning · godotengine/godot-proposals survey
- Method: GitHub search and GraphQL label listing, plus `scripts/phase0/repo_survey.py` (217 latest issues older than 30 days).
- Size: 12,285 issues (open 6,618, closed 5,667: completed 4,679, not planned 863, duplicate 125). Created per year: 2018 9, 2019 334, 2020 1,665, 2021 1,638, 2022 1,508, 2023 1,929, 2024 1,937, 2025 1,797, 2026 so far 1,466; about 3.0 issues/day over the last 90 days (2.8/day in the survey sample).
- Labels: 46; top: topic:editor 4,455, archived 3,346, topic:core 1,972, topic:3d 1,472, topic:gui 1,222, topic:rendering 1,186, topic:gdscript 957, usability 809, topic:2d 660, topic:animation 564. No type labels (no bug or enhancement label).
- Provenance: bot share of label events 0% (379 events in the sample); top label appliers Calinou 195, AThousandShips 81, KoBeWi 64 (human accounts).
- Dataset: none (not stored) · Commit: see PR · MLflow run: n/a
- Notes: label quality, text length, cross-repo duplicate overlap and how often godot/godot issues are closed with a redirect to proposals were not measured. Decision in decisions.md.

## 2026-12-13 · Phase 1 planning · window counts re-computed with the real split
- Method: `triage train baseline --dry-run` after `make_time_split` was implemented and `describe_windows` was switched to call it. Same windows as the proposed rolling-origin scheme (folds 2023-01..2025-01 in 6-month blocks, test 2025-01-01 to the latest settled issue). Counts n (bug / discussion / documentation / enhancement).
- Only the last fold changed, because the validation-to-test purge now applies: val 2024-07..2025-01 is 2,290 (2,019 / 160 / 50 / 61), was 2,321 (2,044 / 164 / 50 / 63). Pooled validation 10,357 (8,850 / 828 / 284 / 395). Test unchanged: 7,945 (7,262 / 403 / 99 / 181). Training sizes for a 2019 start by fold: 17,347; 20,260; 23,156; 25,418.
- Dataset: DVC hashes in the duplicate-correction entry · Commit: see PR · MLflow run: n/a
- Notes: planning counts, not model results. They supersede the pooled-validation figures in the window-tuning entry (10,388 and 397 enhancement).

## 2026-12-13 · Phase 1 · trivial baselines, type task (validation folds only)
- Split: four expanding-window validation folds 2023-01-01 to 2025-01-01 (6-month blocks), training = everything from the training start up to each fold with the purge gap; results pooled over the folds: n=10,357 (bug 8,850, discussion 828, documentation 284, enhancement 395). The test period (2025-01-01 onward) was NOT used.
- Metric and intervals: macro-F1 (primary) and accuracy; 95% percentile bootstrap intervals, resampling whole ISO weeks, 1,000 resamples, seed 42.
- Majority class (always "bug"): macro-F1 0.230 [0.229, 0.232]; accuracy 0.854 [0.846, 0.863]; F1 bug 0.922, every other class 0.
- Keyword rules (6 hand-written first-match rules, default bug): macro-F1 0.280 [0.268, 0.292]; accuracy 0.845 [0.837, 0.854]. F1 bug 0.917 [0.912, 0.922]; discussion 0.020 [0.007, 0.036] (precision 0.164, recall 0.011); documentation 0.075 [0.043, 0.114] (0.206, 0.046); enhancement 0.107 [0.070, 0.144] (0.245, 0.068).
- Paired bootstrap, keywords minus majority: macro-F1 +0.049 [+0.038, +0.061]; accuracy -0.009 [-0.012, -0.007]. The rules beat majority on macro-F1 and lose a little accuracy.
- Identical for every training start (2016, 2019, 2022): the majority class is always bug and the rules learn nothing, so the training window only matters from the fitted models on.
- Per fold, macro-F1 (2019 start): 2023-01-01: majority 0.229, keywords 0.287 (n=2920); 2023-07-01: majority 0.230, keywords 0.284 (n=2872); 2024-01-01: majority 0.229, keywords 0.271 (n=2275); 2024-07-01: majority 0.234, keywords 0.267 (n=2290).
- Rule behaviour on the pooled validation rows: strong bug-title cues fire on 14.9% of issues and are right 97.8% (they only matter as a veto before later rules); minority rules fire rarely: enhancement-title 0.3% (right 45.5%), documentation-title 0.6% (20.6%), discussion-title 0.1% (33.3%, n=6), enhancement-body 0.7% (15.6%), discussion-body 0.5% (14.3%); the default covers 82.9% of issues and is right 83.8%. Script: `scripts/phase1/baseline_details.py`.
- Dataset: DVC md5 raw 85e5d396ae9a25fd5e6a7c057b479937, cleaned fb077d8721b1db4a1952a95969b7414f · Commit: db73cd261460da5f9712e155a8b5b986f766e55e (clean tree) · MLflow experiment `issue-triage/phase1-baseline`; pooled runs: keywords from 2016-01-01: 5361efdc7f9c4c1391b3cf729f39802e, keywords from 2019-01-01: 3a9f1d2f99184e96b09ce39729567914, keywords from 2022-01-01: 53d1d42e4fdd4f3486c2d641962f5a96, majority from 2016-01-01: 7e162e9ebfb6464fb18d21e87969edbf, majority from 2019-01-01: 4fca2861980b4de1b98ce6a0c4b150a1, majority from 2022-01-01: 23608499016d4793aa8dad12e7d8d250. Per-fold runs (24 more) are in the same experiment.
- This is the bar for every later model: macro-F1 0.280 [0.268, 0.292] and per-class F1 discussion 0.020, documentation 0.075, enhancement 0.107.
- Notes: the cue words were chosen from the first fold's training data only (2019-2022) and frozen before any validation result was seen. Rule precision on validation is lower than on that fit data (for example the body-cue enhancement rule was right about 34-45% on the fit data and 15.6% on validation), a sign of label drift. Intervals reflect sampling noise of the validation sets resampled by week, not drift beyond the folds or the choice of folds. An earlier attempt crashed on a Windows console encoding error (fixed, regression test added) and its one stray run was deleted before these runs.

## 2026-12-13 · Phase 1 · TF-IDF + logistic regression, type task (validation folds only)
- Split and metric: same as the trivial baselines (four expanding-window folds 2023-01..2025-01, pooled n=10,357: bug 8,850 / discussion 828 / documentation 284 / enhancement 395; macro-F1 with 95% bootstrap intervals resampling ISO weeks, 1,000 resamples, seed 42). The test period was NOT used.
- Model: multinomial logistic regression (C=10, lbfgs, max_iter 300, NOT tuned) on word 1-2-gram TF-IDF (100k features, min_df 3, title + first 5,000 body characters) plus character 3-5-gram TF-IDF (`char_wb`, 150k features, min_df 5, title + first 1,500 body characters); 250,000 features; vocabulary and idf fitted on each split's training rows only. `class_weight` None versus "balanced".
- Pooled macro-F1 [95% interval] / accuracy / F1 discussion, documentation, enhancement, by training start:
  - unweighted, from 2016: 0.312 [0.297, 0.329] / 0.851 / 0.124, 0.014, 0.190
  - unweighted, from 2019: 0.295 [0.279, 0.310] / 0.851 / 0.106, 0.014, 0.138
  - unweighted, from 2022: 0.254 [0.245, 0.264] / 0.853 / 0.056, 0.000, 0.038
  - balanced, from 2016: 0.361 [0.345, 0.376] / 0.823 / 0.198, 0.102, 0.234
  - balanced, from 2019: 0.360 [0.345, 0.377] / 0.830 / 0.197, 0.090, 0.242
  - balanced, from 2022: 0.314 [0.299, 0.329] / 0.838 / 0.160, 0.049, 0.130
  - for comparison: majority 0.230 [0.229, 0.232] / 0.854; keyword rules 0.280 [0.268, 0.292] / 0.845.
- Best so far: balanced from 2016 or 2019 (0.361 and 0.360, intervals overlap): +0.081 macro-F1 over the keyword rules at -2.2 accuracy points (0.823 vs 0.845). Balanced per-class F1 intervals (2016 start): bug [0.903, 0.913], discussion [0.169, 0.229], documentation [0.061, 0.141], enhancement [0.187, 0.280]. Documentation is still poor.
- Per fold, balanced from 2016, macro-F1: 2023-01 0.355 (n=2,920), 2023-07 0.338 (2,872), 2024-01 0.352 (2,275), 2024-07 0.386 (2,290): no decline, unlike the keyword rules.
- Findings: (1) class weights add about +0.05 macro-F1 (0.312 -> 0.361 from 2016) and cost about 2.8 accuracy points; (2) a longer training window is better (2016 and 2019 are about equal, 2022 is clearly worse: 0.314 vs 0.361 balanced), so restricting training to the form-era data would hurt; (3) the model does not degrade across folds.
- Cost: pooled over the four folds, 2016 start balanced: fit 535 s, featurization 798 s (about 200 s per split, because the TF-IDF fit and transform tokenized the training text twice and the character view used 1,500 body characters).
- Dataset: DVC md5 raw 85e5d396ae9a25fd5e6a7c057b479937, cleaned fb077d8721b1db4a1952a95969b7414f · Commit: cf139d4 (clean tree) · MLflow experiment `issue-triage/phase1-baseline`; pooled run IDs: unweighted 2016 b7524c1780294bce8bef8a849cb71f65, 2019 ec9cb9f372c241b58c3647913d7fd049, 2022 1bb2ad6748b446a1be22b6d11f5fc08d; balanced 2016 5b354e60c5124c0d93841ca93559b9c0, 2019 99aa2e1f869840d799206f6b7d13a023, 2022 248a6a74877f478daf7afabaa1a7dc09.
- Notes: C is untuned and the text is truncated, both limits. Paired intervals against the keyword rules and between variants are not yet computed (predictions were not saved; they will be). The majority and keyword runs in the same batch reproduced the earlier numbers exactly. During this run I told the project owner that the character view used 200 body characters; it used 1,500 (the config default, which I forgot to update after a timing prototype); the numbers above are for what ran.

## 2026-12-13 · Phase 1 · LightGBM, type task (validation folds only, 2019 start only)
- Split and metric: as for the other baselines (four folds, pooled n=10,357, macro-F1 with 95% week-resampled bootstrap intervals). Test period not used.
- Model: LightGBM (150 trees, learning rate 0.2, 31 leaves, 20% of columns per tree; time-boxed, NOT tuned) on word 1-2-gram TF-IDF (20,000 features, min_df 5) plus 16 simple creation-time features (lengths, code blocks, URLs, issue-form flag, title question mark and digit, one-hot author association). One training start (2019) because a fit takes minutes.
- Pooled results, macro-F1 [95% interval] / accuracy / F1 discussion, documentation, enhancement: unweighted 0.274 [0.259, 0.288] / 0.854 / 0.047, 0.007, 0.119; class_weight balanced 0.330 [0.315, 0.348] / 0.828 / 0.184, 0.031, 0.196. Per fold macro-F1 (unweighted, balanced): 2023-01 0.280, 0.329; 2023-07 0.250, 0.304; 2024-01 0.284, 0.337; 2024-07 0.271, 0.315.
- Cost (summed over four folds): fit 211 s unweighted, 209 s balanced; featurization 83 s.
- Dataset: DVC md5 raw 85e5d396ae9a25fd5e6a7c057b479937, cleaned fb077d8721b1db4a1952a95969b7414f · Commit: 210a649 (clean tree) · MLflow pooled run IDs: lgbm d9144f02015d48e1858862756d7b6df8, lgbm_balanced b8511e91eb414a85a7ff0a3d8e95a5b9.
- Notes: determinism of LightGBM across thread counts was not checked. Settings are untuned, so this says little about what tuned boosted trees could reach.

## 2026-12-13 · Phase 1 · paired comparisons between the baselines (pooled validation, test unused)
- Method: `scripts/phase1/compare_models.py` on saved per-fold predictions (a rerun at commit 210a649), paired bootstrap resampling shared ISO weeks (1,000 resamples, seed 42); "A better" means the whole macro-F1 interval is above 0. Differences are macro-F1 [95% interval] and accuracy [interval].
- Best linear model vs the bar: balanced logistic regression (2016 start) minus keyword rules: +0.084 [+0.066, +0.102], accuracy -0.021 [-0.028, -0.014]; minus majority: +0.134 [+0.117, +0.149], accuracy -0.030.
- Class weights, balanced minus unweighted logistic regression: 2016 +0.052 [+0.036, +0.067], accuracy -0.027; 2019 +0.063 [+0.050, +0.076], accuracy -0.023; 2022 +0.058 [+0.045, +0.071], accuracy -0.016. LightGBM (2019): +0.056 [+0.044, +0.070], accuracy -0.026.
- Training window, balanced logistic regression: 2016 minus 2019 +0.008 [-0.006, +0.022] (no clear difference); 2019 minus 2022 +0.046 [+0.031, +0.060]; 2016 minus 2022 +0.054 [+0.037, +0.069]. More and older data helps; 2016 and 2019 are tied.
- LightGBM vs others (2019 start): unweighted minus keyword rules -0.006 [-0.024, +0.010] (no clear difference), accuracy +0.008; balanced LightGBM minus balanced logistic regression -0.027 [-0.044, -0.008] (logistic regression better), accuracy -0.001 [-0.006, +0.004].
- Pooled macro-F1 of the rerun predictions used here: majority 0.230; keywords 0.280; logistic regression 2016 / 2019 / 2022 0.312 / 0.294 / 0.253; balanced 0.364 [0.348, 0.379] / 0.356 [0.342, 0.372] / 0.311 [0.296, 0.325]; LightGBM 0.274, balanced 0.330.
- Current model to beat in Phase 2: balanced TF-IDF logistic regression from 2016 (macro-F1 0.361 [0.345, 0.376] as logged in MLflow run 5b354e60c5124c0d93841ca93559b9c0; 0.364 in the rerun), with per-class F1 discussion about 0.20, documentation about 0.10 and enhancement about 0.23. Documentation stays weak for every model.
- Dataset: as above · Commit: 210a649 · MLflow run: see the entries above.

## 2026-12-13 · Phase 1 · reproducibility of the logistic regression fits
- Finding: the logged MLflow runs (commit cf139d4) and a rerun (commit 210a649) agree exactly for the majority and keyword rows and for the unweighted logistic regression (2016: 0.312 and 0.312), but the class-weighted fits differ slightly: pooled macro-F1 balanced 2016 0.361 logged vs 0.364 rerun, 2019 0.360 vs 0.356, 2022 0.314 vs 0.311 (unweighted 2019 0.295 vs 0.294, 2022 0.254 vs 0.253).
- Cause, tested (2019 start, fold 2023-01, balanced, 17,347 training rows, 250,000 features): refitting in the same process is bit-identical (0 of 2,920 predictions differ, identical coefficients), and two single-thread fits are bit-identical, but a default-thread fit and a single-thread fit differ in 8 of 2,920 predictions (0.3%); both converge (106 and 120 iterations, no warning). Multi-threaded BLAS adds floating-point sums in a different order, so the optimizer stops at slightly different points inside its tolerance.
- Size: about 0.003-0.004 macro-F1, well inside the +-0.016 bootstrap interval, but not zero. Fix: the logistic regression now fits under one BLAS thread (about 15% slower), so a fixed thread count gives identical results. Results above were produced before the pin; reruns will differ from them by about this amount. Results are deterministic for a fixed thread count on one machine; they are not guaranteed bit-identical across different BLAS builds.
- Dataset: as above · Commit: 210a649 (this finding) · MLflow run: n/a

## 2026-12-14 · Phase 1 · error analysis of the balanced logistic regression (validation folds only, test unused)
- Model and split: `tfidf_lr_balanced`, 2016 start, the four pooled validation folds (n = 10,357); predictions from the logged run (MLflow pooled run 5b354e60c5124c0d93841ca93559b9c0). Notebook `notebooks/02_error_analysis.ipynb` (stored without outputs because it shows raw issue text). The test period was not used.
- Overall: 1,820 errors (17.5%). Confusion matrix rows true / columns predicted (bug, discussion, documentation, enhancement): bug 8302, 384, 67, 97; discussion 634, 145, 15, 34; documentation 218, 38, 23, 5; enhancement 258, 57, 10, 70. Recall / precision: bug 0.938 / 0.882, discussion 0.175 / 0.232, documentation 0.081 / 0.200, enhancement 0.177 / 0.340.
- Biggest confusions: discussion to bug 634 (35% of errors, 77% of true discussions), bug to discussion 384, enhancement to bug 258 (65% of true enhancements), documentation to bug 218 (77% of true documentation). These four are 1,494 of the 1,820 errors (82%).
- Slices (error rate): MEMBER-authored 7.4% (n = 857) against 17.3% CONTRIBUTOR and 19.1% NONE; very long bodies (over 5,000 characters) 4.8% (n = 373); issues with the regression flag 3.7% (n = 1,549) against 20.0% without; body length otherwise, code blocks and validation period show no clear pattern (16.6% to 18.5% by fold).
- Hand tagging: 100 errors, 25 from each of the four biggest pairs (seed 42), read by the assistant from the title and the first ~330 characters of the body. One reader, not verified by a maintainer, so the tags are judgement. Counts: label-noise 47 (text is an ordinary bug report; the label looks like a later triage or process decision), ambiguous 31 (honestly bug, feature or discussion), model-miss 18 (clear bug, wrong prediction; all in bug to discussion), docs-content 3, needs-context 1. By pair: discussion to bug 20 label-noise / 5 ambiguous; documentation to bug 19 label-noise / 3 docs-content / 2 ambiguous / 1 needs-context; enhancement to bug 17 ambiguous / 8 label-noise; bug to discussion 18 model-miss / 7 ambiguous.
- Rough weighting to the 1,494 errors in those four pairs (sample shares times pair size): label-noise about 51%, ambiguous about 29%, model-miss about 18%, other about 2%. This is an estimate from 25 per pair; the remaining 326 errors in smaller pairs were not read.
- Reading: a large part of the weakness on discussion, documentation and enhancement is not recoverable from the issue text at creation time, so a better text model has less headroom than macro-F1 0.36 suggests. Genuine model misses are concentrated in bug predicted as discussion.
- Dataset: DVC md5 raw 85e5d396ae9a25fd5e6a7c057b479937, cleaned fb077d8721b1db4a1952a95969b7414f · Commit: see the PR merge commit · MLflow run: 5b354e60c5124c0d93841ca93559b9c0 (predictions source); no new model was trained.

## 2026-12-14 · Phase 1 · area labels, quick check (validation folds only, exploratory)
- Method: `scripts/phase1/area_check.py`. Same folds and 2016 training start as the type task; areas are multi-label (28 `topic:*` labels, 26 present in the validation folds), so one logistic regression per area (balanced class weights, alpha 0.1, one BLAS thread) on word 1-2-gram TF-IDF of title plus the first 5,000 body characters, vocabulary fitted on the training rows only. Rows with no area label are excluded (a missing label is not "no area"): pooled validation n = 10,228. An area is predicted at probability 0.5, and the top-scored area is always kept. Test period not used.
- Pooled results: precision@1 (top-scored area is a true area) / micro-F1 / macro-F1 over the areas present: logistic regression 0.758 / 0.692 / 0.671; area-name keyword match 0.330 / 0.408 / 0.421; most-frequent area (editor) for every issue 0.342 / 0.277 / 0.020. Precision@1 per fold: 0.752, 0.769, 0.759, 0.751.
- Per-area F1 for the large areas: editor 0.77 (n = 3,503), rendering 0.76, 3d 0.70, gui 0.69, gdscript 0.72, animation 0.80, physics 0.80, audio 0.86. Weak: thirdparty 0.23, core 0.39, platforms 0.44, plugin 0.43.
- Reading: areas are far more recoverable from the text than the type labels (type macro-F1 0.36 against a 0.23 majority baseline; area macro-F1 0.67 against 0.42 for a keyword match). The areas are not comparable to the type numbers (different task, different metric over more classes). Not yet done: bootstrap intervals, a hand read of errors, tuning; this is one untuned feature view, and it is not logged in MLflow (exploratory check, no logged run).
- Dataset: DVC md5 raw 85e5d396ae9a25fd5e6a7c057b479937, cleaned fb077d8721b1db4a1952a95969b7414f · Commit: see the PR merge commit · MLflow run: n/a.
## 2026-12-14 · Phase 1 · type task under alternative label schemes (post-hoc collapse, validation folds only)
- Method: `scripts/phase1/label_schemes.py` collapses the saved 4-class predictions (pooled validation, n = 10,357; nothing retrained; test unused) and scores macro-F1 with 95% week-resampled bootstrap intervals. Macro-F1 is not comparable across schemes (fewer classes raise it mechanically); only the gap to the baselines inside a scheme means anything.
- Four classes: majority 0.230, keywords 0.280, logistic regression unweighted 0.312, balanced (2016 start) 0.364 [0.348, 0.379]. Three classes (bug / enhancement / other = discussion + documentation): 0.307, 0.357, 0.411, 0.460 [0.443, 0.478]. Binary bug vs non-bug: 0.461, 0.506, 0.558, 0.617 [0.603, 0.631]; accuracy 0.854, 0.848, 0.858, 0.840.
- Gap of balanced logistic regression over always-bug: +0.134 (four classes), +0.153 (three), +0.156 (binary). Merging classes changes the improvement very little; it mostly raises the headline.
- Note: the balanced rows come from the rerun predictions saved at commit 210a649 (0.364), not the logged MLflow run (0.361); see the reproducibility entry above. Dataset: DVC md5 raw 85e5d396ae9a25fd5e6a7c057b479937, cleaned fb077d8721b1db4a1952a95969b7414f · MLflow run: n/a (post-hoc scoring of saved predictions).

## 2026-12-14 · Phase 1 · area error analysis, hand-read sample (validation folds only)
- Model and split: the area quick check above (one-vs-rest balanced logistic regression, 2016 start, pooled validation n = 10,228; test unused). `scripts/phase1/area_errors.py` rebuilds the sample (seed 42) and holds the tags; predictions come from `scripts/phase1/area_check.py` (not logged in MLflow, exploratory).
- Sample: 59 issues, read by the assistant from the title and the first ~260 body characters. One reader, not verified by a maintainer, so the tags are judgement. 30 random top-1 misses (the top-scored area is not a true area; 2,476 of 10,228 issues, 24%), plus issues where core (10), platforms (10) or thirdparty (9 available) is a true area that was not predicted.
- Tags, all 59: ambiguous 29 (the prediction or another area is also defensible, because labels are incomplete or overlap), model-miss 18 (the text names the area), resolution-label 6, needs-context 4 (title only or empty body), label-questionable 2.
- Top-1 misses (n = 30): ambiguous 18, model-miss 10, label-questionable 1, needs-context 1. So roughly 60% of top-1 misses look defensible and roughly a third look like real misses; with n = 30 that third is very rough (about plus or minus 9 points). Taking it at face value, about 8% of issues (a third of 24%) are clear misses, against the 24% the metric shows.
- core missed (n = 10): 9 ambiguous, 1 model-miss. "core" behaves like a catch-all label that sits beside another area (gdscript, editor, rendering).
- platforms missed (n = 10): 6 model-miss. The text names the platform (Android, macOS, HTML5, DX12/Windows, Linux) and the model still misses it; this looks fixable with better features or a fine-tuned model.
- thirdparty missed (n = 9): 6 resolution-label (a driver, browser or hardware cause found after triage, for example PowerVR, AMD, Safari, VSync memory growth), 1 model-miss (embree named in the text), 1 ambiguous, 1 needs-context. This label is mostly not recoverable from the report.
- Reading: area errors are mostly defensible alternates or specific, fixable misses, while the type errors were about half label noise. Areas look like the better primary target, with core and thirdparty treated as known-noisy labels. Caveats: small sample, one reader, only top-1 misses and three weak areas were read (false positives were not), no bootstrap intervals on the area scores yet.
- Dataset: DVC md5 raw 85e5d396ae9a25fd5e6a7c057b479937, cleaned fb077d8721b1db4a1952a95969b7414f · Commit: see the PR merge commit · MLflow run: n/a.
