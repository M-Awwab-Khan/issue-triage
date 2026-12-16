# Decisions

One entry per decision that shapes the project. Newest first.

Format:

```
## YYYY-MM-DD · decision in one line
- Why:
- Alternatives considered:
- Consequences:
```

## 2026-12-16 · Keep the fixed 0.5 area threshold; no tuned thresholds
- Why: E5b (results.md) tuned one global and per-area thresholds with out-of-block cross-fitting on three recorded runs. Gains were at most +0.010 area macro-F1, mostly inside the noise, inconsistent between 2 and 4 blocks, and per-area thresholds were no better than one global value. Per-area thresholds also overfit areas with few positives and add a per-area parameter table to deploy and monitor.
- Decision: the decision rule stays `sigmoid >= 0.5`, top-scored area always included, for the search and the final run. `triage.nn.thresholds` and `scripts/phase2/threshold_study.py` stay as the analysis. Revisit only if a final model shows clear miscalibration (the calibration step of Phase 2 will measure it).
- Alternatives: one global tuned threshold (+0.007 to +0.010 point gain, not reliable); per-area thresholds (not better). Consequence: rare-area performance has to come from training (loss weighting, more data, a better encoder), not from decoding.

## 2026-12-16 · E5 weights the positives of each area by (negatives / positives) ** 0.5, capped at 20
- Why: area macro-F1 treats all 28 areas equally and rare areas score low (E1b, E3 are only tied or slightly ahead of the logistic regression on it). With plain binary cross-entropy a rare area is almost always 'no', so predicting 'no' costs little. A positive weight makes missing a present area cost more.
- Decision: `TrainSettings.area_weight_power` (0 = off, the default, so earlier runs are unchanged) and `area_weight_max`. The weight of area a is `clip(((N - n_a) / n_a) ** power, 1, max)` from the training rows that have an area label, never from validation. First test: power 0.5, cap 20 on DistilBERT at 8 epochs against E1b (same seed and settings). The 0.5 decision threshold stays; a separate threshold search is a later experiment so the two effects are not mixed.
- Alternatives: full inverse frequency (power 1, weights in the thousands for the rarest areas, unstable); focal loss; per-area threshold tuning (later, E5b); resampling. Consequence: weighting pushes probabilities up for rare areas, so precision on them may fall and calibration changes; calibration is measured later with temperature scaling.

## 2026-12-15 · The replay may record a dirty-tree run, only with a stated reason
- Why: the first real run record (E1 DistilBERT) came back with `git_dirty = true` from a Kaggle session, most likely because of leftover nested clone folders that git sees as untracked. Re-running for 47 minutes only to get a clean flag was judged not worth it by the project owner; editing the flag would have erased what the notebook reported.
- Decision: `triage replay` still refuses a dirty record by default. With `--accept-dirty "<reason>"` it records the run anyway: the MLflow run keeps `git_dirty = true` as reported and gets a `dirty_override` tag with the reason; the results.md entry says so. Records now also list the changed and untracked files (`git_changes`, at most 50 lines), so the cause can be checked next time. Nothing else in the replay checks is relaxed (dataset md5, agreement between the notebook and the recomputed scores, no second replay).
- Alternatives: re-run clean (cleaner, 47 minutes of GPU time); edit the record (rejected, it falsifies what was reported). Consequence: a run recorded this way carries a weaker reproducibility claim; use a clean run for any number that goes into the README, a CV or the final claim.

---

## Open decisions

- Label mapping: the final target set (starting point in the 2026-12-13 target-repo entry below; finalize against the dataset)
- Hosting provider for the server
- LLM provider for summaries and the agent

## 2026-12-15 · Phase 2 tracking: run records replayed into the local MLflow
- Why: the MLflow server runs on the laptop (127.0.0.1) and Kaggle and Colab cannot reach it. The project rule is that no number goes into results.md without an MLflow run with the commit and dataset hash.
- Decision: a training notebook on Kaggle or Colab does not talk to MLflow. It writes a **run record** and saves it with the run's outputs (the platform's output folder, and the R2 bucket): a JSON file with the run name, params, per-epoch and final metrics, the git commit the notebook was run at, the dataset md5 read from `dvc.lock`, the seed, timings, and GPU type; plus the validation or test predictions as Parquet (issue number, truth, prediction, probabilities) so paired comparisons and error analysis can be recomputed locally. A local script (written in the next steps) replays each record into the local MLflow server as a run with the same tags as Phase 1 (`git_commit`, `git_dirty`, `dvc_raw_md5`, `dvc_processed_md5`, `label_mapping_version`) and attaches the predictions and the record. Metrics that go into results.md are recomputed locally from the predictions with `src/triage/eval`, not copied from the notebook.
- Alternatives considered: a tunnel to the laptop server (more moving parts, an open port on the machine that holds the project database, and it fails when the laptop is asleep); a hosted MLflow server (a new service and cost, and the private data would sit on another host).
- Consequences: a notebook cannot be trusted by its own printout; only a replayed run counts. The record format and the replay script need tests (next steps). Secrets (R2 keys) reach the notebook through the platform's secret store and never appear in a record.

## 2026-12-15 · Phase 2 evaluation protocol: last fold for the search; flags are report-only
- Why (protocol): fine-tuning costs hours of GPU per run, and Phase 2 will try about 12 to 15 configurations. Scoring each on all four validation folds would multiply the GPU cost by about four. The free Kaggle and Colab quotas are limited.
- Decision (protocol): search on the last fold only (train before 2024-07-01, validate 2024-07-01 to 2025-01-01, about 2,900 issues), with the logistic regression's predictions on the same fold as the paired reference. The chosen configuration is retrained on all history before 2025 (`make_final_split`) and the test period is scored once. The winner is also checked on one earlier fold, to limit the risk of fitting one window. Before the search, the tuned type logistic regression (C = 1) is re-run on the chosen fold(s) with its predictions saved.
- Why (flags): the four flag heads (regression, crash, usability, performance) are cheap to add to a shared encoder, but Phase 1 built no flag baseline, so there is nothing to beat, and their positive rates drift over time (regression 7.6% before the test period, 15.5% inside it).
- Decision (flags): add the flag heads and report their numbers, but they are not a success criterion. A logistic regression flag baseline is built first (same shape as the area baseline); only after that can flags become a real comparison.
- Alternatives considered: all four folds for every candidate (cleaner, about four times the GPU time); dropping flags (less work, loses the one-pass type, area and flags story).
- Consequences: validation intervals on one fold are wider (about 2,900 issues), so small differences between candidates may not be resolvable; claims about the final candidate still need at least 3 seeds. The open items in `docs/phase2-scope.md` section 9 (tracking, System One timing, loss and threshold choices) are not decided here.

## 2026-12-14 · Cloudflare R2 as the cloud DVC remote, cleaned layer only
- Why: Phase 2 trains on Kaggle or Colab, which cannot reach the laptop folder used as the local DVC remote. R2 is S3-compatible (DVC's S3 backend works with an endpoint URL), has a free tier far above our size (cleaned layer 47 MB), and charges no egress fees for downloads from notebooks.
- Decision: add an `r2` remote (bucket `issue-triage-dvc`, prefix `issue-triage`) next to the local one, which stays the default. Push only the `clean` stage outputs (cleaned Parquet and report). The raw export (usernames, emails) is not uploaded. The bucket is private; credentials live only in `.env` or the notebook platform's secrets and reach DVC through `scripts/dvc_r2.py`. Setup and the Kaggle/Colab recipe are in `docs/dvc-remote.md`.
- Verified: a fresh checkout with no `data/` pulled both files and the Parquet's md5 matched `dvc.lock`.
- Alternatives considered: Google Drive remote (OAuth friction in notebooks), AWS S3 (egress fees, more setup), DagsHub storage (another account, and the data is private), Kaggle Datasets (would publish or share the dataset).
- Consequences: after any `dvc repro`, commit `dvc.lock` and push to R2 before a notebook pulls; the raw layer cannot be rebuilt from the cloud copy (it needs the Postgres sync); if a key is ever exposed, revoke the R2 token and create a new one.

## 2026-12-14 · Phase 1 complete: tuned type setting adopted, bars for Phase 2
- Why: the tuning rule (adopt only if the paired interval beats the default) adopted C = 1 for the type model (+0.017 [+0.005, +0.029]) and kept the default for the area model (no trial beat it). The test period was then scored once (results.md), with the settings already fixed. Phase 1 "done when": test numbers with MLflow run IDs are in results.md, and the error analyses (type and area) note the top confusions.
- Bars for Phase 2 (test period, scored once, do not re-score): area balanced logistic regression macro-F1 0.635 [0.621, 0.646], micro-F1 0.698, precision@1 0.760; type balanced logistic regression (C = 1) four-class macro-F1 0.360 [0.335, 0.384], bug vs non-bug 0.621 [0.605, 0.636]. A Phase 2 model must beat these on the same split with the paired macro-F1 interval above 0. During development Phase 2 chooses settings on the validation folds (area 0.655, type 0.379) and the test period is scored once at the end, as in Phase 1.
- Alternatives considered: extending the type grid below C = 1 (a second round on the same folds, more optimism; left for Phase 2 if the logistic regression is still the comparison); re-scoring the test set with C = 10 for comparison (would be a second look at the test set).
- Consequences: the earlier type bar (0.361 to 0.364, C = 10) is superseded by the tuned one for new comparisons; the test period must not be used again for selection. Known limits carried into Phase 2: label noise in discussion, documentation and enhancement; core and thirdparty areas; new areas such as i18n that appear only in later periods.

## 2026-12-13 · Label mapping v1 kept as is; known biases and an open training-window choice
- Why: the EDA (results.md, 2026-12-13 EDA entry) shows the mapping is usable: 85% of issues since 2021 have an area, 77% a single type, and the form-driven text is consistent from 2022 (99% use the issue form). No change to `configs/label_mapping.yaml`.
- Known biases to carry into every model card and result: (1) type is heavily imbalanced (bug 64%, enhancement 2.7%, documentation 1.6%); (2) at N = 3 days, enhancement (79.7% within 3 d) and documentation (82.1%) labels are applied later than bug (92.2%), so late-labelled issues of those classes appear as `none` and bug is slightly over-represented; (3) 4% of issues have conflicting type labels and `type` is null for them; (4) areas vfx (6), i18n (35), assetlib (69), multiplayer (134) are too small to learn and should be dropped or merged at Phase 1 time (they stay in the dataset); (5) label usage drifts by year (bug share 55-72%, enhancement and documentation shrinking), and labeling is concentrated in a few maintainers.
- Alternatives considered: widen N to 7 days (+2 points of coverage, delays live evaluation), or add a "late-labelled" class (not defensible: it is an artifact of timing).
- Consequences: Phase 1 reports per-class metrics and macro-F1 with these limits stated; the train/val/test split is time-based. Open for Phase 1 (not decided here): the training window. EDA suggests starting at 2022-01-01, when the issue form reached 99% and labeling coverage was high (single type 80%, any area 91% in 2021-2022), but 2023 has the weakest labeling (31.5% with no type), so check the effect of including it.
- Calendar note for Phase 8: stable minor releases raise weekly volume by a median of about 28% (4.x releases about 45%); the anomaly detector should treat release dates as a known regressor, not as anomalies.

## 2026-12-13 · Phase 1 setup: MLflow in Compose with SQLite, split contract, proposed windows (open)
- MLflow: server in Docker Compose (`deploy/mlflow/Dockerfile`, version pinned to the client, 3.18.1), SQLite backend and artifacts on a volume, artifacts served over HTTP, bound to 127.0.0.1:5000. Why: simplest thing that gives a tracking server and registry UI now; the file store is in maintenance mode in MLflow 3. Alternative: Postgres backend (needs an init script for an existing volume); consequence: move to Postgres when the stack is deployed (Phase 6).
- Every run is tagged with the git commit (and dirty flag) and the DVC md5 of the raw and processed datasets, read from `dvc.lock`, plus the label mapping version. A result without these does not go in results.md.
- Split: `make_time_split` is left for the project owner to write (AGENTS.md). Its contract (time order, half-open periods, a purge gap so no training label was set during the validation period, disjoint, deterministic, order-independent, loud failure on bad config) is in `src/triage/train/splits.py` and enforced by `tests/test_splits_contract.py` (xfail until implemented). The contract was checked against a throwaway reference: a correct implementation passes all 12 tests, one without the purge gap fails 4, a boundary mistake fails 1.
- Windows (proposed, tuned 2026-12-13; still the owner's call): rolling-origin validation with four 6-month expanding-window folds (2023-01 to 2025-01), pooled for model selection, and a final test 2025-01-01 to the latest settled issue, touched once. Reason: one validation window cannot hold enough minority-class examples. Pooled validation has 284 documentation and 395 enhancement examples; the test has 99 and 181 (results.md, window planning entry). Always add bootstrap confidence intervals; with 99 documentation examples a per-class F1 is still uncertain by about 0.1. Caveat: the training-start ablation (2016/2019/2022) is uneven in early folds (a 2022 start trains on only 5,639 issues in the first fold), so compare starts on the later folds.
- Tooling: `train` and `eda` dependency groups are default uv groups, so `uv sync` installs everything.

## 2026-12-14 · Add a "System One" (single-pass decision model) arm to Phase 2
- Why: System One decision models read text plus typed questions once and return calibrated probabilities with no generated tokens. Triage is that shape (type, areas, flags), and a shared encoder with several heads is already the planned Phase 2 design. Open models in the category exist (Liquid AI d1-3B and d1-omni-600M, released October 2026), so comparing them is cheap and informative. The evidence is from web search of secondary coverage; the primary model cards were not read.
- Decision: Phase 2 adds three entries (own multi-head encoder, d1-omni-600M with LoRA, d1 zero-shot) to the model comparison, all against the same bars (area macro-F1 0.655 with a paired interval above 0; type bar as before). PLAN.md Phase 2 is updated.
- Alternatives considered: only encoders (already planned; misses the category); only d1 (a 3B model is unlikely to meet the CPU p95 under 100 ms target); using community Jev clones (unaffiliated, unverified claims, possible terms breach).
- Consequences: before any open decision model is used, verify its licence, its real size and whether fine-tuning and distillation are allowed; vendor GPU latency is not evidence for the CPU budget, so measure p95 on CPU; Phase 2 grows by up to three training or evaluation runs, so GPU time is capped.

## 2026-12-14 · Area becomes the primary target; type stays as a second task
- Why: the area error analysis (results.md) found most area errors are defensible alternates or specific fixable misses (for example platforms where the text names Android or macOS), while about half of the type errors were label noise. The area task also has a clear gap over its baselines (balanced logistic regression macro-F1 0.655 [0.643, 0.665] against 0.408 for keywords and 0.018 for always-editor), and the area is the more useful triage action (who should look at it).
- Decision: area (multi-label, 28 `topic:*` labels) is the primary Phase 2 target, scored by macro-F1 with precision@1 and micro-F1 beside it; the baseline to beat is the balanced logistic regression (macro-F1 0.655, precision@1 0.753, micro-F1 0.692). Type stays as a second task with its own bar (four-class macro-F1 0.361 to 0.364, plus bug vs non-bug beside its baselines), as set in the label-scheme entry. PLAN.md is updated (Phase 1 task list, metrics line, Phase 2 goal).
- Alternatives considered: keeping type as primary (higher label noise, lower ceiling); dropping type (it is already built and logged, and bug vs non-bug is useful on its own).
- Consequences: Phase 2 trains a shared encoder with an area head (multi-label) and a type head; a "beats the baseline" claim on area needs the paired macro-F1 interval above 0 (`paired_difference_multilabel`). Core and thirdparty are treated as known-noisy; the one-example area vfx lowers the absolute macro-F1 by about 0.025 for every model and cancels in paired comparisons.

## 2026-12-14 · Label scheme: keep four types as primary, add bug vs non-bug as secondary, check areas before Phase 2
- Why: error analysis (results.md) shows roughly half of the type errors are label noise, but merging classes does not remove it, it raises the headline. The gap over always-bug is +0.134 / +0.153 / +0.156 for four classes / three classes / binary (results.md, label schemes entry), so a different scheme would not make the model better, only look better. Keeping the four-class macro-F1 keeps Phase 2 on the same bar and the same logged runs.
- Decision: (1) primary metric stays four-class macro-F1 (balanced logistic regression 0.361 to 0.364 to beat, with the paired interval above 0); (2) every comparison also reports binary bug vs non-bug macro-F1 next to its own majority and keyword baselines (binary baselines: majority 0.461, keywords 0.506); (3) before Phase 2, run a small check of the area labels (28 topic labels, multi-label) with the same baseline and a hand read of errors, to see if area is the better primary target. [Superseded for the primary target by the next entry up: area is now primary; the type metric rules in (1) and (2) still apply to the type task.] PLAN.md already lists areas for Phase 1, so no PLAN.md change; if the area check changes the primary target, update PLAN.md then.
- Alternatives considered: three classes with an "other" bucket (mixed bag, weak product signal); dropping discussion rows (removes the hardest rows from the evaluation population, which cannot be known at creation time); switching the primary target to areas now (not yet measured).
- Consequences: Phase 2 claims state the label-noise ceiling; the 0.461 binary majority baseline must appear beside any binary number so the headline is not read as skill.

## 2026-12-14 · Treat type-label noise as a ceiling; decide the label scheme before Phase 2
- Why: hand-reading 100 errors (results.md, error analysis entry) found about half of the errors in the four biggest confusion pairs are issues whose text is an ordinary bug report but whose label is discussion, documentation or enhancement. These labels appear to record a later triage or resolution decision, not what the report says. Only about 18% were clear model misses. So part of the low macro-F1 on the small classes is label noise that no text model can fix.
- Choices that were open (decided in the next entry): (a) keep the four-way task and report macro-F1 together with this noise estimate; (b) merge discussion into an "other" class or drop it; (c) also report bug versus enhancement only, where the labels are more meaningful. Phase 2 must beat the balanced logistic regression under whichever scheme is chosen, and the baseline stays in every comparison.
- Alternatives considered: tuning the logistic regression or LightGBM first (cheap, but would not change the label noise); relabelling by hand (small gain, costs the time that was already judged not worth it).
- Consequences: no Phase 2 claim without stating the noise ceiling; the 100 tags are one reader's judgement and a second reader on about 20 rows would check them; the final test-set scoring still happens once.

## 2026-12-13 · Pin logistic regression to one BLAS thread; baseline model to beat
- Why: multi-threaded BLAS made class-weighted fits differ by about 0.3% of predictions (about 0.003 macro-F1) between otherwise identical runs (results.md, reproducibility entry). The project rule is that a result must be reproducible from a commit plus a data hash, so the fit pins the thread count (`threadpool_limits(1)`), at about 15% more fit time. LightGBM is unchanged and its thread-count determinism is unchecked.
- Baseline to beat in Phase 2: balanced TF-IDF logistic regression from 2016 or 2019 (tied), macro-F1 about 0.36 on the pooled validation folds, +0.084 [+0.066, +0.102] over the keyword rules, at about 2 accuracy points lower. Any fine-tuned model must beat it with a paired interval above 0 and report accuracy next to it.
- Alternatives considered: rerun every logged run with the pin (costs about an hour; the difference is inside the interval, so the logged numbers are kept with the caveat stated); seed averaging (does not address thread-order noise).

## 2026-12-13 · Fitted baselines: training window and class weights (confirmed by paired intervals)
- Training window: the ablation overturns the earlier idea of starting at 2022. Balanced logistic regression scores macro-F1 0.361 (from 2016), 0.360 (from 2019) and 0.314 (from 2022) on the pooled validation folds, so older, differently formatted data helps more than the form-era-only subset. 2016 and 2019 are tied; 2022 is clearly worse. Use 2016 or 2019 for the next models until a paired comparison separates them.
- Class imbalance: `class_weight="balanced"` is better on macro-F1 by about 0.05 and worse on accuracy by about 2.8 points. Macro-F1 is the project's headline metric (decisions entry on evaluation design), so balanced weighting is the default for fitted models, with accuracy reported alongside.
- Time-boxing: LightGBM takes about 170 s per fit at 300 trees, so its settings (150 trees, learning rate 0.2, 20% of columns per tree) are time-boxed defaults, not tuned, and it runs from one training start. Logistic regression's C=10 is also untuned. Both are limits to state wherever the numbers appear.
- Process: a first full run trained everything before logging anything and could not show progress. Runs now need per-split logging, saved predictions (for paired intervals) and parallel training starts.

## 2026-12-13 · Evaluation design for the type task (Phase 1)
- Headline metric: macro-F1 over the four classes, with accuracy as context. Why: bug is about 86% of issues, so accuracy rewards answering "bug" (85.4% with zero skill) and micro or weighted averages are dominated by bug; macro-F1 gives each class equal weight and punishes missing the small ones. Per-class precision, recall and F1 are always reported.
- Conventions: undefined ratios (a class never predicted, or with no examples) count as 0, never as a perfect score; macro averages run over all four classes; labels outside the class list raise an error.
- Uncertainty: 95% percentile bootstrap intervals that resample whole ISO weeks, not single issues, because issues in a week are not independent (releases bring bursts of similar reports). Single-issue resampling would give intervals that are too narrow.
- Claims of "A beats B" need the paired bootstrap interval (both models scored on the same resampled weeks) to lie entirely above 0 on macro-F1; a better point estimate alone is not enough. Example: keywords beat majority by +0.049 [+0.038, +0.061].
- Model selection pools the four validation folds (10,357 issues) because one fold has only about 50 documentation issues. The test period is scored once, for the chosen configuration only.
- Implementation: `src/triage/eval/metrics.py`, written by the agent at the owner's request, checked against scikit-learn on random data and by a mutation check (8 deliberate breaks, all caught after adding a test for the interval level that the first round missed).
- Alternatives considered: weighted-F1 or micro-F1 (dominated by bug); single-issue bootstrap (too optimistic); reporting only the pooled score (hides fold-to-fold drift, so per-fold runs are logged too).

## 2026-12-13 · make_time_split implemented (by the agent at the owner's request) and used for planning counts
- What: `src/triage/train/splits.py`. Boolean masks on `created_at` and `cutoff_at` per period, with the purge gap, returned as copies in canonical (created_at, issue_number) order; bad boundaries or missing columns raise ValueError. All 12 contract tests pass, plus 3 more (inclusive purge boundary to the minute, missing columns, 20 randomized frames). A mutation check broke the implementation six ways (no train purge, exclusive val boundary, no val-to-test purge, inclusive test end, no ordering, strict purge) and the tests caught every one.
- Why one implementation: `describe_windows` (the planning counts) now calls `make_time_split`, so the counts shown by `--dry-run` are what a training run sees. The earlier counts re-implemented the rules and skipped the validation-to-test purge.
- Effect on numbers: the last fold's validation set (2024-07..2025-01) loses the 31 issues created in the last three days of 2024 (their labels settle after the test period starts): 2,321 -> 2,290 issues (discussion 164 -> 160, documentation 50, enhancement 63 -> 61). Pooled validation: 10,357 issues (8,850 / 828 / 284 / 395). Other counts are unchanged.
- Consequences: the `make_time_split` contract in the module docstring is the thing to defend; the next steps use it through `triage train baseline`.

## 2026-12-13 · godot-proposals as a data source: not for the type task; revisit for area, duplicates and RAG
- Why: godotengine/godot-proposals holds the feature requests (12,285 issues, about 1,500-1,900 a year, about 3 a day now), labeled by humans (Calinou, AThousandShips, KoBeWi) with the same `topic:*` taxonomy, but it has NO type labels. Adding it to the type task would label every proposal `enhancement` by which repo it lives in, not by a maintainer's judgment, and its issues follow a different template and style. The model would learn the proposal template, then be tested on in-repo enhancement issues that look different. The deployed system also only sees new godot/godot issues, so the extra data would not match production.
- Decision: keep it out of the Phase 1 type task. Evaluate any use on godot/godot only.
- Possible later uses (not measured, each needs its own ablation): (1) extra training data for the area task (same taxonomy, 12k human-labeled issues, may help small areas like vfx and i18n); (2) duplicate pairs and a retrieval/RAG corpus for Phases 3-4 (proposal discussions and resolutions); (3) a "this is a feature proposal, redirect it" detector, if godot/godot issues are often closed with that advice (frequency not measured).
- Consequences if added: a `repo` column through the raw and cleaned layers, a second sync of about 12k issues, and cleaning rules for the missing type labels. Same privacy rules apply (read-only, hashed usernames, private).
- Alternatives considered: use proposals as the `enhancement` class (rejected: source-driven label and distribution shift); merge enhancement, documentation and discussion into one non-bug class (a modeling option for Phase 1 if per-class numbers stay too noisy).

## 2026-12-13 · Untyped issues: not a class; recover late labels for training rows (provisional)
- Why: the breakdown (results.md, 2026-12-13 no-type entry) shows 72% of the issues with no type at day 3 never get one and are mostly quickly closed (67% within a day), not planned, duplicate or archived: workflow outcomes, not missing labels. Hand-labeling them would add the annotator's judgment, not the maintainers', which is what live evaluation compares against. About 26% of `none` issues did gain a type later.
- Decision (provisional, confirm in Phase 1): the type task trains and evaluates on issues with exactly one type; `none` is not a class. The model may abstain (confidence threshold, as in the plan). Add a config option for the training labels' reference time: day 3 (same as evaluation) or the labels as of the end of the training period, and compare both in Phase 1; evaluation always uses day 3. Hand-labeling is reserved for a small evaluation gold set (enriched for enhancement and documentation), not for training.
- Alternatives considered: a fifth `none` class (it mixes unrelated workflow outcomes and may be partly predictable from the reported engine version rather than the problem); hand-labeling the 9,121 untyped issues (about 75 hours, wrong target).
- Consequences: type metrics are over typed issues only and must say so; the abstention rate on untyped issues is reported separately.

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
