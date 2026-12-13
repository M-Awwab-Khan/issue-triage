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
