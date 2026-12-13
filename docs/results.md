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
