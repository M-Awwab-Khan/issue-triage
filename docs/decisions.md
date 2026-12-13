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

## Open decisions (Phase 0)

- Target repository (criteria in PLAN.md section 3)
- Label mapping: the target type and area labels
- Ground-truth window N (days after creation), from the label-latency analysis
- Hosting provider for the server
- LLM provider for summaries and the agent

## 2026-12-13 · Project domain: GitHub issue triage
- Why: free, continuous real data, and human labels that arrive days later, which makes live accuracy, drift and retraining measurable.
- Alternatives considered: customer support tickets (closer to automation roles, but no delayed ground truth after deployment).
- Consequences: shadow mode on a public repo, active mode only on an owned test repo.
