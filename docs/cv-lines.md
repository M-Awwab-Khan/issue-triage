# CV lines

Every number here comes from `docs/results.md` (the entry is named in each row). Use a line only as written, or shorter; do not add a stronger claim. Each line has a caveat that you should be ready to state if asked. This replaces the templates in PLAN.md section 10, several of which would have been false (see the end).

## Lines you can use

1. Built an end-to-end ML system that triages GitHub issues for `godotengine/godot` in shadow mode (read-only on the target, writes only to a sandbox repository): data pipeline, models, a retrieval-based answer service, deployment on an arm64 server through GitHub Actions, observability and monitoring.
   - Source: README, Phases 0 to 8. Caveat: it has triaged a sandbox repository and a replay of Godot issues; there is no prospective quality number on Godot yet (first live scores from 2026-12-26).

2. Fine-tuned ModernBERT-base as a multi-head classifier (area, type, flags) and raised area macro-F1 from 0.635 (balanced logistic regression) to 0.670 on a time-based test split of 9,034 issues (paired difference +0.035, 95% interval [+0.025, +0.045]).
   - Source: Phase 2 final entry. Caveat: the type head (macro-F1 0.371) did not clearly beat its baseline (0.360); three seeds, mean 0.667, sd 0.005.

3. Compared full fine-tuning with LoRA (rank 16, 3.4M of 149M parameters, 2.3%): LoRA scored 0.016 lower on area macro-F1 (0.653 against 0.670, interval [-0.025, -0.007]), so the full model was kept.
   - Source: Phase 2 final entry. Caveat: one LoRA seed; this is a negative result and should be presented as one.

4. Fine-tuned a MiniLM first stage for duplicate-issue retrieval (MRR 0.416 to 0.496 on 700 held-out queries) and evaluated two zero-shot cross-encoder rerankers (ms-marco-MiniLM, bge-reranker-base), none of which improved MRR (paired differences from -0.165 to -0.004), so they were rejected.
   - Source: Phase 3 entries (duplicates, rerank test). Caveats: one repository, held-out 2025 queries; only marked duplicates are known, so recalls are lower bounds; the fine-tuned model has served the similar-issue suggestions since 2026-12-24 (results.md, same date; p95 213 ms on the server), over a static index of issues up to 2026-12-13 that is rebuilt by hand. The +0.429 MRR against the old path is mostly an index effect; the model's own gain over bge-base on the same index is +0.076 [+0.054, +0.097]. Quote the +0.076, not the +0.429.

5. Built a retrieval-augmented answer pipeline over the Godot docs with an abstain gate and a programmatic citation check: it answered 75.5% of answerable held-out questions and declined 98.6% (71 of 72) of questions the docs cannot answer.
   - Source: Phase 4 entries. Caveat: answer quality is model-judged, no human rated it; on real bug reports it answers 23% and retrieval is the bottleneck.

6. Built a LangGraph agent and an MCP server (five read-only tools); evaluated the agent against the plain pipeline and rejected it (answer rate 0.687 against 0.755, about 9 times slower). Tested prompt-injection defences at four layers.
   - Source: Phase 4 entries. Caveat: injection test samples are 10 to 40 cases, so zero observed hits still leaves an upper bound of about 7% to 26%; a rule-based guard let 11 of 40 attacks through a model that obeys every instruction.

7. Built an evaluation system (golden sets, written metric tolerances, prompt versioning) wired into CI so that a pull request that regresses a gated metric cannot merge.
   - Source: Phase 5 entries. Caveat: model-judged metrics are advisory because the judge was not shown to agree with people.

8. Deployed the service (queue, worker, poller, signed webhook) on an Oracle arm64 server with a CI-built image and an automatic deploy on push to `main`; on a sandbox repository a new issue was triaged in a median of 5 seconds (p95 6 s, 12 synthetic issues).
   - Source: Phase 6.8 entry. Caveat: synthetic issues from one author; no Godot latency number; the automatic restore after a failed deploy was shown on local Docker only.

9. Instrumented the service with OpenTelemetry, Prometheus, Loki, Tempo and Grafana (four dashboards, one trace from webhook to GitHub write, no issue text in telemetry in the canary runs) and verified alert delivery: stopping the worker reached the chat channel after 80 seconds.
   - Source: Phase 7 roll-up. Caveat: the tracing-overhead rule was not met in its official run (+9.2%; later runs -4.8% and +4.9%).

10. Added live quality monitoring that scores the served model against the maintainers' delayed labels (it reproduces the offline score exactly on 9,034 issues) with a same-size offline reference range, plus drift checks and a burst alert; a plain 28-day mean + 2 sd rule caught 7 of 7 real events in 2025 to 2026 at 1.28 false alarms a month, and no learned detector beat it.
    - Source: Phase 8.2, 8.3b, 8.4a entries. Caveat: seven real events; the live scores, drift verdict and alerts have not been seen firing live yet; the drift test misses a surge in one rare area.

11. Ran one champion/challenger retraining cycle with the decision rule fixed beforehand: the challenger was not promoted (area macro-F1 +0.014 [-0.011, +0.035] on 797 later issues, below the rule's bar).
    - Source: Phase 8.6 entry. Caveat: one seed each; the sample could not resolve gains below about 0.05; there was no shadow run, canary or scheduler.

12. Had the project owner blind-label 100 issues to measure label noise: the model and the maintainers each disagreed with the owner by similar amounts (area micro-F1 0.752 and 0.775).
    - Source: Phase 8.5 entry. Caveat: one rater, 100 issues, intervals about 10 points wide.

## What I removed or changed from the templates, and why

- "processing `[N]` live issues a day": no live issue count exists to report. Godot receives about 13 issues a day; the system does not yet have a day-by-day live record.
- "Trained an NER model on template-derived silver labels reaching `[F1]` entity F1 on a hand-annotated gold set": the trained tagger (0.776 exact micro-F1) did not beat the rules (0.829), and the reference labels were made by a model and read through, not hand-annotated. Do not use this line. If you mention it, say the rules won.
- "Added a cross-encoder reranker ... improving recall@5": false, neither reranker improved MRR and recall@5 did not improve reliably. Replaced by line 4.
- "Instrumented ... Langfuse ... tracking ... live accuracy": Langfuse was not used, and live accuracy has no prospective number yet. Replaced by line 9.
- "Detected issue-volume anomalies with STL residuals and Isolation Forest, catching k of n": both were tested and neither is what runs. Replaced by line 10.
- "Automated retraining with champion/challenger evaluation and shadow-then-canary rollout through the MLflow registry": no shadow run, no canary and no scheduler were built, and the cycle ended "not promoted". Replaced by line 11.

## Before you send a CV

- Check each number against `docs/results.md` again; the file is the source, not this page.
- Add the live numbers only after they exist (first live scores 2026-12-26, first drift verdict about 2026-12-29), and only from a new `results.md` entry.
