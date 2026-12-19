// The pre-registered decision rules of Phases 1–3 and what happened to each.
// Every number here is copied from docs/results.md or docs/decisions.md (see `source`).
import type { VerdictKind } from "../lib/types";

export type Rule = {
  id: string;
  phase: string;
  page: string;
  title: string;
  rule: string;
  outcome: string;
  verdict: VerdictKind;
  date: string;
  source: string;
};

export const RULES: Rule[] = [
  {
    id: "1.T",
    phase: "Phase 1",
    page: "/phase-1-baselines/",
    title: "Adopt a tuned logistic-regression setting only if it beats the default",
    rule: "A tuned C / threshold is adopted only if its paired macro-F1 interval against the default is above 0 on the pooled validation folds.",
    outcome: "Type: C = 1 adopted (+0.017 [+0.005, +0.029]). Area: no trial beat the default, default kept.",
    verdict: "adopted",
    date: "2026-12-14",
    source: "Phase 1 complete: tuned type setting adopted, bars for Phase 2",
  },
  {
    id: "2.A",
    phase: "Phase 2",
    page: "/phase-2-deep-learning/",
    title: "The transformer must beat the Phase 1 baseline on the test period",
    rule: "Area macro-F1, paired difference against the balanced logistic regression on the same test issues, 95% interval above 0.",
    outcome: "ModernBERT seed 42: +0.035 [+0.025, +0.045]; seeds 43 and 44 also above 0 (+0.026, +0.035).",
    verdict: "met",
    date: "2026-12-17",
    source: "Phase 2 · FINAL: ModernBERT-base multi-head, 3 seeds, and LoRA r16, TEST PERIOD",
  },
  {
    id: "2.L",
    phase: "Phase 2",
    page: "/phase-2-deep-learning/",
    title: "CPU latency: p95 under 100 ms per issue",
    rule: "Quantized ONNX model, CPU, p95 per issue under 100 ms (the original Phase 2 'done when').",
    outcome: "Best p95 624 ms (int8, 12 threads), 868 ms at 4 threads. Budget relaxed afterwards to 1,000 ms for asynchronous triage, with that recorded as chosen after the measurement.",
    verdict: "missed",
    date: "2026-12-17",
    source: "Phase 2 · ONNX export, int8 and CPU latency of the final ModernBERT (seed 42)",
  },
  {
    id: "2.T",
    phase: "Phase 2",
    page: "/phase-2-deep-learning/",
    title: "Tuned per-area thresholds",
    rule: "Keep sigmoid ≥ 0.5 unless tuned thresholds (cross-fitted) give a clear, consistent gain.",
    outcome: "At most +0.010 macro-F1, inside the noise and inconsistent; per-area thresholds no better than one global value. Fixed 0.5 kept.",
    verdict: "dropped",
    date: "2026-12-16",
    source: "Keep the fixed 0.5 area threshold; no tuned thresholds",
  },
  {
    id: "3.3",
    phase: "Phase 3",
    page: "/phase-3-duplicates/",
    title: "A cross-encoder reranker improves duplicate retrieval",
    rule: "Rerank the first stage's top 50; paired MRR against the first stage on the 700 test queries.",
    outcome: "Both zero-shot rerankers lowered MRR (top 50: −0.080 and −0.165, intervals below 0) and 10 pairs already cost 1,291 ms p50 on CPU. No reranker.",
    verdict: "not-met",
    date: "2026-12-18",
    source: "Phase 3.3 · duplicate detection: cross-encoder reranking of the MiniLM top 50 (negative result)",
  },
  {
    id: "3.4",
    phase: "Phase 3",
    page: "/phase-3-duplicates/",
    title: "Contrastive fine-tune beats the zero-shot bi-encoder",
    rule: "Seed 42 paired MRR difference to zero-shot MiniLM on the 700 test queries, 95% week bootstrap, lower bound above 0; seeds 43 and 44 as a robustness check.",
    outcome: "+0.080 [0.058, 0.102] (seed 42); seeds 43, 44: +0.071 and +0.074, intervals above 0.",
    verdict: "met",
    date: "2026-12-18",
    source: "Phase 3.4 · duplicate detection: contrastive fine-tune of MiniLM (pass rule met)",
  },
  {
    id: "3.7",
    phase: "Phase 3",
    page: "/phase-3-ner/",
    title: "A token classifier trained on silver labels beats the rules",
    rule: "Paired exact micro-F1, model minus rules, on the 200 gold issues, 95% interval above 0.",
    outcome: "−0.012 [−0.028, +0.008]: a tie. The model reproduces the rules (0 of 233 entities outside template fields found by either).",
    verdict: "not-met",
    date: "2026-12-19",
    source: "Phase 3.7 and 3.8 · NER: token classifier vs the rule extractor on the gold set (pass rule NOT met)",
  },
  {
    id: "R1",
    phase: "Phase 3",
    page: "/phase-3-ner/",
    title: "Widened rules beat narrow rules on a fresh test set",
    rule: "Paired exact micro-F1, widened minus narrow rules, 150 fresh test issues, interval above 0. Rules frozen at a git tag before any test label was read.",
    outcome: "+0.190 [+0.148, +0.242]. Widened rules (0.829) became the extractor.",
    verdict: "met",
    date: "2026-12-19",
    source: "NER round 2, rules · widened rules vs narrow rules on a fresh test set (pass rule R1 met)",
  },
  {
    id: "R2",
    phase: "Phase 3",
    page: "/phase-3-ner/",
    title: "A tagger trained on the widened labels beats the widened rules",
    rule: "Paired exact micro-F1, model minus widened rules, 150 test issues, interval above 0.",
    outcome: "−0.053 [−0.079, −0.032]: the model is worse than the rules it learned from.",
    verdict: "not-met",
    date: "2026-12-19",
    source: "NER round 2, model · token classifier trained on widened silver labels vs the widened rules (pass rule R2 NOT met)",
  },
  {
    id: "N1",
    phase: "Phase 3",
    page: "/phase-3-summarization/",
    title: "The judge catches wrong-thread summaries (negative controls)",
    rule: "At least 90% of 50 negative controls have mean faithfulness ≤ 2.5, and lower than the model summaries.",
    outcome: "All 50 got mean faithfulness 1.00 (model summaries 4.00).",
    verdict: "met",
    date: "2026-12-19",
    source: "Phase 3.11 · summary judge, claim check and the owner's 50 ratings (pass rule N1 met, J1 NOT met)",
  },
  {
    id: "J1",
    phase: "Phase 3",
    page: "/phase-3-summarization/",
    title: "The LLM judge agrees with the owner's ratings",
    rule: "Quadratic-weighted kappa ≥ 0.60 and Spearman ≥ 0.70 on faithfulness and on the mean of the three criteria (50 items).",
    outcome: "Faithfulness Spearman 0.66 [0.42, 0.83] < 0.70 (0.24 on real summaries only). Judge scores are supplementary, never a quality claim.",
    verdict: "not-met",
    date: "2026-12-19",
    source: "Phase 3.11 · summary judge, claim check and the owner's 50 ratings (pass rule N1 met, J1 NOT met)",
  },
];
