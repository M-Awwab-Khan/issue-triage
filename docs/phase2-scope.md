# Phase 2 scope: fine-tuned and "System One" models

Status: **proposal for review.** Decided so far (2026-12-15, recorded in [decisions.md](decisions.md)): the
evaluation protocol (section 5), the role of flags (section 2) and tracking (section 6). The other open decisions at the end are not
decided yet. Measured numbers come from [results.md](results.md) (entry
"Phase 2 scoping measurements"); estimates are marked as estimates.

## 1. Goal and the bars to beat

One shared encoder answers several questions about an issue in a single forward pass (a "System One"
model, see the Phase 2 section of [PLAN.md](PLAN.md)). It must beat the balanced TF-IDF logistic regressions
from Phase 1 on the same time-based split, with the paired macro-F1 interval entirely above 0.

| Head | Metric | Validation (pooled folds) | Test period (scored once, do not re-score) |
|---|---|---|---|
| Area (primary) | macro-F1 | 0.655 | **0.635** [0.621, 0.646] |
| Area | micro-F1 / precision@1 | 0.692 / 0.753 | 0.698 / 0.760 |
| Type (secondary) | four-class macro-F1 | 0.379 (C = 1) | **0.360** [0.335, 0.384] |
| Type | bug vs non-bug macro-F1 | not recorded at C = 1 | 0.621 [0.605, 0.636] |

The test period is used once, at the end, for the final chosen configuration (same rule as Phase 1).

## 2. Heads and their data

Measured before the test period (settled labels, created before 2025-01-01) and in the test period:

| Head | Population | Before test | Test |
|---|---|---|---|
| Type (4-way softmax) | exactly one type label | 35,277 | 7,945 |
| Area (28-way multi-label, BCE) | at least one area label | 40,849 | 9,034 |
| Flags (4 binary: regression, crash, usability, performance) | all settled issues | 54,023 | 10,727 |

- **Training one model on all three** means each issue only contributes to the heads it has a label for
  (a masked loss): 7,512 issues have an area but no type, and all issues have flags. This is a design
  point to defend: a missing label is not a negative.
- **Flags are report-only (decided).** Phase 1 built no flag baseline, so there is no bar. Their positive rate also
  moves over time (regression 7.6% before the test period against 15.5% in it, performance 1.0% against
  2.6%), so they are reported, not claimed, until a logistic regression baseline exists.
- Known weak spots carried from Phase 1: label noise in discussion, documentation and enhancement; the
  core and thirdparty areas; and areas that appear only late (`i18n`, 35 issues, all in the test period;
  `vfx`, 5), which no model trained on earlier data can predict.

## 3. Input and truncation

Input is title and original body only (no leakage), as `title [SEP] body`. Measured token lengths
(sample of 4,000 issues before the test period): median about 280, 90th percentile about 740, 95th about
1,230. Share longer than 512 tokens: 17% (DeBERTa-v3-small), 19% (ModernBERT-base), 19.5% (DistilBERT);
longer than 1,024: about 6%.

- Default max length **512**, with **head + tail truncation** (keep the start and the end; the middle of a
  long body is usually a log). Try title always kept.
- ModernBERT-base supports much longer inputs, so one experiment compares 512 against 1,024 tokens.
  DeBERTa-v3-small and DistilBERT stay at 512.

## 4. Models

Parameter counts are approximate and must be checked on the model cards.

| # | Model | Role | Approx. params | Notes |
|---|---|---|---|---|
| E0 | Frozen sentence embeddings (a small bge/MiniLM-class model) + linear heads | cheap middle step: does fine-tuning matter at all? | 30-110M, frozen | no GPU needed to start |
| E1 | DistilBERT, full fine-tune | pipeline smoke test, speed reference | ~66M | |
| E2 | DeBERTa-v3-small, full fine-tune | main contender | ~140M with embeddings | 512 tokens |
| E3 | ModernBERT-base, full fine-tune | main contender | ~150M | 512 then 1,024 tokens |
| E4 | ModernBERT-base + LoRA, rank 8 / 16 / 32 | full vs LoRA table (PLAN.md) | adapters only | compare trainable params, time, memory |
| E5 | Loss variants on the best encoder: BCE with class weights, focal; per-area thresholds on validation | imbalance | - | |
| E6 | Liquid AI `d1-omni-600M`: zero-shot, then LoRA | System One comparison | to verify | licence, real size, fine-tuning and distillation terms must be read on the model card first; CPU p95 must be measured |

Not used: unaffiliated community "Jev" clones (see decisions.md, System One entry).

**Seeds.** Fine-tuning has seed-to-seed variance that logistic regression does not. Every claim about the
final candidate uses at least 3 seeds, reported as mean and spread, and the paired comparison uses the
median-seed (or seed-averaged) predictions; the search runs use one seed and are labelled as such.

## 5. Evaluation protocol (decided: last fold for the search)

Phase 1 pooled four 6-month folds. Fine-tuning every candidate on four folds is about four times the GPU cost.

- **Decided:** search on the **last fold only** (train before 2024-07-01, validate 2024-07-01 to
  2025-01-01), with the logistic regression's predictions on the same fold as the paired comparison. Then
  retrain the chosen configuration on all history before 2025 (`make_final_split`) and score the test period
  once. Cost: wider intervals (about 2,900 validation issues), and a risk of fitting one fold, which is why
  the chosen model is also checked on one earlier fold.
- Not chosen: all four folds for every candidate (cleaner, about four times the GPU time).
- Before either: re-run the tuned type logistic regression (C = 1) on the chosen fold(s) and save its
  predictions, so the paired comparison has the right reference (the Phase 1 tuning runs did not keep them).

## 6. Where the pieces run

- **Data:** `python scripts/dvc_r2.py pull -r r2 clean` on Kaggle or Colab ([dvc-remote.md](dvc-remote.md)).
- **Training:** Kaggle or Colab GPU. Rough budget, an **estimate to confirm on E1**: a base-size encoder at
  512 tokens on about 40k issues for 3 epochs is on the order of an hour on a T4-class GPU, so E2-E6 are
  roughly 15-25 GPU hours in total. The free-tier quotas and session limits (Kaggle roughly 30 GPU hours a week
  with long session caps; Colab free is not guaranteed) must be checked before planning around them.
- **Tracking (decided: run records replayed into the local MLflow):** the MLflow server runs on the laptop at 127.0.0.1, which Kaggle and Colab
  cannot reach. Proposed: the notebook writes a run record (JSON of params and metrics, predictions Parquet,
  git commit, dataset md5) to the Kaggle output and R2; a local script replays it into MLflow with the same
  tags. The rule "no number without an MLflow run" then still holds. Alternative: expose the server through a
  tunnel (more moving parts, and an open port to the project database host).
- **Serving later:** ONNX export, int8 quantization, CPU p50/p95 at batch 1 and 16 against the target p95 under 100 ms.

## 7. Who writes what

Per [AGENTS.md](../AGENTS.md), you write and can defend the core pieces; I scaffold, review and test.

- **You write:** the plain PyTorch training loop (loss with head masking, optimizer and scheduler, evaluation,
  early stopping, checkpointing). I explain and review it.
- **I write:** the tokenization and head+tail truncation, the dataset and collate function (with the masks),
  the model module skeleton (shared encoder, three heads), configs, the notebook runner, the run-record
  import into MLflow, the calibration and ONNX export code, and tests.

## 8. Proposed PR sequence

1. This scoping PR (document and measurements).
2. Flag baseline and the C = 1 logistic regression predictions on the chosen fold(s).
3. Data module (tokenize, head+tail, dataset with masks) with tests, and the notebook skeleton that pulls from R2.
4. Your training loop, reviewed, with a smoke run (E1) that gives the real GPU-time numbers.
5. Experiments E0 to E4, then E5, then E6, each with a results.md entry.
6. Calibration (reliability diagram, ECE, temperature scaling), error analysis, ONNX export and latency.

## 9. Decisions

Decided (2026-12-15):
1. **Protocol:** last fold only for the search, then one test scoring of the retrained winner (section 5).
2. **Flags:** report-only, with a logistic regression baseline built first (section 2).

3. **Tracking:** run records replayed into the local MLflow (decisions.md, 2026-12-15).

Still open:
4. **System One arm timing:** encoders first, then `d1-omni-600M` (proposed), or d1 earlier?
5. **Loss and threshold choices** are left to experiments E5, not decided now.
