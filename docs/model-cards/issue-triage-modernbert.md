# Model card: issue-triage-modernbert (v1, seed 42)

A multi-task text classifier that reads a GitHub issue (title and original body) and predicts its type, its
area labels and four flags. Built for the godotengine/godot repository as the Phase 2 model of the
issue-triage project. Every number here is copied from `docs/results.md`, where the split, dataset hash,
MLflow run ID and commit are recorded. The figures are measured on one repository and one time period; see
Limits before drawing wider conclusions.

## Model

- **Architecture:** `answerdotai/ModernBERT-base` encoder (149,041,956 parameters in total, all trained) with
  three linear heads on the CLS vector: type (4-way softmax), area (28 sigmoids), flags (4 sigmoids).
  One forward pass answers all three.
- **Input:** `[CLS] title [SEP] body [SEP]`, title cut at 64 tokens, body cut at 6,000 characters, 512 tokens
  in total with the head and the tail of a long body kept. Only the title and the original body are used;
  nothing that did not exist when the issue was opened (comments, later edits, labels) is an input.
- **Decision rules:** type = highest score; areas = every area with probability at least 0.5, and the
  top-scored area is always included (so every issue gets at least one); flags = probability at least 0.5.
- **Training:** full fine-tune, 5 epochs fixed, last epoch kept, AdamW (encoder learning rate 3e-5, heads 1e-3),
  batch 16, mixed precision, unweighted losses summed over the heads, seed 42. About 12,250 s on a Kaggle
  T4. Code: `src/triage/nn/`, run record `f-modernbert-s42`.
- **Serving artifacts:** ONNX (opset 17, dynamic batch and length) in fp32 (597 MB) and dynamic int8 (151 MB).

## Data

- **Source:** public issues of godotengine/godot collected through the GitHub API; labels are the
  maintainers' own labels mapped to the type, area and flag sets in `configs/label_mapping.yaml` (version 1).
  Only issues whose labels had settled are used.
- **Training population:** issues created from 2016-01-01 to 2024-12-31: 40,556 with an area, 35,031 with
  exactly one type, 51,755 with flags. Each head is trained only on the issues that have its label.
- **Test:** issues created from 2025-01-01 (10,727 issues; 9,034 with an area, 7,945 with a type). The split
  is by time, never random. The test period was scored once per configuration; nothing was chosen on it.
- **Privacy:** the raw issue data contains usernames, emails and logs and is not published; usernames are
  hashed in the processed data. The weights were trained on that text and could, in principle, reproduce
  fragments of it, so they are treated as private with the data.
- Dataset hashes (DVC): raw 85e5d396ae9a25fd5e6a7c057b479937, cleaned fb077d8721b1db4a1952a95969b7414f.

## Results (test period, week-bootstrap 95% intervals, 1,000 resamples)

| Task | Metric | This model (seed 42) | Phase 1 baseline (TF-IDF logistic regression) |
|---|---|---|---|
| Area | macro-F1 | 0.670 [0.657, 0.680] | 0.635 [0.621, 0.646] |
| Area | micro-F1 / precision@1 | 0.735 / 0.799 | 0.698 / 0.760 |
| Type | macro-F1 | 0.371 | 0.360 |
| Flags | macro-F1 | 0.564 | no baseline on the test period |

- Area, paired difference against the baseline: +0.035 [+0.025, +0.045] macro-F1 (seeds 43 and 44: +0.026
  and +0.035; all intervals above 0). Seed-to-seed spread of area macro-F1 is 0.005 (mean 0.667 over three
  seeds). No win is claimed for type or flags: no paired comparison was run.
- Per-class type recall: bug 0.966, discussion 0.154, documentation 0.081, enhancement 0.188.
- Flag F1: crash 0.785, performance 0.625, regression 0.555, usability 0.292.
- Area F1 ranges from 0.93 (navigation) to 0 (i18n, vfx); platforms 0.47 and core 0.58 are weak.
- LoRA rank 16 (6.9 MB adapter) reaches area macro-F1 0.653, 0.016 below this model (worse, interval
  [-0.025, -0.007]); the full fine-tune is the one registered.

## Calibration

Raw probabilities are overconfident, most of all for type. One temperature per head fixes the average
(fitted on one half of the test weeks and applied to the other half): type T about 4 (ECE 0.090 to 0.016),
flags T about 2.5 (0.041 to 0.008), area T about 1.5 (area top-1 confidence ECE 0.100 to 0.051). Temperature
scaling never changes a decision. These temperatures came from the test period because the final models have
no held-out validation set; **a deployment must fit its own temperatures on validation or shadow-mode data.**
With scaled confidence at least 0.7 the area head answers 81% of issues at precision@1 0.856, and the type
head 89% of issues at accuracy 0.930.

## Efficiency (CPU, batch 1, real issue lengths: median 429 tokens)

| Format | Threads | p50 / p95 per issue |
|---|---|---|
| fp32 ONNX | 4 / 12 | 1,096 / 1,304 ms; 529 / 670 ms |
| int8 ONNX | 4 / 12 | 719 / 868 ms; 410 / 624 ms |

The original 100 ms target is not met; the budget was relaxed in `docs/decisions.md` (2026-12-17). int8 is
4x smaller and 1.6x faster; its aggregate area macro-F1 matched fp32 on 300 test issues (+0.008, interval
[-0.078, +0.045]) but 20% of area top-1 decisions differ from fp32, so int8 is a speed-for-fidelity trade.
Tokenization adds about 6 ms.

## Intended use

Suggesting a type, areas and flags for newly opened issues in godotengine/godot, in **shadow mode** (the
suggestion is logged and compared with what the maintainers later do) and as an input to a triage assistant
that a person reviews. The system never writes to the target repository.

## Out of scope and limits

- **Other repositories, other label schemes, other languages.** Trained and measured on one repository's
  label history; nothing is known about transfer.
- **Not an automatic labeller.** About one area decision in five is a top-1 miss, and the type head is weak
  for every class except bug (macro-F1 0.37). A hand reading of confident, seed-stable type errors found that
  62% (25 of 40, one reader, unverified) look like ordinary bug reports carrying another label: much of the
  type error is in the labels, not the model. Treat type as report-only.
- **Areas the training period cannot teach:** i18n (no training examples) and vfx (one) score 0; thirdparty
  is mostly a cause found after triage and is rarely readable from the report; core behaves as a catch-all.
- **Drift:** flag base rates shift over time (regression 7.6% before 2025, 15.5% in the test period), and new
  labels appear. Retraining and monitoring are needed; the test-period scores are not a promise about later
  months.
- **Truncation:** about one issue in five is cut at 512 tokens.
- **Untrusted input:** issue text is attacker-controlled. The model only produces scores, but anything built
  on top (prompts, HTML, logs) must treat the text as untrusted.
- **int8:** per-issue decisions differ from fp32 more than the aggregate score suggests (above).

## Licence and provenance

Base model `answerdotai/ModernBERT-base` (Apache-2.0 according to its model card; confirm before any
distribution). The fine-tuned weights inherit the privacy constraint above. The comparison arm
`LiquidAI/d1-omni-600M` is under the LFM Open License v1.0, which legal/compliance has not reviewed; it is not
part of this model.

## Reproduce

`triage replay <run folder>` recomputes the metrics from the saved predictions;
`scripts/phase2/export_onnx.py`, `calibration.py` and `error_analysis.py` produce the export, calibration and
error numbers. MLflow run (experiment `issue-triage/phase2-final`): 7be9145a5f974aa0a0d8ad7ba915fe39;
registered model `issue-triage-modernbert` (see Registry in `docs/results.md`).
