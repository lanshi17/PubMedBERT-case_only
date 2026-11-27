# SPEC-001 — Joint relevance and case-design classifier

Status: draft
Related: REQ-001, ADR-001

## Intent

Train one PubMedBERT + DoRA model that learns relevance screening and case
report / case series detection in a single run. The shared encoder avoids two
passes over the corpus and lets the case head benefit from relevance-labelled
documents; per-task heads preserve independent thresholds and calibration.

## Behavior

Input: a CSV with `doc_id`, optional `group_id`, `title`, `abstract`, `text`,
and per-task labels (`relevance`, `case`, or a `design` column resolved by
regex).

Training:

1. Build chunked examples; a row may have one task label missing.
2. Group-aware k-fold CV; each fold holds out an inner validation split for
   early stopping and threshold selection.
3. One forward pass produces a shared 1536-d document feature; each task head
   produces two logits.
4. Loss is the weighted mean of per-task cross-entropy over rows where that task
   label is present. Missing labels are masked (`-1`), never imputed.
5. Early stopping monitors `mean_ap` or a named task AP; the best epoch is
   restored.
6. The final model trains on all rows for the median best epoch across folds.
7. Per-task temperature and threshold are fitted on out-of-fold scores and saved
   in `config.json`.

Inference: one forward pass returns `P(relevance)` and `P(case)`; decisions apply
the saved thresholds, review margins, and short-text guard.

## Contracts

| Surface | Contract | Notes |
| --- | --- | --- |
| `pb-multitask prepare-data` | source CSV → canonical CSV | Task rules come from config. |
| `pb-multitask train` | config → `artifacts/<run>/` | CV, final checkpoint, `config.json`, `report.md`. |
| `pb-multitask predict` | `config.json` + JSONL/CSV → JSONL | Adds scores and decisions. |
| `config.json` | `model`, `thresholds`, `calibration`, `metrics` | Self-contained for inference. |
| Checkpoint | `model_state`, `task_names` | Loaded with `strict=True`. |

## Acceptance conditions

- AC-1: `prepare-data` writes canonical task columns and preserves `weak` /
  `label_source` — verified by `tests/test_data.py::test_design_regex_labels`.
- AC-2: one forward pass returns both task logits from one shared feature —
  verified by `tests/test_model.py::test_shared_features_and_two_heads`.
- AC-3: a batch with only one task labelled still produces a finite loss —
  verified by `tests/test_losses.py::test_missing_task_is_masked`.
- AC-4: grouped CV and inner validation never share a `group_id` — verified by
  `tests/test_splits.py`.
- AC-5: threshold selection and calibration are finite and saved per task —
  verified by `tests/test_metrics.py` and `tests/test_trainer_smoke.py`.
- AC-6: the training loop runs end to end on a tiny local model without network
  access — verified by `tests/test_trainer_smoke.py`.

## Out of scope

- PDF acquisition, corpus screening, the hard-negative rule layer, API/MCP
  serving, and Hugging Face upload.
- Human annotation UI.
- Cross-encoder reranking.

## Open questions

- Does joint training improve the case head over the separate case-only model at
  equal labels? Requires the full corpus run; not established by unit tests.
- Should relevance use a task-specific adapter rather than a shared one? Deferred
  until the joint baseline is measured.
