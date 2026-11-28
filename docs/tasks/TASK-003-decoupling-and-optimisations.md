# TASK-003 — Decouple task/domain layers, then run the optimisation list

Owner: yangzs
Protocol: v2
Type: refactor
Tier: T2
Tooling: repo-native (client=omp 19.2.1, date=2026-11-27)
Risk: medium
Design status: implemented
Implementation: implemented
Verification: passed
Evidence: EVIDENCE-003
Evidence refs: EVIDENCE-003
Supersedes: none
Superseded by: none

## Objective

Prepare the project for downstream tasks in other specialty domains without
editing the model package, then work the eight optimisations identified after the
prenatal retrain in order.

## Scope

- Write scope: `src/pb_multitask/**`, `tests/**`, `configs/**`,
  `plugins/**`, `scripts/**`, `docs/**`, `README.md`.
- Out of scope: `docs/SPEC.md`, `docs/ADR-0001-multitask-shared-encoder.md`
  (protected, unchanged).
- The rule layer is *not* imported by the package: it ships as
  `plugins/prenatal_rules.py`, referenced only by configuration.

## Decoupling decisions

1. Task names, decision labels and the final combination move into config
   (`data.tasks.<task>.decision`, `output.final`). `src/pb_multitask/decisions.py`
   holds `task_decision()` and `combine_final()`; both are task-name agnostic.
2. Domain post-processing is a plugin seam (`src/pb_multitask/plugins.py`): the
   config names `module:function` or `file.py:function`; the callable receives
   `(record, scores, task_decisions)` and returns task decisions to override. The
   final label is recomputed afterwards by the configured combiner.
3. `data.group_from_column` derives `group_id` from any column; `cv.save_fold_models`
   keeps fold checkpoints; `training.final_val_frac` adds early stopping to the
   final fit. All three are config-only.
4. Artifacts gain a `tasks` and `output` block (schema 2); the predictor keeps a
   small fallback for pre-schema-2 files.

## Acceptance conditions

- AC-1: `make check` passes; no domain module is imported by the package.
- AC-2: a new task can be declared in YAML and trained/evaluated without code
  changes (covered by tests on config parsing and the combiner).
- AC-3: items 1-8 are executed or explicitly closed with a measurement.

## Results

Numbers and commands in `docs/evidence/EVIDENCE-003.md`. Summary:

1. Grouped-by-year CV leaves AP unchanged (relevance 0.9293 → 0.9274, case
   0.9889 → 0.9879) but triples relevance variance; per-fold thresholds become
   unusable when the inner validation split is 36-52 rows.
2. Relevance threshold policy `target_recall` → `max_f1`: 0.5639 → 0.5891, F1
   0.896 → 0.899 OOF, 0.871 → 0.877 on test-177, 0.706 → 0.735 on gold-40.
3. Prenatal rules as an opt-in plugin: +precision, −recall; F1 −0.051 on
   test-177, +0.038 on gold-40. Production config keeps them off.
4. Three seeds: relevance AP 0.9311 ± 0.0019, case 0.9881 ± 0.0008; a same-seed
   repeat moved the mean by −0.004 (GPU non-determinism), so the readable
   resolution is ~0.01 AP.
5. Fold-model ensemble (cross-fitted, 4 models per document): relevance AP
   0.9149 → 0.9369 (+0.0221), case 0.9882 → 0.9935 (+0.0053). Enable with
   `cv.save_fold_models: true` and `predict --ensemble`.
6. `short_text` removed from the production config (never fires: shortest
   document 411 characters).
7. Training speed: measured, GPU-bound; no change.
8. Final fit with a 5% holdout early-stops at epoch 2; on the 49 held-out rows
   it scores relevance F1 0.895 / case F1 0.973, while the contaminated fit
   reaches 0.919 / 1.000 — the expected optimism gap.
