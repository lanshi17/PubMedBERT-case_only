# TASK-002 — Retrain the joint model on the prenatal corpus

Owner: yangzs
Protocol: v2
Type: exploration
Tier: T1
Tooling: repo-native (client=omp 19.2.1, date=2026-11-27)
Risk: low
Design status: n/a
Implementation: implemented
Verification: passed
Evidence: EVIDENCE-002
Evidence refs: EVIDENCE-002
Supersedes: none
Superseded by: none

## Objective

Retrain the joint PubMedBERT + DoRA model on the prenatal genetic-variant corpus
carried over from `02_Reproduction/10_genetic-variant-screening` (974 documents:
relevance 699/275, case design 376/488/110 missing), and record the resulting
per-task metrics next to the source project's separate-model baselines.

## Acceptance conditions

- AC-1: `pb-multitask train --config configs/multitask_dora.yaml` completes all
  5 folds and the final model on `data/case_relevance.csv` without changing code.
- AC-2: `artifacts/multitask/config.json` carries both task thresholds and
  temperatures fitted on out-of-fold scores.
- AC-3: the checkpoint loads through `pb-multitask predict` and emits both
  task scores and decisions.
- AC-4: fold metrics are compared with the reference baselines (relevance test
  AP 0.885; case-only 5-fold AP 0.987 ± 0.009, F1 0.938 ± 0.021).

## Scope

- Write scope: `artifacts/multitask/**`, `docs/evidence/EVIDENCE-002.md`,
  `docs/tasks/TASK-002-retrain-prenatal.md`, `README.md` (results table only).
- Protected paths: untouched — no config, spec, ADR, or source change.
- Data: `data/case_relevance.csv` (gitignored, 974 rows, derived from the
  source project's `data/labeled_papers.csv`).

## Environment note

The project `.venv` shipped CPU-only torch (`2.15.0+cpu`). The run used the
source project's CUDA environment (`torch 2.15.0+cu132`, RTX 4060) via
`PYTHONPATH=src`, because the same code and config run unchanged there. A CUDA
torch install into the project `.venv` was started in parallel; the predict
check below is repeated there once it lands.

## Baseline / reproduction

Reference (separate models, same encoder/chunking, different split protocol):

| Model | Task | Metric |
| --- | --- | --- |
| Relevance DoRA + rules | relevance | test AP 0.885; gold-49 AP 0.762 |
| Case-only DoRA | case design | 5-fold test AP 0.987 ± 0.009; F1 0.938 ± 0.021 |

## Results

5-fold CV on 974 rows (composite strata over both labels, 685 train / 94 inner
val / 195 test per fold):

| Fold | Relevance AP | Relevance F1 | Case AP | Case F1 | Best epoch |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.9144 | 0.8897 | 0.9946 | 0.9664 | 4 |
| 1 | 0.9305 | 0.9110 | 0.9899 | 0.9024 | 3 |
| 2 | 0.9201 | 0.8904 | 0.9797 | 0.9125 | 4 |
| 3 | 0.9384 | 0.9030 | 0.9901 | 0.9065 | 4 |
| 4 | 0.9433 | 0.8954 | 0.9904 | 0.9136 | 2 |
| mean | **0.9293 ± 0.0108** | **0.8979 ± 0.0081** | **0.9889 ± 0.0049** | **0.9203 ± 0.0234** | |

Each fold takes ~11 min on the RTX 4060 (671–674 s train+val for ≤4 epochs).
Final model: 974 rows, 4 epochs (median best epoch). Per-task OOF thresholds,
temperatures and metrics land in `artifacts/multitask/config.json`; see
EVIDENCE-002 for exact commands and timings.
