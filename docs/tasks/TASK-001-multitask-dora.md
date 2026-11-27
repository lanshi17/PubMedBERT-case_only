# TASK-001 — Multi-task relevance + case-design training project

Owner: yangzs
Protocol: v2
Type: feature
Tier: T2
Tooling: repo-native (client=omp 19.2.1, date=2026-11-27)
Risk: medium
Design status: draft
Implementation: implemented
Verification: passed
Evidence: unknown
Evidence refs: EVIDENCE-001
Supersedes: none
Superseded by: none

## Objective

Create a standalone, config-driven project that trains one PubMedBERT + DoRA
encoder with two heads (relevance and case design) in one run, and ships the
data preparation, grouped cross-validation, final checkpoint, per-task
threshold/calibration, inference, tests, and operating docs.

## Acceptance conditions

- AC-1: `prepare-data` derives `relevance` and `case` labels from either
  canonical columns or source `label` + `design` columns.
- AC-2: one forward pass returns both task logits from one shared document
  feature.
- AC-3: missing task labels are masked; a batch with only one task still trains.
- AC-4: grouped CV and inner validation never share a `group_id`.
- AC-5: per-task thresholds and temperatures are fitted on OOF data and saved in
  `config.json`; inference applies them.
- AC-6: the full training loop, final checkpoint, and prediction CLI run on a
  tiny local model without network access to the model weights.

## Scope

- Target entities: `SPEC-001`, `ADR-001`, `REQ-001`.
- ChangeSet: n/a (new repository).
- Write scope: `src/pb_multitask/**`, `tests/**`, `configs/**`, `docs/**`,
  `README.md`, `AGENTS.md`, `pyproject.toml`, `Makefile`, `data/README.md`,
  `.gitignore`.
- Protected paths: `AGENTS.md`, `configs/multitask_dora.yaml`,
  `docs/SPEC.md`, `docs/ADR-0001-multitask-shared-encoder.md`.
- Dependencies: `torch`, `transformers`, `peft`, `scikit-learn`, `pandas`,
  `numpy`, `PyYAML`.

## Design notes (design → code)

`docs/ADR-0001-multitask-shared-encoder.md` chooses one shared chunk-pool DoRA
encoder and two linear heads over two separate models or a cascade. The
implementation keeps a single feature tensor per document and a masked
multi-task loss; thresholds and temperature scaling remain per task so the two
decisions are independently tunable. The project is standalone and does not
import the source screening repository.

## Trace table (code → design)

| Entity | Implementation | Verification |
| --- | --- | --- |
| `REQ-001` | `src/pb_multitask/config.py`, `cli.py` | `tests/test_config.py` |
| `SPEC-001` AC-1 | `data.py::prepare_frame` | `tests/test_data.py::test_design_regex_labels` |
| `SPEC-001` AC-2 | `modeling.py::MultiTaskClassifier` | `tests/test_model.py::test_shared_features_and_two_heads` |
| `SPEC-001` AC-3 | `losses.py::MultiTaskLoss` | `tests/test_losses.py::test_missing_task_is_masked` |
| `SPEC-001` AC-4 | `splits.py::split_cv`, `split_train_val` | `tests/test_splits.py` |
| `SPEC-001` AC-5 | `metrics.py`, `pipeline.py::train_final` | `tests/test_metrics.py`, `tests/test_trainer_smoke.py` |
| `SPEC-001` AC-6 | `trainer.py::Trainer`, `inference.py` | `tests/test_trainer_smoke.py` |
| `ADR-001` | `modeling.py`, `trainer.py` | `tests/test_model.py`, `tests/test_losses.py` |

## Baseline / reproduction

Feature: n/a. The source project's separate-model numbers are recorded in
`README.md` as reference baselines, not as results of this joint model.

## Verification

| Check | Command | Result | Evidence |
| --- | --- | --- | --- |
| Tests | `make test` | passed (26 tests) | `docs/evidence/EVIDENCE-001.md` |
| Lint | `make lint` | passed | `docs/evidence/EVIDENCE-001.md` |
| Types | `make typecheck` | passed | `docs/evidence/EVIDENCE-001.md` |
| End-to-end smoke | `pb-multitask train --config configs/smoke_cpu.yaml --limit 300` | passed (2 folds + final) | `artifacts/smoke/` |
| Prediction CLI | `pb-multitask predict --config artifacts/smoke/config.json ...` | passed (2 rows) | `/tmp/scores.jsonl` (ephemeral) |
| Docs links | `check-docs-links.py --root . docs README.md AGENTS.md data/README.md` | passed | `docs/evidence/EVIDENCE-001.md` |

## Risks / open questions

- Task interference is unmeasured; the joint model may underperform the
  separate case-only model. Mitigation: compare per-task AP on identical folds;
  adjust task weights or add task-specific adapters only if the gap is material.
- The smoke run uses `hf-internal-testing/tiny-random-bert` and is a wiring test,
  not a quality result.
- `prepare-data` assumes the source schema (`label`, `design`); other corpora
  must map their columns in a config before training.
- The repository is new and has no CI; all checks are local-only.
