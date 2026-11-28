# EVIDENCE-003 — Decoupling and optimisation pass

Task: TASK-003
Protocol: v2
Tooling: repo-native (client=omp 19.2.1, date=2026-11-27)

## Environment

Same host and CUDA stack as EVIDENCE-002: RTX 4060 8188 MiB, driver 595.99.02,
project `.venv` with torch `2.15.0+cu132`, transformers 5.24.1, peft 0.22.0.

Experiment chain (`artifacts/run_chain.sh`, 12,971 s wall, exit 0) ran, in
order: artifact regeneration (`--final-only`), seed 43 CV, seed 44 CV, the
ensemble run with `cv.save_fold_models`, and the final fit with a 5% holdout.
Artifacts: `artifacts/multitask/` (regenerated), `artifacts/seed43/`,
`artifacts/seed44/`, `artifacts/multitask_ensemble/` (5 × 440 MB fold
checkpoints), `artifacts/multitask_finalval/`; the year-grouped CV is
`artifacts/multitask_grouped/`.

## Decoupling (code)

| Check | Command | Start (UTC) | Exit | Result |
| --- | --- | --- | --- | --- |
| Lint | `.venv/bin/python -m ruff check src tests` | 2026-11-27T12:05Z | 0 | passed |
| Types | `.venv/bin/python -m mypy src` | 2026-11-27T12:05Z | 0 | passed (14 files) |
| Tests | `.venv/bin/python -m pytest -q` | 2026-11-27T12:05Z | 0 | passed (37 tests) |
| Legacy behaviour | `predict --config artifacts/multitask/config.json --input /tmp/prenatal_probe.jsonl --device cpu` | 2026-11-27T12:24Z | 0 | decisions identical to the pre-refactor run; probabilities differ only at 1e-7 (cpu vs cuda) |

New seams: `src/pb_multitask/decisions.py` (`task_decision`, `combine_final`),
`src/pb_multitask/plugins.py` (file/module plugin loading),
`data.group_from_column`, `cv.save_fold_models`, `training.final_val_frac`,
artifact schema 2 (`tasks`, `output`). Docs: `docs/EXTENDING.md`.

Seam checks beyond the unit tests:

| Check | Command | Result |
| --- | --- | --- |
| Schema-2 decode path | `predict --config /tmp/smoke2/config.json` (tiny model, labels + combiner from config) | identical probabilities to the pre-refactor run; decisions produced from config labels |
| Plugin through the CLI | same config with `output.postprocess: ["plugins/prenatal_rules.py:apply"]` on two documents | NIPT/screening document forced `irrelevant`, case report untouched (`relevant_case`) |
| Ensemble error path | `predict --config artifacts/multitask/config.json --ensemble` | exit 2 with "ensemble requested but no cv/fold_*/model.pt found" |
| Ensemble tool | `scripts/eval_ensemble.py` on a synthetic two-fold staging | ran end-to-end, cross-fitted average computed |

## Item 2 — relevance threshold policy `target_recall` → `max_f1`

Computed on the saved OOF scores (`artifacts/multitask/cv/oof.csv`, T=0.350):

| Threshold | Policy | relevance test-177 F1 | gold-40 F1 |
| --- | --- | --- | --- |
| 0.5639 | target_recall 0.95 | 0.871 | 0.706 |
| 0.5891 | max_f1 | 0.877 | 0.735 |

Test recall is unchanged (0.962); the gain is precision at the same recall.
After regeneration `artifacts/multitask/config.json` holds relevance threshold
0.5891 with OOF AP 0.9207 / P 0.8539 / R 0.9484 / F1 0.8987, and the case task
is unchanged at 0.8379 / F1 0.9432; the artifact also carries the new `tasks`
and `output` blocks (schema 2). The prior artifact (0.5639, `target_recall`) is
recorded in EVIDENCE-002.

## Item 3 — prenatal rules as an opt-in plugin

`plugins/prenatal_rules.py` ports the source rule layer (hard exclusions for
NIPT/screening cohorts, reviews/guidelines, GWAS/prediction; review demotion for
cohort/method wording; case-cue protection). Applied to the same OOF scores at
the `max_f1` threshold:

| Set | Rules | P | R | F1 | Predicted positive |
| --- | --- | --- | --- | --- | --- |
| test-177 | off | 0.806 | 0.962 | 0.877 | 155 |
| test-177 | on | 0.813 | 0.838 | 0.826 | 134 |
| gold-40 | off | 0.581 | 1.000 | 0.735 | 31 |
| gold-40 | on | 0.654 | 0.944 | 0.773 | 26 |

The rules buy precision (+0.007 test, +0.073 gold) and cost recall (-0.124
test). On this model/threshold pair they lose 0.051 F1 on the general test set,
so the production config keeps `postprocess: []`; the seam exists for a
deployment that prices a false positive above a missed paper.

## Item 1 — grouped-by-year CV

`data/case_relevance_year.csv` is produced by `prepare-data` with
`data.group_from_column: year` (28 year groups). Split integrity was verified
from the saved OOF rows: for every fold the years in the test fold are disjoint
from the years in the training folds (overlap empty for all five folds).

| Fold | Test years | relevance AP | relevance F1 | case AP | case F1 | Best epoch |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 4 | 0.9203 | 0.8406 | 0.9778 | 0.8820 | 1 |
| 1 | 6 | 0.8706 | 0.6491 | 0.9842 | 0.8951 | 2 |
| 2 | 4 | 0.9681 | 0.8958 | 0.9957 | 0.9577 | 3 |
| 3 | 5 | 0.9206 | 0.5872 | 0.9937 | 0.9310 | 3 |
| 4 | 4 | 0.9573 | 0.8897 | 0.9878 | 0.9461 | 3 |
| mean | | **0.9274 ± 0.0343** | 0.7725 ± 0.1290 | **0.9879 ± 0.0065** | 0.9224 ± 0.0292 | |

Against the ungrouped CV (EVIDENCE-002): relevance AP 0.9293 ± 0.0108 →
0.9274 ± 0.0343, case AP 0.9889 ± 0.0049 → 0.9879 ± 0.0065. Same-year leakage
was therefore **not** inflating ranking quality here; what changes is variance —
relevance AP spread triples once whole years are held out.

Two protocol defects surfaced, worth fixing before the next domain:

1. Per-fold F1 collapses under grouping (0.7725 ± 0.1290) because the grouped
   inner validation split is 36-52 rows, so the threshold is noise. Selecting it
   from the other folds' OOF scores (leave-one-fold-out) restores F1
   0.8895 ± 0.0124 (relevance) and 0.8598 ± 0.1607 (case).
2. Fold 0 early-stopped at epoch 1 on a 52-row validation monitor; its scores
   were compressed enough that a cross-fold threshold predicted nothing
   (F1 0.54 that fold). `cv.val_frac: 0.12` is too small once groups are large;
   grouped CV should use ~0.25.

## Item 4 — seed / split variability

`--seed` overrides both the training seed and the CV split seed, so two runs
differ in fold assignment *and* model initialisation; the spread below is the
reproducibility of the headline number under a full re-run, not initialisation
noise alone. Fold assignment verified to differ (seed 42 vs 43 fold 0 share 37
of ~185 test documents).

Sampling-noise baseline for the seed-42 OOF scores (2,000 document bootstrap):
relevance AP 0.9207, 95% CI [0.8974, 0.9409]; case AP 0.9847, 95% CI
[0.9774, 0.9911]. A re-run spread smaller than this is not evidence of a
different model.

| Seed | relevance AP | relevance F1 | case AP | case F1 |
| --- | --- | --- | --- | --- |
| 42 | 0.9293 ± 0.0108 | 0.8979 ± 0.0081 | 0.9889 ± 0.0049 | 0.9203 ± 0.0234 |
| 43 | 0.9331 ± 0.0101 | 0.8881 ± 0.0238 | 0.9874 ± 0.0035 | 0.9323 ± 0.0069 |
| 44 | 0.9309 ± 0.0219 | 0.8797 ± 0.0178 | 0.9879 ± 0.0053 | 0.9303 ± 0.0149 |
| across seeds | **0.9311 ± 0.0019** | 0.8886 ± 0.0091 | **0.9881 ± 0.0008** | 0.9276 ± 0.0064 |

(± within a row is the fold-to-fold population SD; the last row's ± is the
sample SD over the three seed means.)

AP is reproducible to ±0.002 across full re-runs — an order of magnitude below
the fold-to-fold spread and far inside the bootstrap CI. F1 is the noisy part
(±0.009 relevance), because it depends on a threshold fitted on 94 validation
rows. Any future A/B on this corpus must move AP by more than ~0.01 to be
readable.

A fourth run repeated seed 42 exactly (fold models kept for the ensemble test):
relevance fold-mean AP 0.9252 vs 0.9293 (−0.0042), case 0.9890 vs 0.9889. So the
seed table understates run-to-run variability — GPU non-determinism moves the
fold mean by ~0.004 while holding the split fixed. Reproducibility floor on the
mean is therefore ~0.005-0.01, not 0.002.

## Item 5 — fold-model ensemble

Method: `cv.save_fold_models` keeps five checkpoints; `scripts/eval_ensemble.py`
scores each fold's test documents with the *other* four fold models averaged
(cross-fitted), and compares with the single-model OOF scores. No member of an
ensemble has seen the documents it scores.

The ensemble run re-uses seed 42, so it doubles as a determinism check: with the
identical configuration and split, fold 0 relevance AP came out 0.9046 against
0.9144 in the original run (−0.0097) and case AP 0.9962 against 0.9946
(+0.0017). GPU non-determinism (AMP + atomics, no `cudnn.deterministic`) is
therefore of the same order as the fold-to-fold spread; per-fold numbers should
never be compared across runs, only pooled means.

Cross-fitted result over all five folds (2,000 bootstrap-free point estimates
because every document is scored out-of-sample by construction):

| Task | Single-model OOF AP / AUC | Ensemble (4 models) AP / AUC | Δ AP |
| --- | --- | --- | --- |
| relevance | 0.9149 / 0.7948 | **0.9369 / 0.8324** | **+0.0221** |
| case | 0.9882 / 0.9899 | **0.9935 / 0.9937** | **+0.0053** |

The relevance gain is five times the same-seed rerun drift and twice the stated
readability floor, so it is real; case is already near-ceiling. Compared with
the original single-model OOF AP (0.9207) the ensemble still gains +0.016. Note
the "single" column is the ensemble run's own fold models (AP 0.9149), not the
original 0.9207, precisely because of the rerun drift above.

## Item 6 — inert `short_text`

`short_text` (min_tokens 128, short_threshold 0.75) never fires on this corpus:
the shortest composed document is 411 characters (~100 tokens) and the 1st
percentile is 6,444 characters, so with `input_mode: full` the short-document
branch is dead. It was removed from `configs/multitask_dora.yaml` (support stays
in code and in `docs/EXTENDING.md` for domains that index short abstracts).

## Item 8 — final fit with a held-out validation split

`configs/multitask_dora_finalval.yaml` sets `training.final_val_frac: 0.05`; the
final fit held out 49 of 974 rows (35 relevance positives, 19 case positives),
selected the best epoch on its validation monitor (epoch 2 of 4, monitor AP
0.9519) and recorded the held-out ids in `config.json`
(`training.final_val_ids`). Thresholds still come from the fold OOF scores.

| Checkpoint on the 49 held-out rows | relevance P / R / F1 | case P / R / F1 |
| --- | --- | --- |
| Final fit with holdout (these ids never trained) | 0.829 / 0.971 / 0.895 | 1.000 / 0.947 / 0.973 |
| Original final fit (trained on all 974, contaminated) | 0.872 / 0.971 / 0.919 | 1.000 / 1.000 / 1.000 |

The contaminated checkpoint memorises the holdout (case F1 1.000), which is the
expected direction and quantifies why the earlier "final model on the test
split" comparison was rejected. The clean row is the honest estimate for the
shipped protocol; on 49 rows its ± is wide enough that only the case gap
(+0.027 F1) is informative.

## Item 7 — training speed

Measured earlier in EVIDENCE-002: 671-674 s per fold; chunking + tokenisation is
~8 s per epoch of that (measured separately on 60 documents, 10 ms/document
chunk+decode, 0.10 s per 658 chunks encode), so the loop is GPU-bound at
`batch_size=2` (5.9 GB peak on an 8 GB card). No code change made.
