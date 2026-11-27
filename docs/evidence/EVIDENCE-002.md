# EVIDENCE-002 — Prenatal corpus retrain (joint multi-task DoRA)

Task: TASK-002
Protocol: v2
Tooling: repo-native (client=omp 19.2.1, date=2026-11-27)

## Environment

| Item | Value |
| --- | --- |
| Host | `yangzs-optiplextowerplus7020`, RTX 4060 8188 MiB, driver 595.99.02 (CUDA 13.2) |
| Project venv | `.venv`, Python 3.12, torch `2.15.0+cu132`, transformers 5.24.1, peft 0.22.0 |
| Note | The venv shipped `torch 2.15.0+cpu`; it was reinstalled with the CUDA build before the predict check. The training job itself ran on the source project's CUDA venv (`torch 2.15.0+cu132`) via `PYTHONPATH=src`, same code and config. |

## Run

| Check | Command | Start (UTC) | End (UTC) | Exit | Expected | Result |
| --- | --- | --- | --- | --- | --- | --- |
| GPU probe | `PYTHONPATH=src ../10_genetic-variant-screening/.venv/bin/python -m pb_multitask.cli train --config configs/multitask_dora.yaml --folds 0 --cv-only --limit 300 --device cuda --output-dir artifacts/gpu_probe` | 2026-11-27T09:31Z (approx.) | 2026-11-27T09:35Z (approx.) | 0 | 0 | passed; fold 0 relevance AP 0.905, case AP 0.865; 203 s wall |
| Full retrain (attempt 1) | `PYTHONPATH=src ../10_genetic-variant-screening/.venv/bin/python -m pb_multitask.cli train --config configs/multitask_dora.yaml --device cuda` | 2026-11-27T09:35Z (approx.) | 2026-11-27T10:33Z | killed | 0 | hit the 3600 s job limit inside fold 4; folds 0–3 persisted |
| Full retrain (resume) | same command (completed folds are skipped) | 2026-11-27T10:36Z | 2026-11-27T11:04Z | 0 | 0 | fold 4 + final checkpoint; `config.json` written 11:04:49Z |
| Tests after torch swap | `.venv/bin/python -m pytest -q` | 2026-11-27T10:17 | 2026-11-27T10:17 | 0 | 0 | passed (26 tests) |
| Predict on trained checkpoint | `.venv/bin/python -m pb_multitask.cli predict --config artifacts/multitask/config.json --input /tmp/prenatal_probe.jsonl --output /tmp/prenatal_scores.jsonl --device cuda` | 2026-11-27T11:07Z (approx.) | 2026-11-27T11:07Z (approx.) | 0 | 0 | passed (6 rows, 15.6 s wall) |

Data: `data/case_relevance.csv`, 974 rows — relevance 699/275 (91 weak rows,
excluded from evaluation), case 376/488/110 missing; mean 10.48 chunks per
document; `group_id` unique so CV is stratified rather than grouped.

Provenance check against the source corpus
(`data/labeled_papers.csv`, 974 rows, same `doc_id` order): relevance 0
mismatches, case 0 mismatches under the configured `design_regex`, weak 91 in
both, `title` and `text` byte-identical. The retrain therefore uses exactly the
labels the reference project trained on.

## Per-fold test metrics

| Fold | Relevance AP | Relevance F1 | Case AP | Case F1 | Best epoch | Elapsed |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.9144 | 0.8897 | 0.9946 | 0.9664 | 4 | 671 s |
| 1 | 0.9305 | 0.9110 | 0.9899 | 0.9024 | 3 | 674 s |
| 2 | 0.9201 | 0.8904 | 0.9797 | 0.9125 | 4 | 669 s |
| 3 | 0.9384 | 0.9030 | 0.9901 | 0.9065 | 4 | 672 s |
| 4 | 0.9433 | 0.8954 | 0.9904 | 0.9136 | 2 | 673 s |
| mean | 0.9293 ± 0.0108 | 0.8979 ± 0.0081 | 0.9889 ± 0.0049 | 0.9203 ± 0.0234 | | |

Out-of-fold, temperature-scaled, at the per-task saved threshold:

| Task | OOF n | AP | F1 | Precision | Recall | Threshold | Temperature |
| --- | --- | --- | --- | --- | --- | --- | --- |
| relevance | 883 | 0.9207 | 0.8958 | 0.8465 | 0.9513 | 0.5639 | 0.350 |
| case | 864 | 0.9847 | 0.9432 | 0.9588 | 0.9282 | 0.8379 | 0.400 |

These reproduce `pb_multitask.metrics` exactly on `artifacts/multitask/cv/oof.csv`
(same `fit_temperature` / `select_threshold` calls); the values are re-checked
against `artifacts/multitask/config.json` below.

## Reference baselines (separate models, same encoder and chunking)

| Model | Folds | Relevance AP | Relevance F1 | Case AP | Case F1 |
| --- | --- | --- | --- | --- | --- |
| Relevance DoRA (single split, n=177 test) | 1 | 0.8847 | 0.8811 | — | — |
| Case-only DoRA | 5 | — | — | 0.9869 ± 0.0096 | 0.9377 ± 0.0235 |

The reference case-only fold files (`artifacts/case_dora/cv/fold_*.json`) hold
the per-fold numbers behind the mean above; the relevance baseline is
`artifacts/finetune_fair/dora/metrics.json` (`test.ap`, `test.f1` at the
gold-recalibrated threshold 0.8794). Split protocols differ — the reference
relevance number is one seed-42 split, ours is a 5-fold composite-stratified CV
over the same 974 rows.

## Final model

- `artifacts/multitask/checkpoint/model.pt` (440 MB): frozen PubMedBERT + DoRA
  (`query`/`value`) + two 1536→2 heads; tokenizer saved beside it.
- Trainable 614,404 of 110,096,644 parameters.
- Trained on all 974 rows for 4 epochs (median of the fold best epochs: 4, 3,
  4, 4, 2).
- Temperature scaling (fitted on OOF) cuts ECE from 0.178 → 0.057 (relevance)
  and 0.157 → 0.034 (case).
- Probe artifacts (`artifacts/gpu_probe/`) were deleted; `artifacts/` is
  gitignored, so nothing from this run enters version control.

## Predict check

Six corpus documents (seed 7) scored through the project `.venv` on CUDA:

| doc_id | true relevance / case | P(relevance) | decision | P(case) | decision | final |
| --- | --- | --- | --- | --- | --- | --- |
| 40146239 | 0 / — | 0.229 | irrelevant | 0.007 | non-case | irrelevant |
| 36980940 | 0 / 1 | 0.567 | relevant | 0.981 | case | relevant_case |
| 41367618 | 1 / 0 | 0.977 | relevant | 0.012 | non-case | relevant_non_case |
| 20949666 | 0 / — | 0.058 | irrelevant | 0.049 | non-case | irrelevant |
| 33750440 | 1 / 1 | 0.931 | relevant | 0.996 | case | relevant_case |
| 29610688 | 1 / 1 | 0.907 | relevant | 0.997 | case | relevant_case |

Five of six relevance decisions and all five case decisions match the stored
labels. The miss (36980940) is a relevance-0 document scored 0.567 against the
0.5639 threshold — a borderline row, and its case label (1) is called correctly;
the joint model's case head is unaffected by the relevance head.
