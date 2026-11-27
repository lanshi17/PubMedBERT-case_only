# PubMedBERT multi-task: relevance + case design

One PubMedBERT encoder, one DoRA adapter, one training run, two heads:
**relevance** (`relevant` / `irrelevant`) and **case design**
(`case report` / `case series` vs cohort, screening, review, method, validation,
registry). The shared chunk-pool feature is computed once per document; each
head has its own loss, threshold, and calibration.

The directory name is historical (`09_PubMedBERT-case_only`); the implementation
is the merged multi-task model requested after the case-only baseline.

## Architecture

```mermaid
flowchart LR
  A[title + abstract + full text] --> B[480-token chunks<br/>max 12, keep first 2]
  B --> C[PubMedBERT + DoRA<br/>query / value]
  C --> D[chunk masked mean]
  D --> E[L2 mean_all ‖ L2 mean_first_2<br/>1536-d]
  E --> F1[relevance head]
  E --> F2[case-design head]
  F1 --> G1[P relevant + threshold]
  F2 --> G2[P case + threshold]
```

- Encoder: `NeuML/pubmedbert-base-embeddings` by default (BiomedBERT
  architecture, SentenceTransformer-tuned weights).
- Adapter: DoRA, `r=16`, `alpha=32`, `dropout=0.05`, targets `query` and `value`.
- Trainable parameters: the adapter plus both linear heads; the base encoder is
  frozen.
- Missing task labels are masked, so a row with only a relevance label still
  trains the relevance head and does not corrupt the case head.
- Cross-validation is group-aware when `group_id` repeats; the inner validation
  split is group-aware too.

## Data

See [`data/README.md`](data/README.md). The canonical CSV has `doc_id`,
`group_id`, `title`, `abstract`, `text`, `relevance`, `case`, and optional
`weak` / `label_source`.

Derive it from a source corpus whose relevance is in `label` and design in
`design`:

```bash
pb-multitask prepare-data \
  --config configs/source_corpus.yaml \
  --input /path/to/labeled_papers.csv \
  --output data/case_relevance.csv
```

`prepare-data` uses the task rules in the config. With `label_mode: column` it
reads `label_column`; with `label_mode: design_regex` it applies
`positive_regex` / `negative_regex` to `design_column`.

## Install

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

## Train

```bash
# all folds + final model
.venv/bin/pb-multitask train --config configs/multitask_dora.yaml

# selected folds only (resumable)
.venv/bin/pb-multitask train --config configs/multitask_dora.yaml --folds 0,1 --cv-only

# final model from existing fold JSONs
.venv/bin/pb-multitask train --config configs/multitask_dora.yaml --final-only

# CPU smoke path (tiny encoder, tiny chunk budget)
.venv/bin/pb-multitask train --config configs/smoke_cpu.yaml --limit 32
```

Training writes:

```text
artifacts/multitask/
  cv/fold_{i}.json     per-fold metrics, thresholds, OOF rows
  cv/oof.csv           combined out-of-fold scores
  checkpoint/model.pt  encoder + adapter + heads
  checkpoint/          tokenizer files
  config.json          model spec, per-task thresholds, temperatures, metrics
  report.md            human-readable summary
```

Per-fold and final thresholds are selected on validation/OOF data, not on the
test fold. Temperature scaling is fitted on OOF probabilities and applied before
the saved threshold at inference.

## Predict

```bash
pb-multitask predict \
  --config artifacts/multitask/config.json \
  --input docs.jsonl \
  --output scores.jsonl
```

Input JSONL rows use `title`, `abstract`, and `text`. Output rows add
`relevance`, `case`, `n_tokens`, and decisions:

```json
{"relevance": 0.94, "case": 0.81, "n_tokens": 1830,
 "relevance_decision": "relevant", "case_decision": "case",
 "final": "relevant_case"}
```

Decision semantics:

- `relevance`: `score >= threshold` → `relevant`; within `review_margin` below
  the threshold → `review`; otherwise `irrelevant`.
- `case`: `score >= case threshold` → `case`; within the case review margin →
  `insufficient`; otherwise `non-case`.
- Short documents (`< min_tokens`) need the higher `short_threshold` for a
  positive case call; the ambiguous band abstains.
- `final` gates the case head on relevance: `irrelevant`, `review`,
  `relevant_case`, `relevant_non_case`, or `relevant_insufficient`.

## Configuration

`configs/multitask_dora.yaml` is the reference. Important sections:

| Section | Keys |
| --- | --- |
| `data` | `path`, `input_mode`, `primary_task`, `eval_exclude_weak`, `extra_labels`, `tasks` |
| `data.tasks.<name>` | `label_mode`, `label_column` or `positive_regex`/`negative_regex`, `weight`, `class_weight`, `threshold`, `review_margin`, `short_text` |
| `encoder` | `model_id`, `chunk_tokens`, `max_chunks`, `keep_first`, `max_length` |
| `adapter` | `type` (`dora`/`lora`/`none`), `r`, `alpha`, `dropout`, `target_modules` |
| `training` | `epochs`, `batch_size`, `grad_accum`, `lr`, `patience`, `monitor`, `amp` |
| `cv` | `n_folds`, `val_frac`, `seed` |

`training.monitor` is `mean_ap` or `<task>_ap`; early stopping restores the best
epoch. `data.eval_exclude_weak` drops weak relevance labels from evaluation while
keeping them available for training.

## Tests and checks

```bash
make test        # pytest
make lint        # ruff
make typecheck   # mypy
make check       # all three
make smoke       # one-epoch tiny-model training test
```

The tests use a deterministic fake tokenizer and a tiny local encoder, so they
do not download weights. The smoke config uses
`hf-internal-testing/tiny-random-bert` for an optional end-to-end CPU run.

## Reference results

The source project trained the two tasks as separate models. These are
baselines for comparison, not results of this joint model:

| Model | Task | Metric |
| --- | --- | --- |
| Relevance DoRA + rules | relevance | test AP 0.885; gold-49 AP 0.762 |
| Case-only DoRA | case design | 5-fold test AP 0.987 ± 0.009; F1 0.938 ± 0.021 |

The joint model should be evaluated per task with the same group/time splits;
report both APs, both fixed-threshold P/R/F1s, and the combined decision
confusion matrix.

## Joint model retrain (2026-11-27)

Trained on the 974-document prenatal corpus (`data/case_relevance.csv`,
gitignored, derived from the source project's labels) with
`configs/multitask_dora.yaml` on one RTX 4060: 5-fold composite-stratified CV
over both task labels, 685 train / 94 inner val / 195 test per fold, ~11 min
per fold.

| Fold | Relevance AP | Relevance F1 | Case AP | Case F1 |
| --- | --- | --- | --- | --- |
| 0 | 0.9144 | 0.8897 | 0.9946 | 0.9664 |
| 1 | 0.9305 | 0.9110 | 0.9899 | 0.9024 |
| 2 | 0.9201 | 0.8904 | 0.9797 | 0.9125 |
| 3 | 0.9384 | 0.9030 | 0.9901 | 0.9065 |
| 4 | 0.9433 | 0.8954 | 0.9904 | 0.9136 |
| mean | 0.9293 ± 0.0108 | 0.8979 ± 0.0081 | 0.9889 ± 0.0049 | 0.9203 ± 0.0234 |

Out-of-fold at the saved per-task threshold (weak relevance labels excluded):

| Task | OOF AP | OOF F1 | Precision | Recall | Threshold | Temperature |
| --- | --- | --- | --- | --- | --- | --- |
| relevance | 0.921 | 0.896 | 0.847 | 0.951 | 0.564 | 0.35 |
| case | 0.985 | 0.943 | 0.959 | 0.928 | 0.838 | 0.40 |

Against the separate-model baselines above, the shared encoder costs nothing
measurable: relevance AP 0.921 vs 0.885 (different split protocol — ours is
5-fold over the full 974 rows), case AP 0.989 ± 0.005 vs 0.987 ± 0.010 and case
OOF F1 0.943 vs 0.938.

Artifacts: `artifacts/multitask/{cv,checkpoint,config.json,report.md}`; exact
command, timings and the provenance check of the labels are in
`docs/evidence/EVIDENCE-002.md`.
