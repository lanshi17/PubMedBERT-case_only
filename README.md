# PubMedBERT multi-task: relevance + case design

One PubMedBERT encoder, one DoRA adapter, one training run, two heads:
**relevance** (`relevant` / `irrelevant`) and **case design**
(`case report` / `case series` vs cohort, screening, review, method, validation,
registry). The shared chunk-pool feature is computed once per document; each
head has its own loss, threshold, and calibration.

The directory name is historical (`09_PubMedBERT-case_only`); the implementation
is the merged multi-task model requested after the case-only baseline.

## Architecture

<img src="docs/figures/variant_case_architecture.png" alt="Architecture: frozen PubMedBERT with DoRA adapters, two pooling branches, case and variant heads" width="760">

*Figure 1. One frozen PubMedBERT encoder with DoRA adapters feeds a 1536-d
document feature to two heads. Editable source and vector exports:
[`docs/figures/`](docs/figures/variant_case_architecture.drawio)
([SVG](docs/figures/variant_case_architecture.svg),
[PDF](docs/figures/variant_case_architecture.pdf),
[caption and notes](docs/figures/README.md)).*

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
  config.json          model spec, per-task thresholds, temperatures, labels,
                       final combiner, postprocess refs, metrics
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

# optional: average the final checkpoint with the fold models
# (requires a training run with cv.save_fold_models: true)
pb-multitask predict \
  --config artifacts/multitask_ensemble/config.json \
  --input docs.jsonl --output scores.jsonl --ensemble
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
| `data` | `path`, `input_mode`, `primary_task`, `eval_exclude_weak`, `extra_labels`, `group_from_column`, `tasks` |
| `data.tasks.<name>` | `label_mode`, `label_column` or `positive_regex`/`negative_regex`, `weight`, `class_weight`, `threshold`, `review_margin`, `short_text`, `decision` |
| `encoder` | `model_id`, `chunk_tokens`, `max_chunks`, `keep_first`, `max_length` |
| `adapter` | `type` (`dora`/`lora`/`none`), `r`, `alpha`, `dropout`, `target_modules` |
| `training` | `epochs`, `batch_size`, `grad_accum`, `lr`, `patience`, `monitor`, `amp`, `final_val_frac` |
| `cv` | `n_folds`, `val_frac`, `seed`, `save_fold_models` |
| `output` | `final` (`mode`: `gate`/`join`, `gate`, `allow`, `blocked`, `combine`), `postprocess` |

`training.monitor` is `mean_ap` or `<task>_ap`; early stopping restores the best
epoch. `data.eval_exclude_weak` drops weak relevance labels from evaluation while
keeping them available for training. `data.group_from_column` derives
`group_id` from another column (for example `year`) so `cv.n_folds` runs a
grouped split; `cv.save_fold_models` keeps each fold checkpoint for
`predict --ensemble`; `training.final_val_frac` holds out rows so the final fit
early-stops instead of training a fixed epoch count.

Every task name, decision label and final combination is configuration: adding a
task or a specialty domain needs no change to `src/pb_multitask/`. See
[`docs/EXTENDING.md`](docs/EXTENDING.md) for the seams, and
`plugins/prenatal_rules.py` for an opt-in domain post-processor.

## Domains

A domain is one corpus, one config, and optionally one post-processor. The first
downstream task beyond case design ships as `variant_case`: does the document
report a **case with a specific genetic variant**?

- `configs/domain_variant_case.yaml` — three heads (relevance, case, variant)
- `data/variant_case/` — dataset schema; `data/variant_case/gold/` — gold protocol
- `docs/domains/variant_case.md` — label rubric, edge cases, acceptance checks
- `scripts/validate_domain.py` — schema/label/gold checks before training
- `scripts/eval_gold.py` — AP/P/R/F1 on a frozen gold set plus an FN/FP queue

Corpora stay out of git (`data/*/*.csv`); frozen gold CSVs are tracked
(`!data/*/gold/*.csv`). New specialty: copy that layout, do not touch
`src/pb_multitask/`.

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

## Model weights

The trained checkpoint (PubMedBERT + DoRA, `case` and `variant` heads) is
published on the Hub:

- https://huggingface.co/lanshi/variant-case-dora — safetensors weights,
  `config.deploy.json` / `config.deploy_zh.json`, tokenizer, self-contained
  `load_model.py`, evaluation metrics and a model card.

Reproduce the bundle with `scripts/export_hf_bundle.py` and upload with
`scripts/push_to_hf.py --repo-id <user>/variant-case-dora`.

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
| relevance | 0.921 | 0.899 | 0.854 | 0.948 | 0.589 | 0.35 |
| case | 0.985 | 0.943 | 0.959 | 0.928 | 0.838 | 0.40 |

Against the separate-model baselines above, measured on the reference project's
own evaluation sets (both models out-of-sample; ours uses out-of-fold scores):

| Set | Metric | Reference DoRA | Joint model |
| --- | --- | --- | --- |
| relevance test (n=177) | AP | 0.885 | 0.891 |
| relevance test (n=177) | F1 | 0.881 | 0.877 |
| relevance gold (n=40, human-corrected) | AP | 0.783 | 0.706 |
| relevance gold (n=40) | F1 | 0.612 | 0.735 |
| case OOF (n=864) | AP | 0.965 | 0.985 |
| case OOF (n=864) | F1 | 0.944 | 0.943 |

Relevance is a tie with the reference, not a win or a loss: the gold-set AP gap
(0.706 vs 0.783) has a paired-bootstrap 95% CI of [−0.148, +0.229] over the 40
documents, and the AUC gap [−0.256, +0.060]; at each model's own optimum the
joint model actually scores higher F1 there (0.895 vs 0.703). Case design is the
one significant difference: joint AP is +0.020 higher, 95% CI [0.008, 0.034], on
the same 864 out-of-fold rows. Decision agreement: 156/177 (relevance) and
836/864 (case). Caveat: the reference relevance model trained on 3,313 rows (566
curated + 2,747 AHP weak), this one on the 974 curated rows, so relevance is not
data-matched; case is.

Artifacts: `artifacts/multitask/{cv,checkpoint,config.json,report.md}`; exact
command, timings and the provenance check of the labels are in
`docs/evidence/EVIDENCE-002.md`.

### Group-aware check

Re-running the same CV with `group_id` taken from the publication year
(`data.group_from_column: year`, 28 groups, no year shared between train and
test) leaves the ranking unchanged: relevance AP 0.9274 ± 0.0343 vs
0.9293 ± 0.0108 and case AP 0.9879 ± 0.0065 vs 0.9889 ± 0.0049. Same-year
leakage was therefore not inflating the headline numbers on this corpus; what
changes is variance — the relevance AP spread triples — and per-fold F1 becomes
unreliable, because the grouped inner validation split is only 36–52 rows.
Thresholds should be read from out-of-fold scores, not from per-fold validation,
whenever groups are large.

Reproducibility: three full re-runs (`--seed 42/43/44`) give relevance AP
0.9311 ± 0.0019 and case AP 0.9881 ± 0.0008, but repeating seed 42 with the
split fixed moved the relevance fold mean to 0.9252 (−0.0042). Fold-to-fold
spread (0.0108) dominates; treat AP differences below ~0.01 on this corpus as
unreadable.

Ensembling the five fold checkpoints is the largest single win found:
cross-fitted relevance AP 0.915 → 0.937 (+0.022, five times the rerun drift) and
case AP 0.988 → 0.994. Enable with `cv.save_fold_models: true` at training time
and `--ensemble` at prediction time.
