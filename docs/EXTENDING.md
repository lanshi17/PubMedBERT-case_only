# Extending the project to new tasks and specialties

The package is a model core plus configuration. Adding a downstream task or a
new specialty domain is meant to be a data/config/plugin change, not a code
change in `src/pb_multitask/`.

## Where the seams are

| Concern | Lives in | Changed by |
| --- | --- | --- |
| Tasks, labels, thresholds, calibration | `data.tasks` in YAML | config only |
| Per-task decision labels | `data.tasks.<task>.decision` | config only |
| How tasks collapse into `final` | `output.final` | config only |
| Domain post-processing (rules, allow/deny lists) | a file outside the package | plugin + config |
| Encoder, adapter, chunking, CV | YAML | config only |

Nothing in the package imports a domain module. The only coupling is the config
reference `output.postprocess: ["path/or/module:function"]`.

## Add a task

```yaml
data:
  tasks:
    design:                        # new task, same encoder
      label_mode: column
      label_column: design_label
      threshold: {policy: max_f1}
      review_margin: 0.10
      decision: {positive: case, review: unclear, negative: cohort}
```

The head, loss masking, class weights, per-fold threshold selection,
temperature scaling and metrics are derived from the task name and its config.
Rows without that label are masked out of its loss, so partially labelled
corpora work as-is.

Combine tasks:

```yaml
output:
  final:
    mode: join                     # "relevant_case_cohort"
```

or gate one task on another (the current behaviour):

```yaml
output:
  final:
    mode: gate
    gate: relevance
    allow: [relevant]
    blocked: {irrelevant: irrelevant, review: review}
    combine: {case: relevant_case, non-case: relevant_non_case}
```

`combine` is keyed by the separator-joined decisions of the non-gate tasks;
unmapped keys fall back to `<gate>_<rest>`.

## Add a specialty domain

1. A config for that corpus (new `data.path`, `data.tasks`, thresholds).
2. Optionally a post-processor plugin:
```python
# plugins/cardiology_rules.py
def apply(record, scores, decisions):
    if "registry" in record.get("title", "").lower():
        return {"relevance": "irrelevant"}
    return None
```

```yaml
output:
  postprocess: ["plugins/cardiology_rules.py:apply"]
```

The callable receives the document record, the calibrated scores and the current
per-task decisions; it returns a mapping of task decisions to override (or
`None`). Rules only see one task's decision label, never a task-specific model
assumption, and the final label is recomputed from the (possibly updated) task
decisions by the configured combiner. Chain as many steps as needed; they run in
order.

`plugins/prenatal_rules.py` is a worked example ported from the source screening
project. It is opt-in: the shipped configs keep `postprocess: []`.

A complete third-task domain skeleton ships as `variant_case`:
`configs/domain_variant_case.yaml` (relevance + case + variant),
`data/variant_case/` (dataset schema), `data/variant_case/gold/` (gold protocol
and template), `docs/domains/variant_case.md` (label rubric), plus
`scripts/validate_domain.py` and `scripts/eval_gold.py`. Copy that layout for
the next specialty: entries `data/<domain>/`, `data/<domain>/gold/`,
`configs/domain_<domain>.yaml`, `docs/domains/<domain>.md`.

## Artifact contract (`config.json`, schema 2)

| Field | Meaning |
| --- | --- |
| `thresholds.<task>` | saved value + policy + review margin |
| `calibration.<task>.temperature` | temperature fitted on OOF probabilities |
| `tasks.<task>.decision` | positive/review/negative labels |
| `tasks.<task>.short_text` | optional short-document rule |
| `output.final` | combiner spec used at inference |
| `output.postprocess` | plugin references |

`pb-multitask predict` reads only this file: a checkpoint plus its `config.json`
is the deployable unit. Artifacts written before schema 2 have no `tasks` or
`output` section; the predictor falls back to the built-in relevance/case
labels so old checkpoints keep working, and `train --final-only` rewrites the
file in the new shape.

## Task weights and interference

Per-task loss weights (`data.tasks.<task>.weight`) are the knob for interference
between heads. Keep a new task at `1.0` until its fold AP is stable, then sweep
`{0.5, 1.0, 2.0}` for the pair that shares gradients most.

## Seeds

`seed` (top level) drives model init; `cv.seed` drives the fold split and the
inner validation split; `--seed` on the CLI overrides both, so a re-run
resamples the folds as well as the initialisation. To isolate initialisation
noise, set `cv.seed` explicitly and vary only `seed`.

## Grouped CV caveat

`data.group_from_column` makes folds group-disjoint, but the inner validation
split shrinks with the number of groups (28 publication years → 36-52 validation
rows). With so few rows the per-fold threshold and early stopping are noisy; on
the prenatal corpus per-fold relevance F1 fell to 0.7725 ± 0.1290 while AP was
unchanged. For grouped CV raise `cv.val_frac` (for example 0.25) and read
thresholds from out-of-fold scores rather than per-fold validation.

## Tools

| Script | Purpose |
| --- | --- |
| `scripts/eval_postprocess.py` | score a labelled CSV/JSONL with a trained config, with and without `output.postprocess`; prints P/R/F1 per task |
| `scripts/eval_ensemble.py` | cross-fitted ensemble check: each fold scored by the *other* fold models, compared with single-model OOF |

Both are reporting tools; neither is imported by the package.

## Checks

`make check` (ruff, mypy, pytest) stays green without any domain plugin. The
tests build tiny configs and fake encoders; they never download weights.
