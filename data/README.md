# Data

Training data is not committed. Put a CSV at `data/case_relevance.csv` (or point
`data.path` in the config elsewhere).

## Canonical schema

| Column | Required | Meaning |
| --- | --- | --- |
| `doc_id` | yes | Stable document identifier. |
| `group_id` | no | Leakage group (patient, cohort, journal issue). Defaults to `doc_id`. |
| `title` | yes | Title. May be empty. |
| `abstract` | no | Abstract. May be empty. |
| `text` | no | Full text. May be empty. |
| `relevance` | yes | `0` / `1`, or empty when unknown. |
| `case` | yes | `0` / `1`, or empty when the design is neither case nor a known negative. |
| `weak` | no | `1` when the relevance label is weak or model-generated. |
| `label_source` | no | Free text provenance, for example `human` or `model`. |

A row may have only one task label. The loss masks missing labels per task, so a
document with a relevance label but no design label still trains the relevance
head.

## Build it from the source corpus

The source project stores relevance in `label` and design in `design`:

```bash
pb-multitask prepare-data \
  --config configs/source_corpus.yaml \
  --input /path/to/labeled_papers.csv \
  --output data/case_relevance.csv
```

`prepare-data` applies the task label rules in the config (`label_column` or
`design_regex`) and writes the canonical columns. It does not copy the corpus
into this repository.

## Extra labels

`data.extra_labels` accepts CSVs with `doc_id` (or `pmid`), `task`, and `label`.
Use it for human-reviewed or active-learning labels that should override the
base CSV. Only `0` / `1` values are applied.
