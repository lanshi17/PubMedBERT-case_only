---
license: apache-2.0
library_name: pytorch
pipeline_tag: text-classification
language:
  - en
  - zh
  - ja
  - ko
  - es
base_model: NeuML/pubmedbert-base-embeddings
tags:
  - biomedical
  - pubmed
  - case-report
  - genetic-variant
  - lora
  - dora
  - peft
---

# variant-case-dora

One PubMedBERT encoder with a DoRA adapter and two heads over the same document
representation:

| head | question | labels |
| --- | --- | --- |
| `case` | is this a case report / case series? | 1 = case report or case series, 0 = everything else (cohort, screening, review, method, validation, registry, abstract-only) |
| `variant` | does the text report an actual genetic variant? | 1 = pathogenic/variant-positive, 0 = gene names, panels, negative testing, screening only |

The project screens English/Chinese/Japanese/Korean/Spanish biomedical literature:
the `case` head feeds a case-report corpus, the `variant` head feeds variant extraction.
Scores are independent per head; no joint constraint is applied.

## Architecture

![Architecture: one frozen PubMedBERT encoder with DoRA adapters, two pooling branches, and two heads](assets/architecture.png)

Title, abstract and full text become 480-token chunks (at most 12; first two
kept, remainder evenly spaced). A frozen PubMedBERT (`NeuML/pubmedbert-base-embeddings`,
768-d) with DoRA adapters on `query`/`value` yields per-chunk vectors, pooled as
`L2(mean_all) ‖ L2(mean_first_2)` into a 1536-d document feature, and classified
by a `case` head and a `variant` head.

Trainable parameters: 614,404 (0.56 % of 110,096,644) — the adapters plus both
heads. Each head's logit is temperature-calibrated (`0.35` for `case`, `0.3` for
`variant`) before thresholding.

Vector and editable versions of the figure: `assets/architecture.svg`,
`assets/architecture.pdf`.

## Files

| file | purpose |
| --- | --- |
| `model.safetensors` | full state dict: encoder wrapper, DoRA adapter, both heads |
| `config.json` | encoder/adapter spec, calibrated thresholds, task definitions, training metrics |
| `config.deploy.json` | thresholds for English/multilingual deployment (case 0.877, variant 0.687) |
| `config.deploy_zh.json` | thresholds for Chinese deployment (case 0.823, variant 0.935) |
| `tokenizer.json` | tokenizer |
| `load_model.py` | self-contained example loader (torch + transformers + peft) |
| `eval_metrics.json` | held-out, external and Chinese evaluation numbers |
| `assets/architecture.png` | architecture figure (also `.svg`, `.pdf`) |

## Metrics

Group/time-held-out validation (23,573 documents, 1:11 case ratio):

| head | AP | AUC | best F1 | best threshold |
| --- | --- | --- | --- | --- |
| case | 0.9372 | 0.9820 | 0.9083 | 0.888 |
| variant | 0.8587 | 0.8720 | 0.7931 | 0.685 |

Three seeds (42/7/123), each seed validated on its own split:

| head | AP (3 seeds) | AUC (3 seeds) |
| --- | --- | --- |
| case | 0.9304 ± 0.0136 | 0.9803 |
| variant | 0.8519 ± 0.0068 | 0.8621 |

External documents never used in training (`eval_gold`):

| set | head | n (positive) | metric |
| --- | --- | --- | --- |
| gold-49, English | case | 49 | AP 0.9938 |
| gold-49, English | variant | 49 | AP 1.000 at 0.881 threshold (30 positive) |
| en/es variant gold (Lingua-annotated) | variant | 100 | AP 0.8610 / AUC 0.8705 (v3 seed 42); Lingua tuned reference: 0.8310 |
| Spanish pairs | variant | 30 (14 pairs) | pairwise accuracy 0.900 (27/30) |
| Chinese case reports (case-targeted) | variant | 59 (47) | AP 0.9504 / AUC 0.821; P 0.797 / R 1.000 at 0.687 |
| Chinese random OA literature | variant | 59 (2) | AP 0.750 / AUC 0.982; at 0.687 flags 23/59 (P 0.087) |

The Chinese random set only has 2 positives: it documents precision collapse at a
~3 % positive rate, not ranking quality. Per-head label noise is ~10 % of human
labels in both directions (see the training repository evidence).

## Thresholds

The two heads are thresholded independently per deployment population. Use
`calibrate_thresholds.py` from the training repository to recompute thresholds
when the positive rate differs:

| population | head | threshold | precision | recall |
| --- | --- | --- | --- | --- |
| English/multilingual (as shipped) | case | 0.877 | 0.898 | 0.851 |
| English/multilingual (as shipped) | variant | 0.687 | 0.766 | 0.822 |
| Chinese, P≥0.9 at 3.8 % positive | variant | 0.935 | 1.000 | 0.449 |
| Chinese, R≥0.9 at 3.8 % positive | variant | 0.887 | 0.272 | 0.959 |

Do not reuse the English thresholds on Chinese input.

## Usage

```python
from load_model import load  # from this repository

model, tokenizer, config = load("./variant-case-dora", device="cuda")
# feed 480-token chunks; see load_model.py for chunking and pooling
```

Or clone the training repository and use `MultiTaskPredictor`:

```bash
git clone https://github.com/lanshi17/PubMedBERT-case_only
pb-multitask predict --config config.deploy.json --input docs.jsonl --output scores.jsonl
```

The training artifact stores the same state dict as a `torch.save` checkpoint
under the key `model_state`; this repository publishes the same weights in
`safetensors` form.

## Training data

- Source corpus: 234,681 documents (166,268 case); labels are silver labels from a
  rule-and-model screening pipeline, not manual annotation of every document.
- Multilingual augmentation: 6,380 Chinese/Japanese/Korean documents, included to
  teach cross-lingual case and variant cues. Chinese case reports were harvested
  from open-access PMC (NCBI efetch) and annotated blind in Label Studio.
- No article text, identifiers or corpus files are redistributed in this
  repository. Only weights and configurations are published.

## Limitations

- Base model is English-centric; Chinese/Japanese/Korean quality is measured only
  on Chinese and is weaker than English. Thresholds are population-dependent.
- `case` is trained on schema labels; abstract-only English documents ("unknown")
  are excluded from training, so the head is less reliable when only an abstract
  is available.
- The variant head reacts to genotype-level statements (HGVS, pathogenic variant);
  gene names, panels and negative testing alone should not fire it, but ~10 %
  false positives remain on hard negatives.
- Case-targeted Chinese pool is easier than a random queue: AP 0.950 there does
  not imply the same AP on arbitrary Chinese literature.

## Citation

```bibtex
@misc{variant-case-dora,
  title  = {variant-case-dora: PubMedBERT + DoRA for case-report and genetic-variant screening},
  author = {lanshi},
  year   = {2026},
  note   = {https://github.com/lanshi17/PubMedBERT-case_only}
}
```

Base model: [NeuML/pubmedbert-base-embeddings](https://huggingface.co/NeuML/pubmedbert-base-embeddings) (Apache-2.0).
