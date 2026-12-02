# Architecture figure

Publication-ready diagram of the joint `case` / `variant` model. White canvas,
centered bottom-to-top flow, rounded modules, black outlines, one pastel fill per
role, `× 12` stack marker, side annotation for the trained adapter.

| File | Purpose |
| --- | --- |
| `variant_case_architecture.drawio` | Editable source (draw.io / diagrams.net). |
| `variant_case_architecture.svg` | Vector export, 170 mm printed width. |
| `variant_case_architecture.pdf` | Vector PDF, 481.89 × 543.41 pt (170 × 191.7 mm). |
| `variant_case_architecture.png` | Raster proof, 2008 × 2264 px (300 dpi). |
| `make_architecture.py` | Generates the `.drawio` from explicit coordinates. |
| `render_svg.py` | Maps the `.drawio` cells to SVG (used when the drawio CLI is absent). |

## Caption

> **Figure 1. Joint case and variant screening with one shared encoder.**
> Title, abstract and full text are split into 480-token chunks (at most 12
> chunks; the first two are kept and the remainder evenly spaced). A frozen
> PubMedBERT encoder with DoRA adapters (`r = 16`, `α = 32`, on `query` and
> `value`; 614,404 trainable parameters, 0.56 % of 110 M) produces per-chunk
> vectors, which are pooled twice — an L2-normalized mean over all chunks and
> over the first two — and concatenated into a 1536-d document feature. Two
> independent linear heads produce `p(case)` and `p(variant)`; each logit is
> temperature-scaled (`T = 0.35` and `0.30`) before the deployment thresholds
> (0.877 and 0.687, with review bands of ±0.05 and ±0.10) are applied.

The figure shows one seed of the three-seed run; adapters and heads are the only
trained parameters.

## Regenerate

```bash
python3 docs/figures/make_architecture.py
python3 /home/yangzs/.agents/skills/scientific-architecture-diagram/scripts/check_layout.py \
    docs/figures/variant_case_architecture.drawio     # FAIL 0 / WARN 0
python3 docs/figures/render_svg.py
inkscape docs/figures/variant_case_architecture.svg \
    --export-type=pdf --export-filename=docs/figures/variant_case_architecture.pdf
inkscape docs/figures/variant_case_architecture.svg \
    --export-type=png --export-filename=docs/figures/variant_case_architecture.png \
    --export-dpi=300
```

The draw.io desktop CLI is not installed here, so `render_svg.py` emits the SVG
from the same `.drawio` cells; Inkscape then exports the PDF and PNG. Open the
`.drawio` in diagrams.net to edit and re-export through the normal route.

## Fidelity notes

- Encoder is drawn as one frozen stack plus `× 12`; the attention and
  feed-forward sub-blocks illustrate one layer, not 12 separate boxes.
- Temperature scaling is applied to the softmax logit (`logit / T`), then a
  sigmoid; the head box states `softmax → p` and the temperature separately to
  keep the module legible.
- Thresholds are the English/multilingual deployment values. The Chinese
  deployment uses 0.823 / 0.935 (`config.deploy_zh.json`) and would need its own
  figure annotation if published for that population.
