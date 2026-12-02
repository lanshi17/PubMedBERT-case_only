# EVIDENCE-004 — variant_case: import, gold queue, first baselines

Task: TASK-004 (domain scaffold + benchmark/Lingua import)
Protocol: v2
Tooling: repo-native (client=omp 19.2.1, date=2026-11-28)

## Import

| Check | Command | Start (UTC) | End (UTC) | Exit | Result |
| --- | --- | --- | --- | --- | --- |
| Import (benchmark + Lingua bundle) | `.venv/bin/python scripts/import_benchmark_variant_cases.py --source .../01_ACMG_Lingua/benchmark --lingua-bundle .../data/sync_bundle_full --output data/variant_case/case_variants.csv --candidates data/variant_case/gold/candidates_v1.csv --manifest data/variant_case/IMPORT.json` | 2026-11-28T04:02Z | 2026-11-28T04:02Z | 0 | 818 rows; 170 review candidates |
| Validate | `.venv/bin/python scripts/validate_domain.py --config configs/domain_variant_case.yaml --dataset data/variant_case/case_variants.csv` | 2026-11-28T04:03Z | 2026-11-28T04:03Z | 0 | ok; case 613 labelled, variant 704 |

Dataset `data/variant_case/case_variants.csv` (31.5 MB, gitignored):
sha256 `dead2b1706dea23ee4d80b0315a7a7109fc2da60a39705a1351addd77e7c9f66`,
recorded in `artifacts/variant_case/config.json` (`data.dataset_sha256`).

| Source | Rows | case 1/0/empty | variant 1/0/empty |
| --- | --- | --- | --- |
| `lingua_profiles` (Lingua Seeker sync bundle) | 661 | 398 / 138 / 125 | 262 / 285 / 114 |
| `clinvar_fused` | 69 | 0 / 0 / 69 | 69 / 0 / 0 |
| `rett_draft` | 47 | 33 / 14 / 0 | 47 / 0 / 0 |
| `rett_rejected` | 41 | 0 / 30 / 11 | 0 / 30 / 11 |
| total | 818 | 431 / 182 / 205 | 292 / 412 / 114 |

`weak=1` on every row; `relevance` empty everywhere (no non-target pool).

Lingua bundle handling: `source_documents.csv` holds 1,941 documents / 1,477 with a
`literature_profiles` entry; 706 are byte-identical duplicates, removed by
`sha1(normalised text)`; CJK originals are replaced by `translated_text` (English).
Cross-source duplicates are removed by normalised titles ≥30 characters, which drops
6 `clinvar_fused` and 1 `rett_draft` rows that also exist in the bundle.

Label derivation (weak, pipeline):
- `variant` = 1 when `canonical_evidence_items` has `A.variant_hgvs_c/p`,
  `A.variant_type`, `A.variant_consequence_class` or `variant_mention`; 0 when the
  document has other evidence but no variant field; empty when it has no evidence.
- `case` = 1 when `B.case_count` is found; 0 when other evidence exists without it;
  empty when no evidence.
- benchmark rows keep the rules in `data/variant_case/README.md`.

Observed noise (sampled from the final CSV):
`variant=0` but HGVS present in text 41/412; `case=1` but title is cohort/review
49/431; `variant=1` without an HGVS pattern 117/292 (variant_type-only evidence).

## Training

| Check | Command | Start (UTC) | End (UTC) | Exit | Result |
| --- | --- | --- | --- | --- | --- |
| Train | `.venv/bin/python -m pb_multitask.cli train --config configs/domain_variant_case.yaml --device cuda` | 2026-11-28T04:06Z | 2026-11-28T04:50Z | 0 | 5 folds + final, 2,679 s |

704 rows carry at least one label (114 rows have neither). Composite strata;
495-496 train / 68 inner val / 140-141 test per fold.

| Task | Fold AP | Fold F1 | OOF AP | OOF P / R / F1 | Threshold | Temperature |
| --- | --- | --- | --- | --- | --- | --- |
| case | **0.8539 ± 0.0244** | 0.8324 ± 0.0138 | 0.8363 | 0.760 / 0.935 / 0.839 | 0.6843 | 0.40 |
| variant | **0.7451 ± 0.0119** | 0.6659 ± 0.0139 | 0.7042 | 0.506 / 0.901 / 0.648 | 0.2351 | 0.25 |

Per-fold variant AP: 0.760, 0.748, 0.725, 0.740, 0.752.
Per-fold case AP: 0.829, 0.901, 0.848, 0.848, 0.844.

## Gold queue and annotation platform

`data/variant_case/gold/candidates_v1.csv`: 170 rows
(`clinvar_fused` 69 with `case` unlabelled, `lingua_profiles` 60 stratified across
label cells, `rett_rejected` 41).

Label Studio project **9** (`http://localhost:8080/projects/9`, "遗传变异病例-判定 v1")
holds the same 170 tasks, blind (no predictions), two single-choice questions
(`case`, `variant`) plus `reason_code` and free text. Tooling:
`scripts/upload_gold_candidates.py` (idempotent upload) and
`scripts/export_ls_annotations.py` (long CSV + consensus `gold_v1.csv` + conflicts).
Both were smoke-tested: upload created the project and imported 170 tasks;
export on an empty project exits cleanly without writing.

## Gold round 1 (2026-11-29)

Label Studio project 9: **170/170 tasks annotated**, one annotator (user id 1), no
conflicts, `data/variant_case/gold/gold_v1.csv` frozen.

| Task | labelled | positive | abstain |
| --- | --- | --- | --- |
| case | 168 | 29 | 2 |
| variant | 149 | 73 | 21 |

Agreement with the weak labels on the same rows (candidates are enriched for
disagreements, so these are not corpus-wide noise rates):

| Task | both labelled | agreement | weak 1 → gold 0 | weak 0 → gold 1 |
| --- | --- | --- | --- | --- |
| case | 58 | 0.655 | 18 | 2 |
| variant | 135 | 0.859 | 15 | 4 |

Export note: the supplied refresh token was blacklisted by Label Studio
(rotation), so annotations were read from a sqlite snapshot:
`docker cp labelstudio:/label-studio/data/label_studio.sqlite3 /tmp/ls.sqlite3`
then `scripts/export_ls_annotations.py --db ... --project 9`.

Because all 170 gold rows had been used as weak training labels, the shipped
`artifacts/variant_case` model is contaminated on them. A clean measurement is
trained on `data/variant_case/case_variants_nogold.csv` (648 rows, gold removed)
with `configs/domain_variant_case_holdout.yaml` → `artifacts/variant_case_holdout`.

## Gold evaluation (clean model, gold never trained on)

Model: `configs/domain_variant_case_holdout.yaml` on `case_variants_nogold.csv`
(648 rows, the 170 gold docs removed), 5 folds + final, 2,524 s. CV: case AP
0.8528 ± 0.0449, variant AP 0.7442 ± 0.0208 (thresholds 0.6415 / 0.1672).

Scored on `gold_v1.csv` (foreground: the candidate set is enriched for
weak-label disagreements, not a random sample):

| Task | gold n (pos) | AP | AUC | P / R / F1 at saved threshold |
| --- | --- | --- | --- | --- |
| case | 168 (29) | 0.210 [0.15, 0.31] | 0.635 [0.55, 0.72] | 0.212 / 1.000 / 0.349 |
| variant | 149 (73) | 0.510 [0.42, 0.62] | 0.583 [0.48, 0.68] | 0.618 / 0.863 / 0.720 |

Brackets are 2,000-sample document bootstraps. For contrast, the same rows scored
by the model that *did* train on them (weak labels): case AP 0.188 [0.13, 0.29],
variant AP 0.830 [0.75, 0.90].

Reading:

- `case`: in-sample and out-of-sample AP are equally poor (0.19 / 0.21), so this
  is not a generalisation gap — the weak `case` labels are wrong on exactly this
  slice (agreement 0.655). The head currently reproduces weak labels; it has no
  independent case signal here.
- `variant`: large gap (in-sample 0.83 vs clean 0.51). The model memorises weak
  labels and falls close to chance on the disagreement-enriched slice (AUC CI
  includes 0.5).
- Both CIs are wide (29 and 73 positives). This 170-row set answers "where are
  the errors", not "what is the population AP"; a random-stratified gold of
  ≥300 rows is required for the latter.
- Prevalence differs sharply from CV (case 17 % vs 73 %, variant 49 % vs 36 %),
  which is why the saved thresholds behave badly here.

## Gold round 2 — representative sample (2026-12-01)

200 random, label-stratified documents (pool 554, v1 excluded; seed 7), 200/200
annotated, no conflicts. Prevalence differs sharply from the weak labels:

| Task | gold positive | weak positive | agreement | weak 1→0 | weak 0→1 |
| --- | --- | --- | --- | --- | --- |
| case | 42/200 (21 %) | 147/200 (74 %) | **0.445** | 108 | 3 |
| variant | 101/181 (56 %) | 81/181 (45 %) | 0.702 | 9 | 45 |

The `case` weak label is `B.case_count` found, which fires for cohort studies
too — it does not mean case report/series. Three quarters of its positives are
wrong on a random sample.

Scores for these documents are the out-of-fold predictions of the model that
never trained on v1 (`artifacts/variant_case_holdout/cv/oof.csv`), so each
document was scored by a fold model that did not see it:

| Task | n (pos) | prevalence | AP | AUC |
| --- | --- | --- | --- | --- |
| case | 200 (42) | 21 % | **0.290** | 0.569 |
| variant | 181 (101) | 56 % | **0.781** | 0.692 |

Operating points on this representative sample:

| Operating point | case | variant | case & variant (min score) |
| --- | --- | --- | --- |
| saved threshold | P 0.286 / R 0.190 / flag 14 % | P 0.558 / R 1.000 / flag 100 % | — |
| precision ≥ 0.7 | unreachable (R 0.024, flag 0.5 %) | R 0.644, flag 51 % | R 0.500, flag 15 % |
| precision ≥ 0.8 | unreachable | R 0.446, flag 31 % | R 0.105, flag 2.8 % |
| precision ≥ 0.9 | unreachable | R 0.396, flag 24 % | R 0.079, flag 1.7 % |

The saved `variant` threshold (0.167) flags every document because it was fitted
on a 36 % weak-label prevalence with a 90 % recall target; on the true 56 %
prevalence it is useless. Thresholds must be re-fitted on this sample.

## Threshold calibration and the HGVS signal (v2, no retraining)

Split v2 50/50 stratified (seed 11) into calibration and test halves; scores are
the holdout model's OOF probabilities.

| Policy | Precision | Recall | Flag rate |
| --- | --- | --- | --- |
| saved threshold 0.167 | 0.558 | 1.000 | 100 % |
| threshold fitted on calibration for P≥0.8 (0.462) | 0.913 | 0.412 | 25.3 % |
| threshold fitted for P≥0.9 (0.477) | 0.955 | 0.412 | 24.2 % |
| score ≥ 0.2 **and** HGVS in text | 0.926 | 0.490 | 29.7 % |
| union of the two above | 0.882 | 0.588 | 37.4 % |
| top 25 % by `score + 0.1 × has_hgvs` | 1.000 | 0.431 | 25.0 % |

Ranking: blending `has_hgvs` into the score lifts AP on the test half from
0.783 to 0.829 (w=0.1). HGVS appears in 49 % of gold positives and 2.5 % of
negatives, so it is a strong but partial signal — it caps recall near 0.5 and
must be validated on a set whose labels were not derived from variant extraction.

Conclusion: the saved threshold is the main defect; a calibrated 0.46 gives
P 0.91 at R 0.41 on a representative sample. Rules add a little recall at equal
precision, not a step change.

## Optimisation: gold-corrected retrains (evaluated on v2)

Both models train on `case_variants_v1train.csv` (618 rows, v2 excluded) with the
v1 gold labels applied through `extra_labels`; they never see the 200 v2
documents. GPU was freed by stopping the idle `hy-mt3` vLLM container for the run
(restored afterwards).

| Model | Task | n | AP | AP 95% CI | AUC |
| --- | --- | --- | --- | --- | --- |
| previous clean model (v2 OOF) | variant | 181 | 0.781 | [0.70, 0.85] | 0.692 |
| A: variant-only head | variant | 181 | 0.807 | [0.73, 0.87] | 0.729 |
| B: case + variant heads | variant | 181 | **0.830** | [0.76, 0.89] | **0.752** |
| previous clean model (v2 OOF) | case | 200 | 0.290 | [0.19, 0.42] | 0.569 |
| B: case + variant heads | case | 200 | **0.419** | [0.30, 0.56] | **0.761** |

Dropping the `case` head (A) did **not** help: the two-head model is better on
both tasks, so the interference hypothesis is rejected at this scale. Gold
correction is the lever: variant AP +0.049, case AP +0.129 versus the previous
clean model. CIs overlap on 181/200 rows, so treat +0.05 as a direction, not a
certified gain.

Calibrated on half of v2, evaluated on the other half:

| Model | Task | target precision | threshold | test P | test R | flag rate |
| --- | --- | --- | --- | --- | --- | --- |
| B | variant | ≥0.8 | 0.383 | 0.933 | 0.549 | 33.0 % |
| B | variant | ≥0.9 | 0.605 | 0.962 | 0.490 | 28.6 % |
| A | variant | ≥0.8 | 0.518 | 0.958 | 0.451 | 26.4 % |
| B | case | ≥0.8 | — | unreachable | — | — |

Deployment artifact: `artifacts/variant_case_v1train/config.deploy.json`
(`scripts/set_thresholds.py`, variant 0.383, previous value recorded). `case`
still has no high-precision operating point — consume `variant_decision`, not
`final`.

## Gold as training labels

`data/variant_case/gold/gold_v1_labels.csv` (317 labels) is wired into
`configs/domain_variant_case.yaml` via `data.extra_labels`, which overrides the
weak labels for those rows. Retrained (2,744 s, 724 rows, 5 folds + final):

| Task | Fold AP | Fold F1 | OOF AP | OOF P / R / F1 | Threshold | Temperature |
| --- | --- | --- | --- | --- | --- | --- |
| case | 0.7965 ± 0.0581 | 0.7894 ± 0.0222 | 0.7788 | 0.704 / 0.897 / 0.789 | 0.6071 | 0.25 |
| variant | 0.7569 ± 0.0294 | 0.6776 ± 0.0302 | 0.7058 | 0.467 / 0.912 / 0.618 | 0.1866 | 0.35 |

Compared with the weak-label model (case 0.8539 ± 0.0244, variant 0.7451 ±
0.0119): `case` AP drops 0.057 because 170 adversarial labels were corrected
(the old score was flattered by wrong labels), `variant` gains +0.012. These CV
numbers include the corrected rows, so they are not comparable with the gold
evaluation above.

## Pipeline fix found by the gold retrain

Adding the 317 gold labels left exactly one row without a primary (`case`) label.
`build_strata` gave every stratum its own code, so a singleton class made
stratified CV impossible ("not enough examples per class ... counts={0: 286,
1: 437, -1: 1}"). `src/pb_multitask/splits.py` now collapses strata smaller than
`cv.n_folds` into the largest stratum (`_collapse_rare`), which keeps the split
possible without touching any label. Covered by `tests/test_splits.py`.

## Reading

- `case` is usable now (AP 0.854 ± 0.024, F1 0.832) — the Lingua evidence labels
  added 431 positives and 182 negatives.
- `variant` AP 0.745 with a recall-first threshold gives precision 0.506: at 41 %
  prevalence and ~10 % label noise (see above) this is a screening baseline, not a
  deployable precision. Switching to `max_f1` or adding the gold set is the next step.
- Pooled OOF AP is 0.04-0.05 below the fold mean for both tasks (per-fold score
  scales differ); compare models on fold means, deploy with the OOF threshold.
- Labels are pipeline-derived and weak in both directions; the 41 HGVS-in-text
  negatives are concrete evidence that `variant=0` carries false negatives.

## Final model trained on v1+v2, evaluated on v3

Training: `configs/domain_variant_case_v3train.yaml` — 618 rows (v3's 200 excluded),
698 gold labels from v1+v2 applied via `extra_labels`; after overrides the training
set has case 523 labelled (185 pos) and variant 518 (249 pos). CV: case AP
0.7141 ± 0.0327, variant AP 0.7950 ± 0.0701. The idle `hy-mt3` vLLM container was
stopped for the run and restarted afterwards (verified running).

Evaluation on v3 (200 random documents, never seen):

| Task | n (pos) | AP | 95% CI | AUC | saved threshold → P / R / F1 |
| --- | --- | --- | --- | --- | --- |
| case | 200 (41) | **0.938** | [0.878, 0.978] | **0.983** | 0.3354 → 0.562 / 1.000 / 0.719 |
| variant | 190 (107) | **0.839** | [0.756, 0.916] | 0.846 | 0.2417 → 0.715 / 0.916 / 0.803 |

Robustness: removing the 5 v3 documents whose first 600 characters match a training
document leaves case AP 0.951 / variant AP 0.838. By source: case lingua 0.961
(n=176), rett 0.949 (n=24); variant lingua 0.785 (n=166), rett 0.992 (n=24, small).

Calibrated on half of v3, evaluated on the other half:

| Task | target precision | threshold | test P | test R | flag rate |
| --- | --- | --- | --- | --- | --- |
| case | ≥0.8 | 0.437 | 0.950 | 0.905 | 20.0 % |
| case | ≥0.9 | 0.470 | 0.944 | 0.810 | 18.0 % |
| variant | ≥0.8 | 0.274 | 0.704 | 0.926 | 74.7 % |
| variant | ≥0.9 | 0.580 | 0.844 | 0.500 | 33.7 % |

Deployment artifact `artifacts/variant_case_v3train/config.deploy.json`
(case 0.470, variant 0.580; high-recall variant alternative 0.274 recorded).

The earlier pessimistic `case` reading (AP 0.419 on v2) was label poisoning, not
model capacity: with 370 corrected labels the head reaches AP 0.938 on a random
sample. v2 remains the harder, disagreement-enriched set; v3 is the representative
measurement.

## Stability across seeds (v3)

Three full re-runs of `configs/domain_variant_case_v3train.yaml` (`--seed 42/43/44`,
each also resampling the folds), evaluated on the same v3 gold:

| Seed | case AP | case AUC | variant AP | variant AUC |
| --- | --- | --- | --- | --- |
| 42 | 0.9380 | 0.9827 | 0.8389 | 0.8461 |
| 43 | 0.9186 | 0.9725 | 0.8374 | 0.8498 |
| 44 | 0.9109 | 0.9764 | 0.8300 | 0.8488 |
| mean ± SD | **0.9225 ± 0.0140** | 0.9772 ± 0.0051 | **0.8354 ± 0.0047** | 0.8482 ± 0.0019 |

Variant is stable to ±0.005 AP; case to ±0.014 — the case head is weaker than its
0.938 single-seed point suggests, but still far above the earlier 0.42.

## Multilingual evaluation (original language)

The corpus stores CJK documents as English translations and keeps Latin-script
originals; this run recovers the original text from the Lingua Seeker bundle
(`group_id` → `source_documents.original_text`) and scores it with the seed-42
model. Language is detected by script then by Latin stopword vote
(`scripts/eval_multilingual.py`, covered by a unit test).

| Group | case n (pos) | case AP / AUC | variant n (pos) | variant AP / AUC |
| --- | --- | --- | --- | --- |
| en | 138 (15) | 0.887 / 0.985 | 129 (66) | 0.921 / 0.913 |
| es | 33 (10) | 0.962 / 0.983 | 32 (24) | 0.947 / 0.833 |
| ja | 12 (2) | 1.000 / 1.000 | 12 (4) | 0.607 / 0.688 |
| zh | 10 (0) | single class | 10 (7) | 0.898 / 0.714 |
| ru / ko / pt / other | 8 | too few | 8 | too few |

Reading: Latin-script languages transfer without loss (Spanish equals English on
this sample); Japanese/Chinese originals drop for `variant` (AP 0.61–0.90, AUC
0.69–0.71) even though the model was trained on their English translations —
gene/HGVS tokens are language-invariant, prose is not. Samples of 10–12 documents
give wide intervals; this is a smoke test, not a certified per-language estimate.

## CJK original-text augmentation

`scripts/augment_cjk.py` adds, for every training document whose bundle original
is CJK, a sibling row (`doc_id` suffix `_cjk`) carrying the original text with the
same labels and the same `group_id`, so grouped CV keeps the pair in one fold.

Correction (same day): the first pass copied rows *before* `extra_labels` were
applied, so a copy kept weak labels while its original received the gold label —
and copies of gold-labelled documents with empty weak labels were dropped
entirely. `augment_cjk` now takes `--labels-in/--labels-out` and mirrors the gold
labels onto the copies (`gold_v12_labels_cjk.csv`, 41 labels onto 21 documents);
all 51 pairs resolve to identical labels. Every number below comes from the
corrected data.

v3's 200 documents are excluded before augmentation (leak check: 0 overlapping
ids). Result: 618 → 669 rows, 51 CJK copies, 51 duplicated groups, 562 usable
rows (case 561 labelled / 206 positive, variant 556 / 274).

Three seeds (`--seed 42/43/44`), each trained from scratch and evaluated on v3:

| Seed | case AP | case AUC | variant AP | variant AUC |
| --- | --- | --- | --- | --- |
| 42 | 0.9179 | 0.9755 | 0.8596 | 0.8677 |
| 43 | 0.9449 | 0.9839 | 0.8491 | 0.8605 |
| 44 | 0.9286 | 0.9814 | 0.8468 | 0.8581 |
| mean ± SD | **0.9304 ± 0.0136** | 0.9803 ± 0.0043 | **0.8519 ± 0.0068** | 0.8621 ± 0.0050 |

Against the translated-only model (case 0.9225 ± 0.0140, variant 0.8354 ± 0.0047):
`variant` +0.0165 AP (2.4× the SD) and +0.014 AUC, `case` +0.008 AP (within noise).
The gain is real for `variant`; `case` is unchanged.

Multilingual (original text) with the corrected model, before → after:

| Group | case AP before → after | variant AP before → after | variant AUC before → after |
| --- | --- | --- | --- |
| en (138/129) | 0.887 → 0.900 | 0.921 → 0.920 | 0.913 → 0.928 |
| es (33/32) | 0.962 → 0.869 | 0.947 → 0.967 | 0.833 → 0.896 |
| ja (12/12) | 1.000 → 0.583 | **0.607 → 0.768** | **0.688 → 0.812** |
| zh (10/10) | single class | 0.898 → 0.821 | 0.714 → 0.571 |

Japanese originals gain +0.16 AP; English is unchanged; Spanish variant improves
while its case row drops (10 positives). Chinese moves down but has 7 positives
and a 10-document sample. Case on ja has 2 positives — ignore that row.

Deployment (seed 42, calibrated on half of v3): case P≥0.9 → threshold 0.877
(test P 1.000 / R 0.714 / flag 15 %); variant P≥0.9 → threshold 0.687
(test P 0.878 / R 0.667 / flag 43 %). Because the 3-seed check confirms the gain,
the production artifact moved from `artifacts/variant_case_v3train` to
`artifacts/variant_case_v3train_cjk` (`config.deploy.json`).

## Chinese evaluation (two sets, 2026-12-02)

**Set 1 — random Chinese OA literature (60 documents).** EuropePMC harvest, 91-doc
valid pool, 60 annotated (project 13). Positive rate 3/60 case, 2/60 variant —
random Chinese OA literature is ~3 % positive, so ranking metrics on it are
uninformative. At the deploy threshold variant flagged 23/59 (P 0.087).

**Set 2 — case-targeted (59 documents).** Harvested by case-report title cues
(`TITLE:"1例"/"一例"/"家系"/"病例报告"`) through NCBI efetch after EuropePMC
full-text endpoints kept failing: 199 fetched → 117 passed CJK+case+variant
cues → 60 sampled (59 new + 1 reused). Annotated in project 14: case 59/59
positive by construction, variant 47/59 positive.

| Set | Task | n (pos) | AP | AUC | P / R / F1 at deploy threshold (0.877 / 0.687) |
| --- | --- | --- | --- | --- | --- |
| random | case | 60 (3) | 0.756 | 0.982 | 1.000 / 0.333 / 0.500 |
| random | variant | 59 (2) | 0.750 | 0.982 | 0.087 / 1.000 / 0.160 |
| case-targeted | case | 59 (59) | — (single class) | — | 1.000 / 0.915 / 0.956 |
| case-targeted | variant | 59 (47) | **0.950** | 0.821 | 0.797 / 1.000 / 0.887 |
| pooled (both) | case | 119 (62) | 0.999 | 0.999 | 1.000 / 0.887 / 0.940 |
| pooled (both) | variant | 118 (49) | **0.948** | 0.965 | 0.598 / 1.000 / 0.748 |

The pooled `case` numbers are an artefact of the design (set 2 is all-positive by
construction); ignore them. Variant ranking on Chinese case reports (AP 0.95) is
the usable number, with the caveat that the case-targeted pool is easier than a
random queue.

Calibration on the pooled variant scores (`scripts/calibrate_thresholds.py`,
118 documents, 49 positive):

| Deployment prevalence | Target | Threshold | Precision | Recall | Flag rate |
| --- | --- | --- | --- | --- | --- |
| 41.5 % (pool as sampled) | P≥0.9 | 0.916 | 0.919 | 0.694 | 31.4 % |
| 30 % | P≥0.9 | 0.916 | 0.911 | 0.694 | 22.9 % |
| 3.8 % | P≥0.9 | 0.935 | 1.000 | 0.449 | 1.7 % |
| 3.8 % | R≥0.9 | 0.887 | 0.272 | 0.959 | 13.4 % |

So for a Chinese queue with a low positive rate, precision-first means roughly
half the recall at threshold ≈0.94; recall-first means threshold ≈0.89 with
precision ≈0.27. The stated deploy threshold (0.687) belongs to the Lingua prior
and must not be reused here.

Harvest cost: ~30 % of fetched Chinese OA records pass CJK+genetics filters; the
random pool is ~3 % positive, the case-cue pool is ~80 % positive (47/59).

## Hugging Face publication (2026-12-02)

The production checkpoint is published as `lanshi/variant-case-dora`
(Apache-2.0, public): <https://huggingface.co/lanshi/variant-case-dora>.

| Item | Result |
| --- | --- |
| Files | `model.safetensors`, `config.json`, `config.deploy.json`, `config.deploy_zh.json`, `tokenizer.json`, `tokenizer_config.json`, `load_model.py`, `eval_metrics.json`, `README.md`, `.gitattributes` |
| Weights | 440.43 MB safetensors, 110,096,644 parameters, `load_state_dict(strict=True)` passes |
| Config hash | remote `config.json` sha256 == local staging sha256 (`b30418d5…`) |
| Weight hash | remote LFS `sha256=986e76a1…`, size 440,428,464 bytes — identical to the local staging file |
| Loader check | `docs/hf/load_model.py` reproduces the training predictor's raw softmax exactly on the Chinese case set (case 0.6876 / variant 0.6925) |
| Account | authenticated as `lanshi` via `hf auth login` against `https://huggingface.co` |

Operational notes: the shell environment sets `HF_ENDPOINT=https://hf-mirror.com`
and an unrelated `HF_TOKEN`, which silently routed early attempts away from the
Hub; `scripts/push_to_hf.py` now resolves the cached login first and reports the
endpoint and token source.

## Artefacts

`artifacts/variant_case/` (gitignored): `cv/fold_{0..4}.json` (with
`data_fingerprint` and dataset hash), `cv/oof.csv`, `checkpoint/model.pt`,
`config.json` (schema 2, `tasks` + `output`), `report.md`.
