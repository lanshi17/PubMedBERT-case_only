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

## Artefacts

`artifacts/variant_case/` (gitignored): `cv/fold_{0..4}.json` (with
`data_fingerprint` and dataset hash), `cv/oof.csv`, `checkpoint/model.pt`,
`config.json` (schema 2, `tasks` + `output`), `report.md`.
