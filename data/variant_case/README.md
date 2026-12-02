# data/variant_case — 遗传变异 case 筛选域

下游任务：在共享编码器上增加 `variant` 头，判断文档是否报告了**含具体遗传变异的
患者/家系病例**；`case` 头判断是否 case report/series。语料由
`scripts/import_benchmark_variant_cases.py` 从两处生成——ACMG_Lingua 的 benchmark
（benchmark 目录）与 Lingua Seeker 数据库导出（sync bundle）——不入库。

## 当前数据集（2026-11-28 导入）

| 项 | 值 |
| --- | --- |
| 行数 | 822 |
| 来源 | `lingua_profiles` 665、`clinvar_fused` 69、`rett_draft` 47、`rett_rejected` 41 |
| `variant` | 1 = 292，0 = 413，空 = 117 |
| `case` | 1 = 431，0 = 183，空 = 208 |
| `relevance` | 全空（语料只含目标域文献，暂不需要相关度头） |
| 文本 | markdown 全文；中位约 40k 字符；CJK 原文用 `translated_text` 英文译文 |
| `weak` | 全部 1（来源是流水线/模型草稿，不是人工金标） |
| 金标候选 | `gold/candidates_v1.csv`，170 条待人工裁决 |
| 标注平台 | v1 `projects/9`、v2 `projects/10`、v3 `projects/12`（已冻结）；中文随机集 `projects/13`（60 条，已标）；中文病例集 `projects/14`（59 条，待标） |
| 金标回灌 | `configs/domain_variant_case.yaml` 的 `data.extra_labels` 指向 `gold/gold_v1_labels.csv`（317 条覆盖弱标） |

导入清单：`IMPORT.json`（来源目录、文件数/字节、标签分布、推导规则）。

去重：先按正文 sha1 去重（Lingua 导出里同一文献重复 706 次），再跨源按 ≥30 字符的
归一化标题去重（benchmark 与 Lingua 的同一篇 PMC 文献只保留一条）。

## 目录

```text
data/variant_case/
  README.md            本文件
  case_variants.csv    规范表（gitignored，由导入脚本生成）
  IMPORT.json          导入清单（来源、计数、规则）
  gold/
    README.md          金标协议（采样/仲裁/防泄漏/评测）
    gold_template.csv  金标表头
    candidates_v1.csv  待人工裁决清单（含 prior_label 供对照）
    gold_v1.csv        人工裁决后冻结的评测集（尚未产出）
```

## 规范 schema

| 列 | 必需 | 含义 |
| --- | --- | --- |
| `doc_id` | 是 | 稳定标识：`rett_041` / `fused_000` / `rett_044_rej` |
| `group_id` | 否 | 泄漏分组：fused 用 PMC/PMID，rett 用条目标识 |
| `title` | 是 | markdown 一级标题（缺失时退回 `expected.json.source_title`） |
| `abstract` | 否 | `Abstract`/`Summary` 段落（无该段落的文档为空） |
| `text` | 否 | 去题名与摘要后的 markdown 正文 |
| `relevance` | 是 | 0/1/空 —— 本域暂不标注，留空 |
| `case` | 是 | 0/1/空 —— case report/series |
| `variant` | 是 | 0/1/空 —— 是否报告具体遗传变异病例 |
| `weak` | 否 | 1 表示弱标 |
| `label_source` | 否 | `rett_draft` / `clinvar_fused` / `rett_rejected` |

任务标签缺失时该行只训练有标签的头（`MultiTaskLoss` 逐任务 mask），所以 fused 的
75 篇只有 `variant` 标签也能进训练。

## 标签推导规则

| 来源 | `case` | `variant` |
| --- | --- | --- |
| `rett_draft` | `meta.json.review_notes` 的 `[case_report]`/`[case_series]` → 1；`[cohort_study]`/`[review]`/`[functional_study]`/`[other]` → 0 | `expected.json.variants` 非空 → 1 |
| `clinvar_fused` | 空（未判定） | `expected.json.clinvar_variants` 非空 → 1 |
| `rett_rejected` | 文本无 HGVS 且无患者措辞 → 0，否则空 | 文本无 HGVS → 0，否则空 |
| `lingua_profiles` | 抽取到 `B.case_count` → 1；有其它证据但无 `B.case_count` → 0；完全无证据 → 空 | 抽取到 `A.variant_hgvs_c/p`/`A.variant_type`/`variant_mention` → 1；有其它证据但无变异字段 → 0；无证据 → 空 |

`rett_rejected` 是基准管线筛掉的候选（动物模型、综述、无变异等），用作负例来源；
其中 8 篇含 HGVS 的被置空并进入 `gold/candidates_v1.csv`，等人判断是否属于误拒。

## 重建

```bash
.venv/bin/python scripts/import_benchmark_variant_cases.py \
  --source /data/yangzs/Projects/01_Platform/01_ACMG_Lingua/benchmark \
  --output data/variant_case/case_variants.csv \
  --candidates data/variant_case/gold/candidates_v1.csv \
  --manifest data/variant_case/IMPORT.json
```

导入只读源目录、只写这三个文件；不复制 PDF/图片，不联网。

## 基线

**生产模型（2026-12-01，CJK 增强）**：`configs/domain_variant_case_v3train_cjk.yaml`，
669 行（618 + 51 条 CJK 原文副本，金标镜像），v3 的 200 条完全不参与训练：

| 任务 | v3 AP（3 seed） | AUC | 部署阈值（P≥0.9） | 测试半区 P / R / 命中 |
| --- | --- | --- | --- | --- |
| case | **0.9304 ± 0.0136** | 0.980 | 0.877 | 1.000 / 0.714 / 15% |
| variant | **0.8519 ± 0.0068** | 0.862 | 0.687 | 0.878 / 0.667 / 43% |

对照未增强模型（0.9225 / 0.8354）：variant +0.017、case 持平。多语种原文：ja variant
AP 0.607 → 0.768，en/es 持平。部署配置 `artifacts/variant_case_v3train_cjk/config.deploy.json`。

**部署前必做**：按目标人群重标阈值（`scripts/calibrate_thresholds.py --prevalence …`）。
同一阈值从 56% 阳性率搬到 3% 阳性率，precision 目标会把召回压到 0.05。

中文评测（2026-12-02）：病例定向集 59 篇（variant 47 阳性）variant AP **0.950** / AUC 0.821；
随机中文文献 60 篇仅 2 个阳性，只用于看低先验下的精度（部署阈值下 P 0.087）。中文阈值需
单独标定：P≥0.9 @3.8% 阳性率 → 0.935（R 0.449）；R≥0.9 → 0.887（P 0.272）。详见 EVIDENCE-004。

## 已知缺口

- 标签全部是弱标：`lingua_profiles` 来自抽取结果（有证据但字段未命中即记 0），
  benchmark 来自草稿/流水线。抽样核对显示：`variant=0` 但正文含 HGVS 的有
  41/413（漏抽取），`case=1` 但标题是 cohort/review 的有 49/431（边界判定分歧）。
- `clinvar_fused` 的 `case` 已由 v1 金标判定（69 条）。
- 金标是“分歧富集”的候选集（170 条），不是随机样本；用它测总体 AP 会失真，
  见 `docs/evidence/EVIDENCE-004.md` 的口径说明。
- 没有人工文档级金标；`weak=1` 覆盖全部行，训练出来的阈值与指标只能当基线。
- 多语种：`rett` 原文含 zh/ru/tr/es/ko/ja/fr，但当前编码器是英文 PubMedBERT，
  这些行按原文进训练/推理，语言鲁棒性未验证。

`data/variant_case/*.csv` 已被忽略；`data/variant_case/gold/*.csv` 入库。
