# DOMAIN-variant_case — 遗传变异 case 筛选

域：从文献中挑出**报告了具体遗传变异病例**的文档。当前实现是两个头共享编码器：

- `variant` — 文档是否报告“患者/家系 + 具体变异”的病例；
- `case` — 文档是否 case report / case series。

`relevance`（是否属目标域）暂不实现：现有语料全部是目标域文献，没有非目标池。
等提供负例池后再加第三个头，并把 `output.final` 从 `join` 切回 `gate`。

- 配置：`configs/domain_variant_case.yaml`（两任务，`final` 用 `join`）
- 数据：`data/variant_case/`（schema、导入清单见其 README）
- 金标：`data/variant_case/gold/`（协议、候选清单、冻结评测集）
- 导入脚本：`scripts/import_benchmark_variant_cases.py`

## 数据来源

来自 `01_ACMG_Lingua/benchmark`：

| 来源 | 行数 | 已给标签 | 用途 |
| --- | --- | --- | --- |
| `sync_bundle_full`（Lingua Seeker 导出） | 665 | `case` 由 `B.case_count`、`variant` 由变异字段抽取结果派生 | 主训练集；CJK 原文用英文译文 |
| `annotation/archive/draft/rett_*` | 47 | `case`（review_notes 设计标签）、`variant=1` | 病例/非病例对照 + 正例 |
| `data/ground_truth/clinvar_fused/fused_*` | 69 | `variant=1`（含 HGVS/基因/MONDO/ClinVar ID） | 正例 + 以后做实体级评测 |
| `annotation/rejected/rett_*` | 41 | `variant=0`（无 HGVS 者）、部分留空 | 负例来源 |

全部行 `weak=1`：rett 的标签是 `review_status: draft` / `reviewer: null` 的生成草稿，
fused 与 Lingua 都是流水线抽取派生，都不是人工金标。Lingua 导出中同一文献重复
706 次，已按正文 sha1 去重，再与 benchmark 按标题去重。

## 标签定义（v1）

**`variant` = 1** —— 同时满足：

1. 文档描述了至少一名患者/胎儿/家系的临床表现（表型、影像、生化、家族史之一）；
2. 给出至少一个**具体**变异：HGVS（`c.`/`p.`/`g.`）、基因 + 区带（如 `22q11.2
   deletion`）、CNV 坐标/长度、重复扩增次数、或线粒体变异位点。

**`variant` = 0** —— 满足任一：

- 只有临床描述，没有变异层级发现；
- 筛检/验证队列只给汇总检出率（`cohort_aggregate`），个体变异未报告；
- 方法、软件、数据库、GWAS、人群频率、预测工具（`method_or_db`）；
- 综述、指南、共识（`review_or_guideline`）；
- 细胞/动物/功能实验，无患者表型（`no_patient_level`）。

**弃权（空）** —— 只有题录；摘要提到 "variant" 但未指认；文本层读不到图表里的变异。

### 变异类型（待确认）

默认纳入：SNV/indel、CNV、结构变异、重复扩增、线粒体、嵌合。是否纳入体细胞/肿瘤
变异、良性多态、仅 VUS 无表型，需按域确认后写进本节。

### 边界情形

| 情形 | 判定 |
| --- | --- |
| 家系中先证者有变异，其他成员仅携带 | 1（先证者满足） |
| 复合杂合，两个等位基因分别给出 | 1 |
| 变异只在补充材料，正文无表型 | 空（不可判） |
| 队列 3/500 例逐一描述表型与变异 | 1（是病例描述，不是汇总） |
| 队列只报“检出率 12%” | 0（`cohort_aggregate`） |
| VUS + 明确表型 | 1，`notes` 标注 `VUS` |
| 产前样本（羊水/cfDNA）胎儿变异 + 表型 | 1 |
| 动物模型（如 Mecp2 敲除大鼠） | 0（`no_patient_level`） |
| 仅家系 segregation，无新病例表型 | 0，除非含先证者表型 |

## 训练与阈值

| 任务 | 阈值策略 | review 带 | 说明 |
| --- | --- | --- | --- |
| `case` | `max_f1` | 0.05 | 标签仅 59 条（34/25），指标当基线 |
| `variant` | `target_recall 0.90` | 0.10 | 筛选用例优先召回；偏精度可改 `max_f1` |

两任务共享编码器与 DoRA；`final` 用 `join`，输出 `case_variant` /
`non-case_variant` / `case_no_variant` / `non-case_no_variant` 等组合标签。

## 评测口径

- **主指标**：每任务 AP（阈值无关）+ 部署阈值下 P/R/F1；`variant` 另报“在 case
  阳性文档内的召回”（`scripts/eval_gold.py --condition-on case`）。
- **实体级（后续）**：fused 的 HGVS/基因抽取是否命中，用 `hgvs_normalize` 规则。
- **对照**：规则插件开/关（`scripts/eval_postprocess.py --no-postprocess`）。
- **标注**：Label Studio `http://localhost:8080/projects/9`（170 条候选，盲标）；
  用 `scripts/upload_gold_candidates.py` 上传、`scripts/export_ls_annotations.py`
  回收一致结论到 `gold_v1.csv`，分歧进 `gold_v1_conflicts.csv`。
- **可读分辨率**：同 seed 重跑漂移 ~0.004 AP，折间 SD ~0.011（EVIDENCE-003）；
  小样本（164 行）上这个分辨率会更大，只报区间。

## 验收条件与当前状态

| 条件 | 状态 |
| --- | --- |
| AC-1 schema/标签域/重复 ID 通过 `validate_domain.py` | **通过**（818 行；case 613、variant 704 有标） |
| AC-2 金标 ≥200 篇、κ≥0.7、与训练集无重叠 | **部分完成**：v1/v2 已冻结（v2 为总体指标依据）；v3 200 条已上传 `projects/12`，未参与任何训练，作为最终模型验收集 |
| AC-3 5 折 CV 每折均有正负样本 + 多 seed 稳定性 | **通过**：3 seed 在 v3 上 variant AP 0.8354 ± 0.0047、case 0.9225 ± 0.0140 |
| AC-4 `config.json` 含阈值/温度/指标与 `tasks`/`output` | **通过**（schema 2，含 `data.dataset_sha256`） |
| AC-5 `eval_gold.py` 的 FN/FP 队列经复核并回写 rubric | `artifacts/variant_case_holdout/gold_eval_v1.jsonl` 已产出；rubric 复核待做 |

## 生产口径（2026-12-01，CJK 增强版）

- 模型：`artifacts/variant_case_v3train_cjk`（双头，669 行，v1+v2 金标镜像到 CJK 副本，v3 未参与训练）。
- 部署阈值：`artifacts/variant_case_v3train_cjk/config.deploy.json`：**case 0.877、variant 0.687**
  （v3 标定半区 P≥0.9；测试半区 case P 1.000/R 0.714/命中 15%，variant P 0.878/R 0.667/命中 43%）。
- 3 seed 均值（v3）：case AP **0.9304 ± 0.0136** / AUC 0.980；variant AP **0.8519 ± 0.0068** / AUC 0.862。
  对照未增强模型（0.9225 / 0.8354）：variant +0.017，case 持平——换产依据是 variant 的提升。
- 多语种（原文）：en 0.900/0.920、es 0.869/0.967、ja 0.583/0.768、zh（case 单类）/0.821
  （case/variant AP）。CJK 原文的 variant 排序较未增强版提升（ja 0.607 → 0.768）。
- 高召回替代不变：variant 低阈值（约 0.2–0.25）可把召回提到 ~0.9，代价是队列显著变长。
- **阈值必须按部署人群重标**：`scripts/calibrate_thresholds.py --eval <jsonl> --task variant
  --target-precision 0.9 --prevalence <目标阳性率>`。同一模型在 56% 阳性率下阈值 0.80
  可保 P 0.906/R 0.542；在 3% 阳性率下要保 P 0.9 需把阈值抬到 0.96，召回只剩 0.047。
- **中文评测（2026-12-02）**：病例定向集 59 篇（variant 47 阳性）AP **0.950**、AUC 0.821；
  随机中文文献 60 篇只有 2 个阳性，只用于观察低先验下的精度崩塌。中文部署阈值建议：
  低阳性率下 P≥0.9 用 **0.935**（R 0.449），R≥0.9 用 **0.887**（P 0.272）；30% 阳性率用
  **0.916**（P 0.911/R 0.694）。不要沿用 Lingua 的 0.687。

## 待确认

1. 域范围：只做 Rett/MECP2，还是任意基因-疾病（fused 覆盖多基因）。
2. `rett` 草稿标签是否只作弱标（当前做法），还是人工复核后转正。
3. 负例扩充：按设计词去 EuropePMC 挖，或复用产前语料的 `case=0` / `relevance=0`。
4. 多语种：是否换多语种编码器（rett 含 zh/ru/tr/es/ko/ja/fr）。
5. 是否纳入 fused 的 HGVS 实体级评测。
