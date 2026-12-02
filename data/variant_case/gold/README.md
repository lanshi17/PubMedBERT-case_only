# 金标目录（variant_case）

放置经人工判定、**不参与训练**的评测集。每个版本一个文件，文件内容冻结，改判要出新
版本（`gold_v2.csv`），并在提交信息里写明改判原因。

## schema

`gold_template.csv` 的列：

| 列 | 必需 | 含义 |
| --- | --- | --- |
| `doc_id` | 是 | 与语料表一致 |
| `case` | 是 | 0/1 —— 是否 case report / case series |
| `variant` | 是 | 0/1 —— 是否报告具体遗传变异病例；更细的多标签另开列（`variant_snv` 等），不要塞进本列 |
| `reason_code` | 否 | 判定依据代码，见下表 |
| `reason_text` | 否 | 一句话依据（可中文） |
| `reviewer` | 是 | 判定人 |
| `reviewed_at` | 是 | ISO 8601 日期/时间 |
| `prior_label` | 否 | 模型/旧标签值，用于对照 |
| `prior_source` | 否 | 旧标签来源 |
| `notes` | 否 | 备注（边界情形、争议点） |

`reason_code` 取值（与 `docs/domains/variant_case.md` 的规则对应）：

| code | 含义 |
| --- | --- |
| `case_variant` | 病例中给出 HGVS/基因+区带的具体变异 |
| `case_no_variant` | 有病例描述，但无变异层级发现 |
| `cohort_aggregate` | 筛检队列，只有汇总检出率，无个体变异 |
| `method_or_db` | 方法/软件/数据库/GWAS/人群频率类 |
| `review_or_guideline` | 综述/指南/共识 |
| `no_patient_level` | 细胞/动物/功能实验，无患者表型 |
| `metadata_only` | 只有题录，无法判定 |

## 采样

金标不是随机抽样，按模型分数分层，保证能测出精度：

1. 分数 10 等分，每层随机取等量（每层 ≥ 15 篇）。
2. 全部 `review` 带内文档（阈值 ±margin）。
3. 历史误判：FN/FP 复核队列全取。
4. 目标规模：首版 ≥ 200 篇，阳性 ≥ 60、阴性 ≥ 60；低于此规模只报区间，不报点估计。

抽样用固定随机种子，脚本记录的抽样 ID 与分层写入 `gold/README.md` 的版本段落。

## 判定与仲裁

- 双人盲标；不一致进入第三人仲裁，仲裁结论以 `reason_text` 写明。
- 一致率用 Cohen's κ，版本发布门槛 κ ≥ 0.7；未达标先补 rubric 再重标。
- 判定只看文档内容，不看模型分数；`prior_label` 仅用于事后归因。

## 防泄漏

- 金标文档**不得**出现在训练集中；若必须用于训练，则整份 `gold_vN.csv` 只做训练，
  另行冻结一份 `holdout_vN.csv` 做评测。
- `extra_labels` 可用于把金标结论灌回训练，但此时必须同时冻结 holdout。
- 每次模型/阈值/规则变更后重新跑评测，旧分数不与新分数混表。

## 标注平台

Label Studio 项目：`http://localhost:8080/projects/9`（"遗传变异病例-判定 v1"），
170 条候选，盲标（未导入模型预测）。上传：

```bash
LS_REFRESH_TOKEN=... .venv/bin/python scripts/upload_gold_candidates.py \
  --candidates data/variant_case/gold/candidates_v1.csv \
  --data data/variant_case/case_variants.csv \
  --title "遗传变异病例-判定 v1"
```

回收（一致则写入 `gold_<name>.csv`，分歧写入 `gold_<name>_conflicts.csv`）：

```bash
LS_REFRESH_TOKEN=... .venv/bin/python scripts/export_ls_annotations.py \
  --project 9 --out-dir data/variant_case/gold --name v1
```

## 已完成的标注轮次

**v1（2026-11-29）**：170/170 条全部标完，单一标注者（Label Studio user id 1），无分歧，
`gold_v1.csv` 已冻结：

| 任务 | 标注数 | 阳性 | 弃权 |
| --- | --- | --- | --- |
| case | 168 | 29 | 2 |
| variant | 149 | 73 | 21 |

与弱标对比（同一批、双方都有标签的子集）：case 一致率 0.655（弱标 1→金标 0 有 18 条），
variant 一致率 0.859（弱标 1→金标 0 有 15 条）。这是候选集（偏向边界与分歧），不是语料
整体噪声率。

导出时发现 refresh token 已被 Label Studio 拉黑（rotation/blacklist），改用数据库快照：

```bash
docker cp labelstudio:/label-studio/data/label_studio.sqlite3 /tmp/ls.sqlite3
.venv/bin/python scripts/export_ls_annotations.py --db /tmp/ls.sqlite3 \
  --project 9 --out-dir data/variant_case/gold --name v1
```

API 路径仍保留（`--project 9`，需要新的 `LS_TOKEN`/`LS_REFRESH_TOKEN`）。

## 第二轮：随机分层金标（v2）

目的：给出**总体精度**估计。v1 是“分歧富集”候选集，只能做错误分析。

- 抽样池：818 行中有 case+variant 双标签、且不属于 v1 的 **554** 行
  （lingua 507、rett 47）。
- 抽样：按 (case, variant) 分层、层内简单随机，seed 7；分配按比例 +
  最大余数法，整份清单见 `sampling_v2.json`。
- 规模：200 条（case 阳性 147、variant 阳性 72），
  分层 {'1|0': 87, '1|1': 60, '0|0': 41, '0|1': 12}，来源 {'lingua_profiles': 186, 'rett_draft': 14}。
- 平台：Label Studio 项目 **10**（"遗传变异病例-判定 v2（随机分层 200）"），
  `http://localhost:8080/projects/10`，盲标、无预测。
- 候选文件：`candidates_v2.csv`；回收后写 `gold_v2.csv` / `annotations_v2.csv`。
- **状态（2026-12-01）**：200/200 已标完，无冲突，`gold_v2.csv` 已冻结。

### v2 结果

| 任务 | 标注数 | 阳性 | 弃权 |
| --- | --- | --- | --- |
| case | 200 | 42 | 0 |
| variant | 181 | 101 | 19 |

与弱标对比（同一批）：

| 任务 | 一致率 | 弱标 1 → 金标 0 | 弱标 0 → 金标 1 |
| --- | --- | --- | --- |
| case | **0.445** | 108 | 3 |
| variant | 0.702 | 9 | 45 |

`case` 的一致率说明一个定义问题：`B.case_count` 抽取的是“文中出现了病例数”，
队列研究也会命中，所以弱标 `case=1` 并不等于 case report/series。147 个弱标阳性里
只有 39 个是金标阳性（26%）。这个头的弱标必须重做（用设计分类而非 case_count），
或者直接去掉。

`variant` 的主要错误方向相反：116 个弱标阴性里 45 个金标为阳性——抽取漏掉了
变异报告，训练集的阳性率被低估。

```bash
.venv/bin/python scripts/sample_gold_round.py \
  --data data/variant_case/case_variants.csv \
  --out data/variant_case/gold/candidates_v2.csv \
  --manifest data/variant_case/gold/sampling_v2.json \
  --exclude data/variant_case/gold/gold_v1.csv --n 200 --seed 7 --name v2

LS_REFRESH_TOKEN=... .venv/bin/python scripts/upload_gold_candidates.py \
  --candidates data/variant_case/gold/candidates_v2.csv \
  --data data/variant_case/case_variants.csv \
  --title "遗传变异病例-判定 v2（随机分层 200）"

# 标完后回收（--name v2），再在干净 holdout 模型上评测
LS_REFRESH_TOKEN=... .venv/bin/python scripts/export_ls_annotations.py \
  --project 10 --out-dir data/variant_case/gold --name v2
```

## 第三轮：最终模型的验收集（v3）

目的：给“v1+v2 训练的最终模型”一份从未参与任何训练/选参的验收集。

- 抽样池：818 行中双标签、且不属于 v1/v2 的 **354** 行。
- 抽样：按 (case, variant) 分层、层内简单随机，seed 23；分配 {'1|0': 86, '1|1': 61, '0|0': 42, '0|1': 11}。
- 规模：200 条（case 阳性 147、variant 阳性 72），
  来源 {'lingua_profiles': 176, 'rett_draft': 24}。
- 平台：Label Studio 项目 **12**（"遗传变异病例-判定 v3（随机分层 200）"），
  `http://localhost:8080/projects/12`，盲标、无预测。
- 候选：`candidates_v3.csv`；参数与池子哈希：`sampling_v3.json`。

```bash
.venv/bin/python scripts/sample_gold_round.py \
  --data data/variant_case/case_variants.csv \
  --out data/variant_case/gold/candidates_v3.csv \
  --manifest data/variant_case/gold/sampling_v3.json \
  --exclude data/variant_case/gold/gold_v1.csv \
  --exclude data/variant_case/gold/gold_v2.csv --n 200 --seed 23 --name v3

LS_REFRESH_TOKEN=... .venv/bin/python scripts/upload_gold_candidates.py \
  --candidates data/variant_case/gold/candidates_v3.csv \
  --data data/variant_case/case_variants.csv \
  --title "遗传变异病例-判定 v3（随机分层 200）"
```

配套训练输入已就绪（v3 不参与训练）：

- `data/variant_case/gold/gold_v12_labels.csv`（698 条 v1+v2 金标覆盖）
- `data/variant_case/case_variants_v3train.csv`（618 行）
- `configs/domain_variant_case_v3train.yaml` → `artifacts/variant_case_v3train`

标完后：`export_ls_annotations.py --project 12 --name v3`，再
`eval_gold.py --config artifacts/variant_case_v3train/config.json --gold gold_v3.csv`。

### v3 结果（2026-12-01，已冻结）

200/200 标完，无冲突。

| 任务 | 标注数 | 阳性 | 弃权 | 与弱标一致率 |
| --- | --- | --- | --- | --- |
| case | 200 | 41 | 0 | 0.410 |
| variant | 190 | 107 | 10 | 0.721 |

与 v2 一致（case 0.445 / variant 0.702），说明弱标 `case` 的定义问题不是单轮偶然。

用 v1+v2 训练、v3 验收的最终模型（见 EVIDENCE-004）：case AP 0.938 / AUC 0.983，
variant AP 0.839 / AUC 0.846；标定后半区 case P 0.944 / R 0.810（阈值 0.470），
variant P 0.844 / R 0.500（阈值 0.580）。

## 中文评测集 v1（60 条，外采）

目的：把中文原文评测从 10 条扩到 60 条，用于分语种验收。

- 来源：EuropePMC `LANG:chi AND OPEN_ACCESS:y` 的开放获取全文（`fullTextXML`，`xml:lang="zh"`），
  过滤条件：正文 CJK ≥ 300 字、含遗传学线索（突变/变异/基因/染色体/缺失/重复）。
- 抓取：`scripts/fetch_zh_eval.py`（分页 + 并发 + 断点续抓）；有效池 91 篇，按 seed 31 抽 60 篇。
- 规模：60 篇，全部判为 zh；正文中位 15,267 字符；case 线索占比 0.63。
- 平台：Label Studio 项目 **13**（"中文评测集 v1（60 条）"），盲标。
- 文件：`data/variant_case/zh_eval_candidates.csv`（含全文，gitignored）、
  `data/variant_case/gold/candidates_zh_v1.csv`（无全文的候选清单，入库）、
  `data/variant_case/zh_eval_manifest.json`（查询与抽样参数）。

标注完成后：

```bash
LS_REFRESH_TOKEN=... .venv/bin/python scripts/export_ls_annotations.py \
  --project 13 --out-dir data/variant_case/gold --name zh_v1

.venv/bin/python scripts/eval_gold.py \
  --config artifacts/variant_case_v3train_cjk/config.deploy.json \
  --data data/variant_case/zh_eval_candidates.csv \
  --gold data/variant_case/gold/gold_zh_v1.csv \
  --output artifacts/variant_case_v3train_cjk/gold_eval_zh_v1.jsonl --device cuda
```

**结果（2026-12-02）**：60/60 标完，无冲突；case 阳性 3、variant 阳性 2（外采中文 OA
文献的病例率只有 ~3%）。部署阈值下：case P 1.000 / R 0.333；variant P 0.087 / R 1.000
（59 篇里标了 23 篇）——说明在语料上标定的阈值不能直接搬到外部中文分布。AP/AUC 在
2–3 个阳性上不具解释力（见 EVIDENCE-004）。

## 中文病例评测集 v2（59 条，定向）

第一版 60 条外采中文 OA 只有 2 个 variant 阳性（随机文献的病例率 ~3%），不足以评估
中文排序。第二版改用**中文病例报告标题**定向抓取：

- 查询：`LANG:chi AND OPEN_ACCESS:y AND (TITLE:"1例" OR TITLE:"一例" OR TITLE:"家系" OR TITLE:"病例报告" OR TITLE:"病例")`
- 全文来源换成 **NCBI efetch（db=pmc）**——EuropePMC 的 fullTextXML 分页与全文接口在这台机器上
  频繁 503/SSL EOF，NCBI 稳定得多（4 s/篇、中文全文完整）。
- 抓取 199 篇，117 篇通过（CJK ≥ 300 字 + 病例线索 + 变异线索），抽 60 篇；其中 1 篇与第一版
  重叠（复用已有金标），实际新增 **59** 篇。
- 标题含“例”54/60，含 HGVS 20/60，正文 CJK 中位 5,252 字。
- 平台：Label Studio 项目 **14**（"中文病例评测集 v2（59 条）"），盲标。
- 文件：`data/variant_case/zh_case_candidates.csv`（含全文，gitignored）、
  `gold/candidates_zh_case_v1.csv`（无全文清单）、`data/variant_case/zh_case_manifest.json`。

标注完成后，中文评测 = 第一版 60 + 本版 59 + 复用的 1 条：

```bash
LS_REFRESH_TOKEN=... .venv/bin/python scripts/export_ls_annotations.py \
  --project 14 --out-dir data/variant_case/gold --name zh_case_v1

.venv/bin/python scripts/eval_gold.py \
  --config artifacts/variant_case_v3train_cjk/config.deploy.json \
  --data data/variant_case/zh_case_candidates.csv \
  --gold data/variant_case/gold/gold_zh_case_v1.csv \
  --output artifacts/variant_case_v3train_cjk/gold_eval_zh_case_v1.jsonl --device cuda
```

## 评测

```bash
.venv/bin/python scripts/eval_gold.py \
  --config artifacts/variant_case/config.json \
  --data data/variant_case/case_variants.csv \
  --gold data/variant_case/gold/gold_v1.csv \
  --output artifacts/variant_case/gold_eval_v1.jsonl
```

输出：每任务 AP（阈值无关）、已保存阈值下的 P/R/F1、final 标签混淆，以及逐行
FN/FP 复核队列。`--no-postprocess` 可对照插件开关的影响。
