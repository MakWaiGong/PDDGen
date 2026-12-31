# PDDGen 评测任务导航

[项目首页](../.github/README.md) · [平台分工](../PLATFORM.md) · [任务登记](registry.json) · [离线评测](../docs/offline_evaluation.md) · [输入与真值](schemas/README.md) · [数据获取清单](#数据获取清单)

**先选科学问题，再选论文和模型。** 下表按问题组织，不按论文数或实验轮次计数。T1–T6 有离线计分入口；“已建档”仅表示有研究文档，不代表已有实现、已获准使用数据或已有正式成绩。

## 任务目录

| 状态 | 任务主文档 | 比较什么 | 主指标或拟议指标 |
|---|---|---|---|
| T1 · 已登记 | [化学扰动响应预测](tasks/perturbation_prediction/README.md) | Wei 单药与组合分开评价；[建设验收：数据就绪，工程、文献部分](tasks/perturbation_prediction/README.md#建设验收) | `delta_pcc` ↑ |
| T2 · 已登记 | [表型引导的分子检索](tasks/phenotype_retrieval/README.md) | 前 K 个候选的独立实测响应 | `measured_cosine_at_k` ↑；原药诊断 `original_hit_at_k` ↑ |
| T3 · 已登记 | [表型条件分子生成](tasks/conditional_generation/README.md) | 真提示相对同层错配提示的增量 | `conditional_gain` ↑ |
| T4 · 已登记 | [疾病逆转虚拟筛选](tasks/disease_screening/README.md) | 前 K 相对全库的选择性药敏富集 | `enrichment_at_k` ↑ |
| T5 · 已登记 | [疾病逆转分子生成](tasks/disease_generation/README.md) | 未用于提示的模块响应 | `heldout_module_cosine` ↑ |
| T6 · 已登记 | [多种群表型分子搜索](tasks/population_search/README.md) | 相同选测预算下的实测命中骨架 | `measured_hit_scaffolds` ↑ |
| 已建档 · 未注册 | [Molecular Generation Quality（分子生成质量评测）](tasks/molecular_generation_quality/README.md) | 无指定目标时的化学有效性、重复、新颖性及分布拟合 | Validity、Uniqueness、Novelty、KL score、FCD score ↑，不合成总分 |

从仓库根执行 `python3 -B -S -m api tasks` 查看已登记任务。运行示例和真实输入要求见各页第 11 节。合成示例只检验交接和计算，不计模型成绩。

## 如何维护任务档案

每个任务只有一个主入口 `benchmarks/tasks/<任务标识>/README.md`。已登记任务用 [registry.json](registry.json) 的键作为目录名，如 `phenotype_retrieval`；编号 T2 只是显示用的简称。任务页按以下顺序维护，未取得证据时写明缺口，不用示例值填补。

| 章节 | 需要回答的问题 |
|---|---|
| 01 任务概述 · 02 任务定义 | 研究什么、一个评价单元是什么、模型能看到什么、谁持有真值？ |
| 03 参考论文与方法 · 04 数据集 | 哪些论文使用了这类评测？对应版本、来源、划分与准入状态是什么？ |
| 05 评价指标 · 06 评测协议 · 07 表征与绘图 | 公式、方向、分母、预算和选模如何固定？复现图表要保留哪些中间结果？ |
| 08 文献与基线成绩 · 09 自研模型表现 · 10 消融实验 | 同条件下的对照是谁？哪些数值是原文、复跑、自研或仅开发诊断？哪些因素要单独检验？ |
| 11 API 使用 · 12 已知问题 · 13 更新记录 | 哪些入口已可用、哪些尚缺材料、何时变更了什么？ |

### 第 07 节如何维护图集

任务主文档第 07 节是该任务的绘图入口。每项写明**图号、科学问题、统计单位、输入、对照、选样规则及缺件处理**。图号跟随任务而非论文或模型版本；同一分析口径可以对应多篇论文的不同图号。具体示例见[分子生成质量标准图集](tasks/molecular_generation_quality/README.md#07-表征与绘图)。

- **按任务查图**：先确定哪些图所有适用方法都应提供，哪些需要专有能力或额外对照。跨任务复用的绘图组件和输出规则见[可视化说明](../analysis/visualization/README.md)。
- **按论文复现**：在 `references/<论文标识>/README.md` 保留原图号和面板，映射到任务图号，或注明仅作背景、依赖特定模型、属于其他任务。遇到未保留的轨迹或缺少的对照，不从汇总分数推造样本。
- **按运行留档**：任务目录只维护定义和来源。实际图片随运行保存，记录数据和协议版本、样本选择、绘图参数与未出图原因，不覆盖历史结果。

### 新论文如何加入

1. 按[缓存规则](../PLATFORM.md#外部资源缓存区)保留待审原件。先查有无同一科学问题；增加一种方法、一个数据集或一篇论文，通常只需更新既有档案。
2. 按需在任务下建立 `references/<论文标识>/`，维护论文版本、源码提交、原表和逐图验收要求。一篇论文涉及多个问题时，用同一来源索引注明各图表归属，其他任务交叉链接，不重复存放外部文件。参见 [MiCaM 示例](tasks/molecular_generation_quality/references/micam_iclr2023/README.md)。
3. `protocols/` 记录划分、预算、计分、修复与聚合口径的版本差异。已经有公共协议和实现的任务直接链接，不复制第二套。只有具备可验证的计分入口后才变更运行登记。
4. 详细成绩按需在 `leaderboards/` 维护：`reported.csv` 只放文献报告值，`reproduced.csv` 放第三方复跑，`internal.csv` 放自研实测。主文档展示关键比较并链接明细；数据、参考集、预算、预处理和指标版本不一致时不合榜。见[分表示例](tasks/molecular_generation_quality/leaderboards/README.md)。

## 数据获取清单

以下保留 2026-12-18 的准备记录，当时只检查发布记录、文件头和校验目录，未取数据正文。它不是当前机器的资产盘点，也不是下载指令。

机器清单：[downloads.json](manifests/downloads.json)。截至 2026-12-18，**35 个候选文件，分 12 组**。每条列出组名、来源、文件名、URL、字节、已公布的校验值、核查方式与阻塞项。公开可访问不代表可以任意再分发。下表采用十进制容量，指传输字节，不含解压、索引、整理、缓存或训练空间。**不建议全部下载。**

### 先后顺序与准入

| 顺序 / 组 | 文件与体量 | 任务及依据 | 什么时候取 |
|---|---:|---|---|
| 0 `meta` | 11 个，47.21 MB | [GSE92742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742) 与 [GSE70138](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70138) 的 gene、pert、inst、sig、sig_metrics，另含一期 cell_info。 | 先核对旧目录及使用条款，只取缺口；核对 `pert_type`、唯一结构、剂量时间、细胞、质控和跨期重复。实际可连接数未知。 |
| 0 备选 `clue_map` | 2 个，5.77 MB | [LINCS2020](https://clue.io/data/CMap2020#LINCS2020) 的 compoundinfo 和 geneinfo，已核对文件头。 | 仅作缺少结构时的补充候选。不能假定 2020 与 GEO 发布一一对应；核对 ID、结构、版本与许可；未锁定官方校验和。 |
| 1 `l5_main` | 1 个，21.33 GB | 一期 L5 共识签名 [官方目录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/)。 | 确认元数据可用后再取，按 gene_info 筛 978 个实测 landmark。发布文件包含 12,328 列/行的基因面板，不视为都实测。 |
| 2 `l5_external` | 1 个，5.37 GB | [二期 2017-03-06 版](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/) 外部迁移。 | 去重后另列新母体/骨架/细胞交集；不盲目与训练集合并。 |
| 2 `hcc_dev` | 4 个，32.56 MB | [GSE14520](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE14520) 两种平台矩阵与对应 GPL3921、GPL571 注释。 | 建议的 T2 肝癌开发队列。各平台独立汇总；核实样本配对、组织参照和授权。仅 HEAD 有效，未锁定官方内容摘要。 |
| 2 `prism_primary` | 4 个，42.49 MB | [PRISM Repurposing 19Q4 v4](https://doi.org/10.6084/m9.figshare.9393293.v4) 主要筛选读出、药物、细胞注释和说明。 | 优先评估同药物、同细胞重合。Figshare 元数据的许可字段为空，先核 DepMap 条款，不能自动取。活力不是疾病逆转真值。 |
| 3 `prism_secondary` | 4 个，268.18 MB | 同一版本的剂量曲线参数、细胞与干预注释和说明。 | 用于药敏及一般活力混杂分析，独立于主筛定义；核对复测批、单位、覆盖和缺失。原发布建议复测时优先 MTS010，预先锁定择取规则。 |
| 3 `hcc_external` | 1 个，95.91 MB | [GSE25097](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE25097) 作为独立疾病签名复核。 | [GPL10687](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL10687) 是定制芯片，通用 annot.gz 地址返回 404；平台映射未解决前不进主评测。肿瘤邻近组织、肝硬化与健康参照不混作一类。 |
| 3 `gps_hcc` / `gps_ipf` | 4＋1 个，4.07＋1.06 MB | [GSE291833](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291833) 的细胞/移植瘤两个情境及 [GSE291190](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291190) 肺组织案例。 | 只作原发表案例复核。RAWCOUNT 与 TPM 不是两份独立重复；[GSE291867](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291867) 是 SuperSeries，不重复下载。 |
| 可选 `l3_pairs` | 1 个，52.41 GB | 一期 L3 表达矩阵，给需要真实对照与处理表达的模型。 | 等 `inst_info` 核实同批对照、剂量与时间再决定。L5 不能倒推出唯一的前后状态。 |
| 复现专用 `author_gex` | 1 个，340.37 MB | [GexMolGen 数据归档](https://zenodo.org/records/11100665)，记录标 CC BY 4.0，文件 MD5 可用。 | 与代码归档 11092780 不同。先查内容、上游限制及实体交叉，只进作者复现轨。 |

仅两期 `meta + l5_main + l5_external` 共 **26,740,425,205 B**（约 26.74 GB）。这不是建议预留的实际空间；需另评估 GCTX 解压、稀疏读取、索引及中间版本。若只取 `meta + l5_main` 为 **21,375,245,507 B**。两期 gene_info 的官方 SHA512 相同，表中按两份发布文件计量，实际复用时可去重。

### 旧数据优先

现有数据目录不随仓库发布，默认不调用。获准核查时先只读列出目录和发布说明；按文件摘要、内部 schema、基因轴、处理层级、对照配对与拆分来源逐项登记。文件名相同不足以复用；旧版处理结果不替代原始证据。

```bash
# 以下只读，不联网。第二条仅在目标目录可用并已确认范围后执行。
python -B scripts/benchmark.py --group meta
python -B scripts/benchmark.py --group meta --inspect-existing "${PDDGEN_DATA_ROOT:?请先指定已授权的数据目录}"
```

只比较给定目录下同名文件及 `<来源>/<同名文件>`，不递归遍历他人目录。遇缺失、冲突、符号链接或仅尺寸匹配均不当作已核实。异名文件和已解压格式由人工审核。**脚本不自动复用旧目录**；对已确认存在的外部数据，先确定引用与去重方式，不要直接执行整组下载。

### 下载工具边界

- 默认 `python -B scripts/benchmark.py` 只显示计划。`meta`、`l5_main`、`l5_external`、`l3_pairs` 共 14 个 LINCS 文件同时核对 HTTPS 路径、Content-Length 和 [一期 SHA512](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_SHA512SUMS.txt.gz) / [二期 SHA512](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_SHA512SUMS.txt.gz) 清单。其余组仅作计划，工具拒绝获取。
- 未来仅在确认目的地、授权、上游条款、存储与旧数据去重方案之后，才可选定一个 LINCS 组并显式传入 `--fetch --reviewed-terms-and-storage`。本次没有对真实数据执行。程序拒绝跳转、已有冲突文件和未清理的 `.part`；先独占暂存，读回校验后在同一文件系统以不覆盖的硬链接发布，不自动解压。若目标文件系统不支持硬链接需另审。失败现场保留供人工核查，切勿盲重试。
- 文件下载后仍须生成独立的来源记录、结构和质控报告；**文件已校验不等于 benchmark 合格**。MD5 仅作发布一致性线索，不作身份或安全证明。无官方校验值的记录应先经独立来源或受控复核，再固定自有 SHA256；不要用首次自算哈希冒充官方摘要。
- 本轮未安排 Tahoe-100M 全量、ChEMBL 全库、ExCAPE 全库或任何模型权重。稳定首版后再按单细胞、遗传迁移、作者复现各自的必要性核查，不混入无靶点主榜。
