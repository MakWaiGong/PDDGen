# Benchmark 准备清单 · 只查发布记录、文件头和校验目录，未取数据正文

机器清单：[downloads.json](manifests/downloads.json)。截至 2026-12-18，**35 个候选文件，分 12 组**。每条列出组名、来源、文件名、URL、字节、已公布的校验值、核查方式与阻塞项。公开可访问不代表可以任意再分发。下表采用十进制容量，指传输字节，不含解压、索引、整理、缓存或训练空间。**不建议全部下载。**

## 先后顺序与准入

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

## 旧数据优先

现有数据目录不随仓库发布，默认不调用。获准核查时先只读列出目录和发布说明；按文件摘要、内部 schema、基因轴、处理层级、对照配对与拆分来源逐项登记。文件名相同不足以复用；旧版处理结果不替代原始证据。

```bash
# 以下只读，不联网。第二条仅在目标目录可用并已确认范围后执行。
python -B scripts/benchmark.py --group meta
python -B scripts/benchmark.py --group meta --inspect-existing "${PDDGEN_DATA_ROOT:?请先指定已授权的数据目录}"
```

只比较给定目录下同名文件及 `<来源>/<同名文件>`，不递归遍历他人目录。遇缺失、冲突、符号链接或仅尺寸匹配均不当作已核实。异名文件和已解压格式由人工审核。**脚本不自动复用旧目录**；对已确认存在的外部数据，先确定引用与去重方式，不要直接执行整组下载。

## 下载工具边界

- 默认 `python -B scripts/benchmark.py` 只显示计划。`meta`、`l5_main`、`l5_external`、`l3_pairs` 共 14 个 LINCS 文件同时核对 HTTPS 路径、Content-Length 和 [一期 SHA512](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_SHA512SUMS.txt.gz) / [二期 SHA512](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_SHA512SUMS.txt.gz) 清单。其余组仅作计划，工具拒绝获取。
- 未来仅在确认目的地、授权、上游条款、存储与旧数据去重方案之后，才可选定一个 LINCS 组并显式传入 `--fetch --reviewed-terms-and-storage`。本次没有对真实数据执行。程序拒绝跳转、已有冲突文件和未清理的 `.part`；先独占暂存，读回校验后在同一文件系统以不覆盖的硬链接发布，不自动解压。若目标文件系统不支持硬链接需另审。失败现场保留供人工核查，切勿盲重试。
- 文件下载后仍须生成独立的来源记录、结构和质控报告；**文件已校验不等于 benchmark 合格**。MD5 仅作发布一致性线索，不作身份或安全证明。无官方校验值的记录应先经独立来源或受控复核，再固定自有 SHA256；不要用首次自算哈希冒充官方摘要。
- 本轮未安排 Tahoe-100M 全量、ChEMBL 全库、ExCAPE 全库或任何模型权重。稳定首版后再按单细胞、遗传迁移、作者复现各自的必要性核查，不混入无靶点主榜。
