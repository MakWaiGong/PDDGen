# 证据范围与复核顺序

[来源页](README.md) · [历史表](tables/README.md) · [版本与指标](upstream/CODE_AUDIT.md) · [第三方清单](../../../../../third_party/manifests/scperturbench/PROVENANCE.json)

本目录是历史证据摘录，不是可执行的上游镜像。原始研究材料、外部源码、模型、二进制对象和原长表都不是运行依赖。固定 URL 只用于查证，未因整理索引再次联网。结果网站、论文主仓、文章和发布数据分开定版。

| 证据 | 怎么查 | 不能据此推断 |
|---|---|---|
| 论文原报 | [文本与图签](tables/reported.csv)、[原印名次](tables/printed_ranks.csv)、[资源](tables/resources.csv)、[扩展图 4 方差表](tables/ed4_anova.csv) | 不由柱高估值、不把差值当绝对成绩、不用印刷名次替代原始分数 |
| 源码与主仓表 | [257 个版本对象](../../../../../third_party/manifests/scperturbench/SOURCE_INDEX.tsv)、[10 个变化路径](../../../../../third_party/manifests/scperturbench/VERSION_DIFF.tsv)、[20 个结果对象](tables/upstream_sources.tsv) | 摘要、行数和仓库对象一致，不证明投稿时实际用过该提交；仓库许可不替代数据或文献授权 |
| 公开表复核 | [原表覆盖](checks/derived/coverage.csv)、异常项统计（不附逐键记录）、[网站版本矩阵](website/version_matrix.csv) | 可核分母与来源差异，不能验证逐细胞真值或重建原始预测 |
| 网站图签 | [820 幅图索引](author_charts.csv)、[45 个标签核对](website/figure_check.csv) | 41 个页面不等于 45 幅补充图；只保留链接、摘要和核对信息，没有原图包 |
| 数据与面板 | [原研究视图](dataset_map.tsv)、[原面板](panels.tsv)、[缺件](supplement_register.csv) | 29 条数据索引不是 29 个本协议数据产品；无发布矩阵、权重、私有全文或推断生成的补充证据 |

## 化学核对件

1. [旧表收据](checks/chemical/replay/receipt.json)与[历史同键均值](checks/chemical/replay/historical.csv)、[表内核对](checks/chemical/replay/table_checks.csv)、[候选公式核对](checks/chemical/replay/formula_checks.csv)逐字节保留。`files` 的三个 SHA-256 绑定同目录文件；`source_sha256` 绑定原审阅清单，**不是**项目数据、模型或预测收据。五张化学原表在[主仓索引](tables/upstream_sources.tsv)以 `paper:Results/Chemical_perturbation/` 标识，不依赖原审阅目录。`official=false`、`metrics_recomputed_from_cells=false`。
2. 逐例差异、私测样例、运行日志及输入载荷不随源码分发。已公开的汇总核验不代表用真实观测重新计分。

## 原件标识的含义

`source_id` 是主仓索引的 `版本:仓库路径`，`git_path`、`repo_path` 指远端仓库对象，`raw_file`、`score_file`、`example_*_csv`、`figure` 是来源文件名，均非本地待执行路径。`permalink` 或 `fixed_url` 给出查证位置。Git blob 标识用于回查对象，SHA-256 对应原字节；摘录后的元数据有单独的 `excerpt_sha256`。评论只保留索引和结论，不含原帖中的机器路径或代码。
