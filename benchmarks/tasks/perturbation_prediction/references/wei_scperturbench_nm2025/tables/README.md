# 历史表：原报、同键统计和项目成绩分开

[论文来源](../README.md) · [项目分表](../../../leaderboards/README.md) · [网站快照](../website/README.md) · [指标审计](../upstream/CODE_AUDIT.md)

## 先看原始出处

- [正文与图签](reported.csv) 37 项；[原印名次](printed_ranks.csv) 141 项；[资源](resources.csv) 38 项；[扩展图 4 方差表](ed4_anova.csv) 6 项。原印并列、坐标、方法名、比值、差值、撤用及未对齐标记照录。`pdf_page` 是原审阅件的 PDF 顺序，非期刊页码。
- 图 5a 与 5b 各 21 个名次，均非绝对分。5b 中 PRnet 的 4 个名次为 `split_review`；不改原印，不按删除后顺延。两条图 5e 右侧化学统计单列为[文献诊断](../../../leaderboards/reported.csv)。资源或名次缺失时不用零补。
- [主仓结果表索引](upstream_sources.tsv)记录论文标签 17 件、主分支另 3 件遗传长表，按 `source_id`、版本、Git 对象、SHA-256、原表行数和固定链接查证。没有原始结果表副本。`n_rows` 不计表头，原表的无名索引不是物理行号。三件新表与论文标签总表有重叠，不能相加作样本量。

## 旧表复算不等于从预测评分

先看[使用的 10 件输入](../checks/derived/inputs.csv)：Top100 审阅的摘要实际列 6 张分表与 4 张长表，非主仓所有档位的 5 张长表。按数据集、方法、档位、`op` 匹配，处理条件与报告序号合成键；键不是独立生物重复。按[隔离表](../checks/derived/excluded.csv)排除 72 个风险方法组，再在每个数据集取保留方法的可配对键交集，每键等权，不是每个 seed 等权。

| 视图 | 历史方法数 → 留用 | 公共键 / 全键 | 仅分表的方法 × 键 |
|---|---:|---:|---:|
| A549 | 9 → 8 | 336 / 336 | 120 |
| K562 | 9 → 8 | 184 / 336 | 272 |
| MCF7 | 9 → 8 | 334 / 336 | 124 |
| 组合 | 6 → 5 | 59 / 59 | 6 |

见[覆盖与分母](../checks/derived/coverage.csv)、[原方法池 564 组](../checks/derived/paper_top100.csv)、[同键 492 组](../checks/derived/common_top100.csv)、[分项极值](../checks/derived/best_by_metric.csv)、65 个相关字段冲突（不附逐键记录）。同数只核了对照及实测行数，未证明同一批细胞；极值不构成项目榜。化学单药和组合不能合并比较。

化学[29 组历史均值](../checks/chemical/replay/historical.csv)使用有符号 `cor` 与原始 `mse` 等字段。组合原图的 PCC-delta 第一为 baseReg，但在 59 个公共键上 baseReg 的 `cor` 均值为 0.603664，baseMLP 为 0.628320；这种统计不同于原图排名。见[收据](../checks/chemical/replay/receipt.json)、[分项关系](../checks/chemical/replay/formula_checks.csv)及[异常计数](../checks/chemical/replay/table_checks.csv)。不把任何旧表数值改标为 PDDGen 复跑或自研成绩。
