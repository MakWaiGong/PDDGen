# 作者结果网站 · 独立历史快照

[来源页](../README.md) · [作者站点](https://bm2-lab.github.io/scPerturBench-reproducibility/) · [固定仓库版本](https://github.com/bm2-lab/scPerturBench-reproducibility/tree/e9800bd01039afacdfc7197dbe406731d2f998f0) · [主仓审计](../upstream/CODE_AUDIT.md)

网站提交 `e9800bd01039afacdfc7197dbe406731d2f998f0`（2025-07-31 UTC）与论文标签分别封存。网站不是期刊 Source Data，不覆盖论文，不补作项目成绩。只保留审计表和指向公开对象的索引，不含网站原表、逐条件结果压缩包或原图。

| 要核什么 | 来源与解释 |
|---|---|
| 版本与范围 | [73 件来源登记](source_manifest.csv)保留固定 URL、时间、版本、字节与摘要。70 个仓库对象及 3 个 API 元数据响应；仓库元数据接口可变，许可标记不代表已获数据再分发权 |
| 表结构与分母 | [17 张表字段](file_inventory.csv)及[16 组覆盖](coverage.csv)：5 张指标长表、12 张分值与名次表。`op` 仅为表内条件键，`DEG=5000` 对应网站 All genes 档，无 Wasserstein 与 Common-DEGs |
| 缺项与例外 | 5,794 条诊断（不附逐键明细）只标原表不一致、缺项或异常，不是获准参评的模型清单。原表分项名次、平均名次与 `Rank` 分开；化学 725 条、遗传 64 条 Top100 的 `Rank` 超出同组方法数 |
| 图签 | [45 个标签核对](figure_check.csv)来自 Adamson 的三张图，不代表化学模型核验。另见[820 幅图索引](../author_charts.csv)，按页面与固定图 URL 查证，不能从柱高反推原值 |
| 跨版差异 | [70 行版本矩阵](version_matrix.csv)将 `verified_from` 改为对应版本的固定上游 URL。网站 17 件中有 16 件与 paper、fix 同对象；背景 IID Top100 不同，2,322 / 3,038 行有数值变化，共 6,643 项字段差异（不附逐行明细） |
| 遗传修订 | [按 seed 对照](genetic_seed_comparison.csv)表明 main 的遗传长表移除 48,195 条 CPA，分表仍含 CPA。其他方法旧名次仍受旧比较池影响；不能简单删行后排名 |

网站的 `pearson_distance` 是历史展示量，`cor` 保留负值。不得以同名、同图或相近数字为由，把原始距离、展示分、有符号相关和项目计分互换。没有单列的 bioLord-emCell 实测值，不用 biolord 补缺。
