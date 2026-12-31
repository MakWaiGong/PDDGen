# 上游审计：版本、例外与计分差异

[来源页](../README.md) · [版本说明](../../../../../../third_party/manifests/scperturbench/PROVENANCE.json) · [对象索引](../../../../../../third_party/manifests/scperturbench/SOURCE_INDEX.tsv) · [变化路径](../../../../../../third_party/manifests/scperturbench/VERSION_DIFF.tsv) · [结果表对象](../tables/upstream_sources.tsv)

以下是原静态审计与公开表核对的摘录。只登记身份、位置、摘要和已审结论；没有上游代码、代码补丁、容器、示例对象或运行授权。固定的论文标签晚于在线发表，不能认作投稿环境。

| 版本（UTC） | 固定对象与变化 | 处理 |
|---|---|---|
| [paper · 2026-05-06](https://github.com/bm2-lab/scPerturBench/tree/6e24e7a9827e55d4567d2139427be9af0d1e7a6c) | 85 件；论文标签 `v1.0-paper-release` | 历史主版本，含 17 份 Results 表 |
| [fix · 2026-09-14](https://github.com/bm2-lab/scPerturBench/tree/698f8ff5ed19530bff171e4205be9b42a46a769d) | 85 件；背景 IID/OOD 的 baseMLP、baseReg 共 4 件修正训练方向；CSV 未变 | 不能把旧值称为方向修正后成绩，也不外推到化学基线 |
| [main · 2026-10-22](https://github.com/bm2-lab/scPerturBench/tree/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77) | 87 件；遗传总长表换成 3 份按 seed 表，说明和遗传 CPA 适配器变更 | 只代表固定快照，不把后来的主分支混入 |

## 作者修订与本地隔离

[作者公告](https://github.com/bm2-lab/scPerturBench/blob/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/README.md#L103-L107)、[问题索引](../issues_1.json)和[七条讨论索引](../issues_1_comments.json)指向遗传 CPA 的问题：原实现让测试表达进入输入，后续处理又有覆盖真值的风险，旧结果撤用。主分支三张新遗传长表无 CPA，合计 643,943 行；原表 692,138 行，其中 CPA 48,195 行。四张遗传分表仍和 paper 同对象，尚含 5,670 条 CPA。须重新计算受比较池影响的全部归一化与名次，不能只删 CPA。作者警告未指向化学 CPA 或 chemCPA。

另有审阅隔离而非作者撤回：PRnet 的第三划分列可能复制第二列，不能视为独立重复。背景 IID 与 OOD 的目标对照可见性不同，遗传组合的可见度不能由 `+` 判断；即使都叫 sci-Plex，也不可把背景、化学条件、整药或骨架留出混为同一划分。见[逐档位键数](TASK_DATASET_INDEX.tsv)与[隔离理由](../checks/derived/excluded.csv)。

## 原表字段并非项目计分器

- [指标索引](METRIC_INDEX.tsv)记录原上游字段与行号。`mse`、`edistance`、`wasserstein`、`sym_kldiv` 越低越好；分表转换分、`cor` 与 `DEG_score` 越高越好。原表 `pearson_distance` 不能当作 `1−cor` 或有符号相关。脚本的对称 KL 转换不是正文的有向 KL；作者环境、运输求解器与项目经验 W1 也不能当成同一个算法。
- 公开脚本按既有差异基因名单取前 N，再与基因轴相交，未补至 N。档位名称不保证有效基因数。Top100 含六项，5000 档缺 Wasserstein 和 Common-DEGs。距离类有抽样上限，相关与 MSE 非同一抽样路径；`DEG_score` 缺完整生成代码，不能自动换算成找回数。原脚本有跳行、回退与缺件，不能用零补齐。
- [原表结构](RESULT_TABLES.tsv)与[分组计数](RESULT_COUNTS.tsv)含 paper 17 件和 main 另 3 件。[表内核对](TABLE_CHECKS.tsv)只核 paper：116,052 条分表的 `ac_score`、`ac_rank` 对应分项算术平均，非跨数据集最终排名。共有 789 个 `Rank` 越界，均在 Top100：化学单药 710、组合 15、遗传单项 64。
- 两档 111,384 个可配对 Pearson 键中，111,252 符合 `max(0,cor)`，另有 132 个例外；4,668 个仅分表键不等于实测零。详见[相关例外](PEARSON_EXCEPTIONS.tsv)。化学两档各有 9,426 行分表，8,904 行有长表支持，522 行没有；这与其他场景的例外分开看。
- [图 4a 脚本索引](PANEL_INDEX.tsv)列出的是七个绘图区，并非七幅独立图。上游同名表缺若干最终排名中间列，不可直接改列名当作复现。只有满足原图条件的数据底表才可用于重绘。
