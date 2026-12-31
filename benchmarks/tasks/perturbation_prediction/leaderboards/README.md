# T1 · 化学扰动成绩分表

[任务主文档](../README.md) · [Wei 等来源](../references/wei_scperturbench_nm2025/README.md) · [历史表与分母](../references/wei_scperturbench_nm2025/tables/README.md)

| 表 | 记录范围 | 本次入库 |
|---|---|---|
| [reported.csv](reported.csv) | 文献原报，保留来源、原字段、报告范围和原始精度 | 图 5e 右侧 A549 的两条诊断统计；均非模型分数，不可排名 |
| [reproduced.csv](reproduced.csv) | 项目在冻结协议下独立复跑第三方模型，需绑定计分收据 | 只有表头 |
| [internal.csv](internal.csv) | 自研模型在相同协议下的实测 | 只有表头 |

`source_row` 指[来源数值表](../references/wei_scperturbench_nm2025/tables/reported.csv)含表头的行号。`aggregate` 是原表所记的汇总范围，不是参赛方法。5a/b 的[印刷名次](../references/wei_scperturbench_nm2025/tables/printed_ranks.csv)和[公开表复算](../references/wei_scperturbench_nm2025/checks/chemical/replay/historical.csv)另存；不把展示分、名次、合成样例或其他协议的旧值当作本协议实测。

运行表按运行、方法版本、数据集、划分、协议、计分版本、预算、种子和指标登记，`receipt_sha256` 绑定证据。只有 `status=measured` 可填 `value`；不可评时留空并给原因。同比较须核实数据、查询与预测覆盖、真值、对照、基因轴、外部信息和选模预算一致。单药与组合、发布划分与重建划分、均值与分布分别报告，不能混排。

## 分协议对照

[查看逐方法对照](SOTA.md)。Wei 图 5a/b 的 42 项原印名次、Top100 的 29 组同键统计及 4 组隔离记录分开。所有读数仅作开发参考，不填入复跑表或自研表。

在仓库根运行 `PYTHONPATH=src python3 -B -S -m analysis.reference_checks.chemical_tables --check`。该检查核对 33 组方法的纳入与隔离、印刷名次、同键统计及展示结果；不接触测试真值。不带 `--check` 只打印生成结果。见[回归测试](../../../../tests/test_chemical_response_tables.py)。

新结果必须另记输出粒度、原版或项目计分器、实际划分及可用分母。
