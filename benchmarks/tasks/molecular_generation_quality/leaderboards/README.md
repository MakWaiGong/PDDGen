# 分子生成质量 · 成绩分表

[任务主文档](../README.md) · [评测协议](../protocols/README.md) · [MiCaM 论文索引](../references/micam_iclr2023/README.md)

| 表 | 收录范围 | 最小证据 |
|---|---|---|
| [reported.csv](reported.csv) | 原论文报告的分布学习数值，包括原表转引和消融 | 来源标识、版本、原表原页、数据集、原印方法名、指标、数值、原文报告类型 |
| [reproduced.csv](reproduced.csv) | 本项目对外部方法的独立复跑 | 运行标识、方法版本、同协议可比条件、独立复算收据 |
| [internal.csv](internal.csv) | 自研方法在相同任务下的实测 | 与复跑表同一字段；不能从其他任务挪用分数 |

文献表每行保存一个印刷数值。以 `paper_id + paper_version + table + dataset + method + metric` 定位，保留 `1.0` 与 `1.000` 的原始精度，`(Ours)` 指该论文作者。表 1 的完整语料、表 3 的采样设置、表 4 的词表替换、表 5 的 100k 消融分别比较。**目标优化不进该表。**

两张运行表按 `run_id + dataset + split_id + protocol_id + protocol_version + seed + metric` 记一项。`method_version` 固定被测版本；`budget_id` 指向预算，`receipt_sha256` 绑定运行配置、数据版本、候选和复算证据。`direction` 取 `higher` 或 `lower`；比例同时给出分子分母，非比例留空。只有 `status=measured` 可填 `value`，其余状态留空并给 `reason`。仅有表头表示暂无记录。

同一数据版本、参考集合、预处理、协议、预算、输入条件和计分器下才能比较。聚合时报告种子数、覆盖率和不确定性，不能筛选最佳种子代替方法表现。原始逐例数据、真实候选与权重不进入本目录。
