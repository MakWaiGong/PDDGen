# T3 · 表型条件分子生成

[任务导航](../../README.md) · [任务登记](../../registry.json) · [计分实现](../../../src/pddgen/evaluation/conditional_generation.py)

**已登记，可离线计分** · `conditional_generation` · 主指标 `conditional_gain` ↑。

## 01 任务概述

生成器是否利用了指定表型？比较真实提示与同背景错配提示，而不是只检查分子能不能解析。仅研究结构和分布时请看[分子生成质量评测](../molecular_generation_quality/README.md)。

## 02 任务定义

模型接收表型和允许的实验背景，不接收目标药物身份。逐查询保存真提示的 `attempts`、对应的 `mismatch_id` 与 `permuted_attempts`。独立评价端提供结构映射、候选响应和适用域标记。

## 03 参考论文与方法

参见[候选方法及输入限制](../../../baselines/README.md)和 [SmilesGEN 适配记录](../../../baselines/adapters/smilesgen_ref/README.md)。原生前后表达、变化量和外部预训练条件不同，需分开比较。

## 04 数据集

开发来源为 `sciplex_v1` 与 `sciplex_views_v2`。历史配置使用 1,000 nM 条件，在同背景和信号层内匹配不同母体；详见[开发运行](../../../docs/conditional_metric_runs.md)。

## 05 评价指标

每个候选先计算独立预测响应与真目标的余弦减去与错配目标的余弦。两臂分别对可评前 K 项取均值，真臂再减错配臂。同步报告适用域覆盖、对比覆盖、合法率、唯一率和新颖率。

## 06 评测协议

两臂各自固定原始尝试、计分调用上限、K 和种子。使用同一原查询验收表；不得把错配提示当作新真值。评价器未校准、无合格错配或任一臂覆盖不足时，功能增量不可评。

## 07 表征与绘图

按查询画真臂与错配臂的配对差值、适用域覆盖和失败原因；另画合法、去重、训练外母体的逐级保留数。功能与结构分面展示。

## 08 文献与基线成绩

[历史基线说明](../../../docs/baseline_suite_v1.md)中的线性投影有 21/28 个真提示查询产生合法输出，未通过相应覆盖门槛。不能用可评子集分数填榜；暂无据此可认定的同协议 SOTA。

## 09 自研模型表现

同一历史记录中，PDDGen 真／错配两臂分别有 358／382 次合法生成，各以 3,584 次尝试为分母。这些计数不是 `conditional_gain`，不证明功能增益。

## 10 消融实验

固定同一解码器与预算，比较无条件、仅细胞背景、同层错配、简单线性投影和完整模型。方向反转只作敏感性检查。

## 11 API 使用

```bash
python3 -B -S -m api tasks conditional_generation
python3 -B -S scripts/evaluate.py --task conditional_generation --demo
```

示例不加载生成模型。真实回放需按[离线评测契约](../../../docs/offline_evaluation.md)另交 `assessments`。

## 12 已知问题

代理响应不是实测；不能以重排器自评或最近已测邻居代替新分子的独立读出。项目按查询计算的 `query_fcd` 也不是 GuacaMol 全局 FCD 得分。

## 13 更新记录

- 2026-12-29：区分表型增量与结构质量，记录双臂预算及独立验收要求。
