# T1 · 化学扰动响应预测

[任务导航](../../README.md) · [任务登记](../../registry.json) · [评价入口](../../../evaluation/chemical_response.py) · [指标实现](../../../src/pddgen/evaluation/chemical_response.py)

**现行范围：Wei 等 scPerturBench 的单药与组合。** 任务键 `perturbation_prediction`，开发协议 `chemical_generalization_v1`，主指标 `delta_pcc` ↑，不作正式排名。

**化学条件泛化**：[协议与适用范围](protocols/chemical_generalization_v1/README.md) · [预测提交与计分](protocols/chemical_generalization_v1/API.md) · [Wei 等来源证据](references/wei_scperturbench_nm2025/README.md) · [成绩分表](leaderboards/README.md) · [五个图表定义](figures.json)。

**提交粒度**：均值、变化向量和细胞群体按[统一交接约定](protocols/chemical_generalization_v1/API.md#2-模型只交表达预测)提交，不另计协议。遗传扰动不在本次范围内。

## 01 任务概述

给定分子和细胞背景，预测处理后的变化。关键是分子能否解释同一背景下不同药物的差异，而非仅重建相似的基线表达。

## 02 任务定义

每个查询、种子按发布基因轴提交处理后均值、变化向量或细胞矩阵。评价端用同折训练对照计算响应变化；只有细胞矩阵可评群体分布。单药和组合不合并分母。

## 03 参考论文与方法

以 [Wei 等的化学条件泛化](references/wei_scperturbench_nm2025/README.md)为起点。单药和组合分别核对图 5a、5b 的方法、发布划分与统计口径，区分作者原报、公开表重算和独立模型复跑。

## 04 数据集

`scperturbench_chemical_v1` 使用三个单药视图和一个组合视图的[原发布划分](../../splits/chemical_generalization_v1/wei_release_14638780_v1/chemical_splits.csv)：12 组、1,067 个条件 × 划分键。按视图、划分分开取训练对照，不在不同视图之间共享训练样本。

## 05 评价指标

`delta_pcc` 为预测和实测变化的有符号 Pearson 相关，常量向量不可评。同步报告 MSE；细胞提交另评能量距离、对称 KL、经验 W1 与重建 DEG 重叠。各项分别给出可评数。

## 06 评测协议

使用 [pddgen_t1_chemical_v1](protocols/chemical_generalization_v1/metrics/pddgen_t1_chemical_v1.json)：模型只交预测，评价端从实测与训练对照确定 Top100，保留负相关，缺失不补零。单药跨细胞系等权；组合单列。作者原报及公开表重算不参与项目排名。

计分优先采用身份明确、可比的作者函数；无法完全对齐时，启用带版本的项目算法，所有方法同版重算。作者正式分组优先，只有确实缺失时才按冻结的母体、组合或骨架规则补建划分。更换算法不要求重新划数据。原件准入不等于产品登记。

## 07 表征与绘图

[五张任务图](figures.json)只使用已核验的输入和适用的分母。缺选例依据时省略逐条件图，不从均值推造分布。

| Wei 原图 → 任务图 | 类型与比较单位 | 新结果接口验证及原图限制 |
|---|---|---|
| 5a → PP-F05；5b → PP-F23 | A · 单药按三个细胞系等权，组合单列；逐指标保留分母 | [全量公开查询测试](../../../tests/integration/test_chemical_response_public.py)用独立的模拟观测验证新计分与制图。历史原表仅支持准确性部分，不能代替真实观测验证。 |
| 5c → PP-F10；5d → PP-F09 | B+E · 同硬件四档规模；噪声与稀疏各六档 | [模拟轨迹](../../../tests/fixtures/chemical_response.py)验证有值、失败与导出；未测方法开销或鲁棒性，缺作者逐次记录。 |
| 5e 右 → PP-F24 | B+E · 评价端同键强度和误差，限 A549 | 336 个模拟配对点/方法，验证回归和区间导出，不是作者原始点。左侧遗传场景不纳入。 |

## 08 文献与基线成绩

[文献对照表](leaderboards/SOTA.md)分列 Wei 的印刷名次与公开同键均值。组合图 5b 的 PCC-delta 第一是 baseReg；同键有符号相关均值最高的是 baseMLP。两种统计量不互相替换。

## 09 自研模型表现

[自研表](leaderboards/internal.csv)暂无本协议的实测成绩。接口验收的模拟提交不作为模型成绩。

## 10 消融实验

本协议暂无已登记的消融结果。比较时须锁定相同的发布划分、对照、预算、提交粒度与选模规则。

## 11 API 使用

[化学条件泛化接口](protocols/chemical_generalization_v1/API.md)是本协议的运行入口。数据与工程核验范围见[建设验收](#建设验收)。

化学协议按折调用 [queries](../../../data_pipeline/scperturbench.py) 生成公共请求，保管端用 [prepare](../../../evaluation/chemical_response.py) 检查预测锁、版本、请求与数值形状，不打开私有行索引。授权评分才调用同模块的 `evaluate`。[全量验收命令、证据与限制](protocols/chemical_generalization_v1/API.md#6-公开查询全量验收)区分原请求收件与模拟计分。用 `PYTHONPATH=src python3 -B -S -m analysis.reference_checks.chemical_tables --check` 离线核对对照表。

无需真实数据即可从仓库根核对任务、公开汇总和文献对照：

```bash
python3 -B -S -m api tasks perturbation_prediction
PYTHONPATH=src python3 -B -S -m analysis.reference_checks.chemical_tables --check
```

已获授权且安装对应数据的保管端可用 `python3 -B -S -m api verify data scperturbench_chemical_v1` 核对收据和索引。此仓库只发布代码、版本清单及汇总证据，不附表达矩阵、逐例数据、预测或权重。

## 12 已知问题

不同来源的归一化、排序和汇总单位不可直接互换。按发布划分核对请求、提交、真值和对照摘要；变化相关不能推断逆向检索表现。

### 建设验收

**验收日期**：2027-01-01

**要点**：仅验收 Wei 单药 1,008 键与组合 59 键。正式记录已核公开收件和模拟计分，全量真实计分与补充材料未纳入本次发布。

| 协议 × 数据版本 | 数据 | 工程 | 文献 | 原协议复现 | 公平排名 | 正式证据与限制 |
|---|---|---|---|---|---|---|
| `chemical_generalization_v1` · 单药 × `scperturbench_chemical_v1` | 就绪 | 部分 | 部分 | 未评估 | 未评估 | [发布划分](protocols/chemical_generalization_v1/README.md)含 3 个背景、9 组。两种模拟提交各验收 1,008 键；[公开查询测试](../../../tests/integration/test_chemical_response_public.py)不读真实观测。历史同键 854/1,008；均值或变化量不能评群体距离。 |
| `chemical_generalization_v1` · 组合 × `scperturbench_chemical_v1` | 就绪 | 部分 | 部分 | 未评估 | 未评估 | [组合视图](protocols/chemical_generalization_v1/README.md)3 组，52 个双成员和 7 个单成员条件。两种模拟提交各验收 59 键，独立分报；[历史同键表](leaderboards/SOTA.md)与模拟图都不能代替全量真实计分。 |

此前在正式数据根核对 4 份发布矩阵和 37 份产品文件，38 项化学响应测试通过。[实物抽查](../../../tests/test_chemical_response_data.py)仅取 12 组各首个条件做差分，最大绝对误差 5.33×10⁻¹⁵；返回 1/36 时保留分母且不给总体估计。1,067 是条件与划分的组合数，不是独立药物数。

[公开收件与模拟计分](protocols/chemical_generalization_v1/API.md)已验证 24 份封存提交、两种粒度、五图和导出。正式记录中的计分副本绑定合成对照与观测，不能据此认定真实观测计分已验收。

[文献核查](../../../analysis/reference_checks/scperturbench.py)覆盖 29 组、13 项公式检查和 42 个印刷标签。[补充材料登记](references/wei_scperturbench_nm2025/supplement_register.csv)反映正式收录范围，未合入材料不用于提升验收状态。

## 13 更新记录

- 2027-01-01：PDDGen 平台维护组按 Wei 接入起点清理现行任务登记、文献对照与实验关联；仅保留单药和组合两项[建设验收](#建设验收)，未改变发布划分与计分规则。
- 2026-12-31：T1 工程验收补测了原始公开请求、模拟计分与导出，增加收件前数值校验和分协议文献回归；未读取私测数据、变更协议或新增排名。证据见[建设验收](#建设验收)。
- 2026-12-31：PDDGen 平台维护组分开核对发布单药与组合，核验范围与证据见[建设验收](#建设验收)。
- 2026-12-29：明确 T1 仅管化学小分子，按均值与群体区分提交粒度，增补来源、交接和核查入口。
- 2026-12-29：接入 Wei 等化学条件泛化协议、发布索引、独立评价与历史图表核对。未训练、未发布模型，也未改动原有评测器。
