# PDDGen · 表型驱动的小分子研究平台

PDDGen 用转录响应和实验背景定义研究问题，将**方法给出的预测**与**评测方掌握的真值**分开。仓库提供任务协议、方法登记、实验配置和独立计分代码。克隆源码不等于取得研究数据、模型权重或已完成的实验。

[双向解耦原则](#平台与研究方法双向解耦原则) · [评测任务导航](../benchmarks/README.md) · [平台与 SDK](../PLATFORM.md) · [独立评测操作手册](../evaluation/README.md) · [计分字段与公式](../docs/offline_evaluation.md) · [GitHub 维护](../docs/github-maintenance.md) · [贡献约定](../CONTRIBUTING.md)

[Hugging Face 数据集](https://huggingface.co/datasets/MakWaiGong/PDDGen) · [Hugging Face 模型](https://huggingface.co/MakWaiGong/PDDGen) · [资产下载与校验指南](../docs/hub/README.md)

## 从哪里开始

| 你手上有什么 | 下一步 | 做完能确认什么 |
|---|---|---|
| 只有源码 | [用合成样例跑通 T2](#第一次使用从合成示例开始) | 命令、计分、对照和结果读取是否正常，不需要模型或数据集 |
| 一个研究问题 | [选择任务](#按研究问题找评测) → [规划图集](#怎样规划一组实验图) | 比较对象、主指标、分母以及实验开始前要保存的记录 |
| 一个自研或外部方法 | [接入方法](#如何接入自己的方法) → [替换一份示例预测](../evaluation/README.md#用自己的预测替换示例) | 适配器能否按公共格式提交，不用重写评测器 |
| 已归档的预测与受信收据 | [独立复算](../evaluation/README.md#复算真实提交) | 输入是否匹配、覆盖是否达标、与对照的差值是否可解释 |
| 一台新服务器或一个实验方案 | [配置数据入口](#换服务器时如何配置数据目录) → [核对实验前置条件](#从实验预检到结果复核) | 缺哪些数据、权重或上游运行，能否进入下一阶段 |

## 平台与研究方法双向解耦原则

**平台与方法只通过版本化的公共契约和标准化产物交互，不依赖对方的内部实现。** 适配器负责输入、执行和输出转换。平台不要求方法继承指定模型类，方法也不要求平台安装其训练框架或加载私有对象才能读懂提交。

| 验收场景 | 必须保持的能力 |
|---|---|
| 移除任意一个或全部方法的源码、权重及专属环境 | 在具备授权数据、对应协议和必要归档产物时，平台仍能独立维护数据集与划分，复算和比较已提交的预测，并从已保存的结果与表征重绘图表。**被移除方法自己的历史提交也应可复算、可重绘。** |
| 移除平台代码与服务 | 在具备方法自身所需的数据、配置及依赖时，方法仍能独立训练、验证、推断、保存与加载模型、导出原生结果，并可独立发布。 |
| 同一任务、同一协议下更换方法 | 只需适配提交格式和登记实验配置，不为该方法改动公共计分逻辑、样本资格、分母或图表选样规则。 |

**复算已有预测不等于重新生成预测。** 重新训练、推断或提取未保存的隐层表征仍需要相应方法。实验开始前应按[任务图集](../analysis/visualization/README.md)确定要归档的样本标识、原始输出、表征、参数和版本；缺件时明确报告受影响的指标或图表，不隐式调用原模型补算。

以上是架构约束和验收标准，不代表所有模块已完成解耦。现有[独立计分入口](../evaluation/README.md#当前入口如何选择)可用于文件复算；统一绘图接口仍在规划中。数据维护、历史复算、独立重绘和方法脱离平台运行应分别验收。

## 平台如何分工

**方法提交预测，平台统一计分。** 同一任务、同一协议下，自研方法、统计参照和第三方方法都交给同一个评测器。比如 T2 的方法只给候选库打分，评测方按协议排除不合格候选、处理并列、选出前 K，再用独立观测计算指标。方法不能自行挑选最有利的 K 个样本报成绩。

```text
方法端：公开输入 → 模型预测 → 转换为标准提交 → 实验负责人锁定预测
评测端：锁定的预测 + 同版协议 + 私有真值与必要的验收记录 → 独立计分
分析端：已签收的结果与覆盖率 → 配对比较、误差分析与科研绘图
```

| 环节 | 谁维护 | 交给下一步的内容 |
|---|---|---|
| 定义问题 | [benchmarks](../benchmarks/README.md) | 任务标识、协议版本、划分规则、预算、主指标和对照条件 |
| 准备数据 | [data_pipeline](../data_pipeline/) | 版本化产品、公开输入和私有验收视图；划分以独立对象为单位 |
| 产生预测 | [methods](../methods/registry.json) | 方法版本、可见字段、预测、失败与调用账本；训练损失和选模诊断留在方法内 |
| 组织实验 | [experiments](../experiments/registry.json) | 选择任务、数据、候选与对照，安排阶段并保存运行标识和交接收据 |
| 独立计分 | [evaluation](../evaluation/README.md) | 校验输入、按任务计分、汇总覆盖率和配对差值；不训练或重新生成预测 |
| 解释结果 | [analysis](../analysis/visualization/README.md) | 从冻结产物核对、比较和绘图，不能回写分数、补造样本或改变分母 |

`api/` 和 Python SDK 用来查询登记、预检和核验，不是通用训练器。**当前的两处评测代码属于同一套系统**：顶层 `evaluation/` 负责实验交接与复算，[`src/pddgen/evaluation/`](../src/pddgen/evaluation/) 是所有方法共用的计分内核。方法只需适配提交格式，由实验流程调用独立评测入口。后续[按任务归入顶层评测系统](../evaluation/README.md#新增任务与版本兼容)是设计目标，现有文件尚未迁移。

## 按研究问题找评测

每个科学任务在 `benchmarks/tasks/<任务标识>/README.md` 维护一份主文档，汇总数据、指标、图表、论文对照和自研结果。**论文是评测设计的来源，不是任务名称。** [任务导航](../benchmarks/README.md)列出全部档案；运行 `python3 -B -S -m api tasks` 查看已登记的任务。命令用英文键（如 `phenotype_retrieval`），不用 `T2` 或论文名。

| 想回答的问题 | 任务文档 |
|---|---|
| 分子如何改变细胞状态？能否按响应找出其他分子？ | [T1 化学条件泛化：单药与组合](../benchmarks/tasks/perturbation_prediction/README.md) · [T2 固定库检索](../benchmarks/tasks/phenotype_retrieval/README.md) |
| 生成器是否使用表型提示？搜索是否找到更多实测命中骨架？ | [T3 条件生成](../benchmarks/tasks/conditional_generation/README.md) · [T6 多种群搜索](../benchmarks/tasks/population_search/README.md) |
| 疾病目标能否用于筛选已知分子或生成新分子？ | [T4 疾病筛选](../benchmarks/tasks/disease_screening/README.md) · [T5 疾病生成](../benchmarks/tasks/disease_generation/README.md) |
| 不指定目标时，分子是否合法、新颖并接近参考分布？ | [Molecular Generation Quality（分子生成质量评测）](../benchmarks/tasks/molecular_generation_quality/README.md) · 已建档，未注册计分器 |

## 怎样规划一组实验图？

**任务决定画什么，公共组件负责怎么画，论文索引记录原图对应关系，实验运行保存结果。** 开始实验前先读任务主文档第 07 节，确认要保存哪些样本、对照和中间量。例如，分子生成质量展示随机样本，表型条件生成展示真提示与错配提示的配对样本；两者可以共用分子网格，但不能共用选样规则。

查看[七个任务的推荐图集与绘图分工](../analysis/visualization/README.md)或[分子生成质量图号示例](../benchmarks/tasks/molecular_generation_quality/README.md#07-表征与绘图)。当前提供的是绘图规范，尚无统一的 `lab.visualize()` 入口。

## 第一次使用：从合成示例开始

需要 Git 和 Python 3.10 或更新版本。在**包含本页的分支**检出源码后，进入仓库根目录。以下命令不需要安装研究依赖、联网或使用 GPU。Windows 可将 `python3` 换成 `py -3`。

```bash
python3 -B -S -m api overview
python3 -B -S -m api check
python3 -B -S -m api preview r4
python3 -B -S scripts/evaluate.py --task phenotype_retrieval --demo
```

| 步骤 | 怎样判断成功 |
| --- | --- |
| `overview` | 返回项目根目录和登记数量。`runs` 与 `weights` 统计本机目录，干净副本为 0 属正常。 |
| `check` | 返回路径映射、依赖与登记表检查统计，退出码为 0；不代表真实数据已经验收。 |
| `preview r4` | `preview_only` 为 `true`。收据为 `false` 表示本机缺少相应输入，不会自动补齐或启动实验。 |
| `--demo` | 输出中 `protocol.status` 为 `demo`，`primary_metric` 为 `measured_cosine_at_k`。这是合成示例，不是研究成绩。 |

### 从输入文件复算并读懂结果

以下演练只写合成数据。第一条生成输入模板，第二条由评测端读文件计分，不会运行模型。两个输出目录都必须是新目录；重复运行请同步替换下文中的目录名，不要覆盖旧结果。

```bash
python3 -B -S scripts/evaluate.py --task phenotype_retrieval --write-example runs/demo-inputs
python3 -B -S scripts/evaluate.py --task phenotype_retrieval --protocol runs/demo-inputs/protocol.json --truth runs/demo-inputs/truth.json --predictions runs/demo-inputs/predictions.json --reference runs/demo-inputs/reference.json --out runs/demo-review
```

在仓库根用 Python 读取刚才的结果，逐个队列打印主指标。其他任务也可复用这个读法，不用硬编码指标名：

```python
import json
from pathlib import Path

report = json.loads(Path('runs/demo-review/summary.json').read_text(encoding='utf-8'))
metric = report['primary_metric']
print(report['protocol']['status'], report['evidence'], metric)
for name, comparison in report['results'].items():
    for group in comparison['strata']:
        m = group['metrics'][metric]
        print(name, group['cohort'], m['estimate'], m['coverage'], m['interval'])
```

原样运行应看到 `demo synthetic measured_cosine_at_k`。合成库有 4 个候选，取前 2 个；示例方法选中 `a、b`，对照选中 `d、c`。两组的实测响应也是人工构造的。

| 比较项 | 主指标估计值 | 覆盖率 | 应如何解释 |
|---|---:|---:|---|
| `model` | 1.0 | 1.0 | 示例方法前两名的平均余弦 |
| `reference` | 0.0 | 1.0 | 同一批查询上的对照值 |
| `model_minus_reference` | 1.0 | 1.0 | 在相同查询和种子上先求差，再汇总；不是任意两份报告的均值相减 |

三个 `interval` 都是 `None`（JSON 中为 `null`）：只有两个独立组，未达到计算区间所需的十组。**示例通过不等于方法有效。** 真实数据中还要看 `eligible_units / total_units`；覆盖不足时 `estimate` 为空，不能用零或 `observed_only` 顶替。详见[结果与异常处理](../evaluation/README.md#检查结果与排错)。

## 如何接入自己的方法

1. **选定协议。** 先读任务页第 02、05、06、07、11 节，确定输入、输出、主指标、参考集、预算、选模与绘图要求。若只换模型，不新建任务，也不改评分标准。
2. **确认方法身份。** 用 `python3 -B -S -m api methods` 列出方法，再用 `python3 -B -S -m api methods smilesgen` 查具体状态、版本和适配位置。`source_only` 只表示已登记来源；有适配器也不代表本机已有权重或已复现论文。
3. **实现输出转换。** 训练、推断和内部诊断归方法；适配器只把原始输出转换为指定任务的标准记录。可参考 [R4 公开输入适配器](../methods/pddgen/prediction.py)，或先跑[不需要训练的 T2 适配示例](../evaluation/README.md#用自己的预测替换示例)。不能让模型读取留出真值、筛掉失败记录或自报正式命中率。
4. **登记比较方案。** 在[方法表](../methods/registry.json)登记方法和版本来源，再由[实验表](../experiments/registry.json)关联数据、方法、任务与[配置](../configs/experiments/)。候选和基线是这次实验中的角色，同一方法可以跨任务复用。新增第三方实现遵守[上游约定](../third_party/README.md)，不要复制或改写上游原件。
5. **先验收交接，再做正式实验。** 用合成输入验证字段、预算、覆盖不足和非法输入处理；用 `python3 -B -S -m api check` 检查登记关系。正式运行前还要核准数据授权、划分、对照、环境及独立验收条件。注册成功不等于模型可运行。

## 从实验预检到结果复核

R4 的响应向量只供开发实验对照，不属于当前 [T1 化学条件泛化](../benchmarks/tasks/perturbation_prediction/README.md)；T2 检索另按其协议核验。以下命令只查询，不训练、不下载：

```bash
python3 -B -S -m api tasks phenotype_retrieval
python3 -B -S -m api experiments r4
python3 -B -S -m api preview r4
python3 -B -S -m api status data sciplex_views_v2
python3 -B -S -m api runs response_sciplex_r1
python3 -B -S -m api runs sciplex_v2
```

- **先看任务和配置。** T2 发现模式主指标是 `measured_cosine_at_k`，原药诊断是另一条评测路径。记录实验的 `config_sha256`、代码版本及选用的数据版本。
- **再看依赖。** `data_receipts_present` 对应 `sciplex_v1`、`sciplex_views_v2`；`required_receipts_present` 对应 `response_sciplex_r1`、`sciplex_v2`。任一为 `false`，先补齐经授权的相应资产；全为 `true` 也只说明收据存在，还需核对内容和执行环境。
- **按手头材料选择入口。** 预测和验收材料已齐备时直接走[文件复算](../evaluation/README.md#复算真实提交)，不要重训。确需跑 R4 且已获授权，按[分阶段说明](../evaluation/README.md#运行与核验-r4)依次交接训练锁、预测锁和运行清单。R4 是开发集实验，不是盲测。
- **核对历史记录。** 有对应历史资产时，`python3 -B -S -m api verify-run benchmark_new_r3` 核对收据、计划及预测；`python3 -B -S -m api replay-r3` 只复算开发集 T2 的 M5 对 Ridge，逐字节比对三份导出，不代表重跑了全部 R3。

复核后按[任务成绩分表](../benchmarks/tasks/molecular_generation_quality/leaderboards/README.md)的原则区分文献报告、外部方法复跑与自研实测。保存原始输入、预测锁、对照版本、运行收据和出图记录。公开前另审授权与隐私，不把真值、逐例结果或私有数据作为 Issue 或 PR 附件。

## 用 Python 查询项目

从仓库根目录启动 Python。下面只对当前解释器加入 `src`，不修改系统环境。若已安装包，仍建议把实际检出目录明确传给 `Lab`。

```python
from pathlib import Path
import sys

root = Path.cwd().resolve()
sys.path.insert(0, str(root / 'src'))
from pddgen import lab

project = lab.Lab(root)
print(project.tasks.list())
print(project.methods.describe('smilesgen')['status'])
print(project.experiments.preview('r4')['data_receipts_present'])
print(project.runs.describe('benchmark_new_r3')['present'])
```

查阅外部方法时，区分**有来源记录、已有适配器、本机具备输入、已完成复现**。SDK 不会根据方法名自动下载或运行第三方项目。

## 新下载的外部资源放在哪里？

待审核的论文、源码、数据、权重和调研文档统一放在 `data/incoming/`，不另设并列的 `downloads/`。用户审核通过后再按类型接入正式位置。详见[外部资源缓存区](../PLATFORM.md#外部资源缓存区)。

## 数据和权重在哪里？

GitHub 保存代码与版本索引，Hugging Face 分别存放可公开的数据产品与正式权重。**本版登记的 4 个历史数据产品仅供本地使用，尚未登记可下载的数据或权重版本。** 在新机器上可先离线检查：

```bash
python3 -B -S -m api status data sciplex_v1
python3 -B -S -m api weights
python3 -B -S -m api weights pddgen
```

第一条区分本地文件状态 `state` 和远程发布登记 `published`；后两条分别列出本地权重和已登记的 `pddgen` 发布版本。`present` 只说明文件齐全，需用 `verify` 核对内容。`resolve()` 不联网，只有显式 `download()` 才会拉取已登记的固定版本。详见[接口、目录映射与故障处理](../docs/hub/README.md)。

### 换服务器时如何配置数据目录？

**工程始终通过 `data/` 访问数据。** 换服务器只需按本机存储位置配置这个入口，不用改实验配置或数据产品 ID。

- **代码和数据同盘**：直接使用工程根目录下的普通目录 `data/`，需要时运行 `mkdir -p data`。不需要软链接，也不要沿用旧服务器的 `configs/data.local.json`。
- **数据在独立磁盘**：把 `data` 软链接到数据根目录（即 `raw/`、`processed/` 等目录的上一级）。SDK 还需要在 `configs/data.local.json` 中登记同一个绝对路径。只允许 `data` 这一层是软链接，内部目录和文件仍须是实体。

分盘示例（Linux，在新克隆的工程根目录执行）：先确认数据盘已挂载、目标目录已存在，且工程内没有 `data` 或旧的本机配置。**软链接不会搬运数据**；已有数据时先核对并备份，不要覆盖原目录。

```bash
DATA_ROOT=/mnt/datasets/PDDGen  # 换成本机数据根目录的真实绝对路径
test -d "$DATA_ROOT" && ln -sT -- "$DATA_ROOT" data &&
  (set -C; printf '{"root":"%s"}\n' "$DATA_ROOT" > configs/data.local.json)
```

换机后用 `df -h data/` 确认实际磁盘，再运行 `python3 -B -S -m api check` 检查 SDK 路径。若提示 `linked path`，请确认所用 [SDK](../src/pddgen/lab/paths.py) 支持 `data.local.json` 且配置与链接目标一致。软链接和本机配置都不要提交到 Git。

## 找到负责的模块

| 我想做什么 | 先看哪里 | 注意事项 |
| --- | --- | --- |
| 查数据、划分及视图 | [数据产品表](../data_pipeline/registry.json) · [数据接口](../benchmarks/schemas/README.md) | 普通使用者只拿公开输入，私有核验由数据保管方完成。 |
| 查任务定义和主指标 | [任务档案](../benchmarks/README.md) · [任务登记](../benchmarks/registry.json) · [计分规则](../docs/offline_evaluation.md) | 文献报告、第三方复跑和自研实测分开记录；仅比较同任务、同协议、同预算的结果。 |
| 交接预测与独立复算 | [评测操作手册](../evaluation/README.md) · [现有命令行入口](../scripts/evaluate.py) | 模型侧只适配提交格式；评测端独立核对协议、真值、对照和收据。 |
| 接入自研方法或基线 | [方法表](../methods/registry.json) · [上游维护约定](../third_party/README.md) | 上游原件不修改；转换逻辑留在适配器里。 |
| 查实验与依赖 | [实验表](../experiments/registry.json) · [配置目录](../configs/experiments/) | R1–R4 是实验迭代，不是四个独立方法。 |
| 核对旧结果 | [历史运行](../history/runs.json) · [迁移映射](../history/paths.tsv) | 核验范围以收据为准。历史回放需要额外的本地资产。 |
| 准备变更 | [维护流程](../docs/github-maintenance.md) · [PR 模板](PULL_REQUEST_TEMPLATE.md) | 分开提交代码、协议和文档；不要将服务器工作树整目录入库。 |

## 常见问题

- **`No module named api`**：先确认运行位置是项目根，且当前分支包含 `api/__main__.py`。安装 Python 包本身不会带来仓库的配置和登记表。
- **为什么本机没有历史结果？** 先用 `python3 -B -S -m api runs` 查本机目录，再用 `python3 -B -S -m api runs benchmark_new_r3` 查询登记状态。两者不必相同。
- **如何报告问题？** 提供提交号、Python 版本、最短复现命令和脱敏错误。优先用上面的合成示例；不附原始观测、访问凭据或内部服务器地址。

本页是 GitHub 入口。[根目录的历史说明](../README.md) 已被旧实验按文件摘要引用，保留其原始字节。需要修改使用说明时，请更新本页或[平台手册](../PLATFORM.md)。
