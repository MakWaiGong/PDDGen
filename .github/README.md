# PDDGen · 表型驱动的小分子研究平台

PDDGen 用转录响应和实验背景定义研究问题，将**方法给出的预测**与**评测方掌握的真值**分开。仓库提供任务协议、方法登记、实验配置和独立计分代码。克隆源码不等于取得研究数据、模型权重或已完成的实验。

[评测任务导航](../benchmarks/README.md) · [平台与 SDK](../PLATFORM.md) · [独立评测](../docs/offline_evaluation.md) · [GitHub 维护](../docs/github-maintenance.md) · [贡献约定](../CONTRIBUTING.md)

[Hugging Face 数据集](https://huggingface.co/datasets/MakWaiGong/PDDGen) · [Hugging Face 模型](https://huggingface.co/MakWaiGong/PDDGen) · [资产下载与校验指南](../docs/hub/README.md)

## 按研究问题找评测

每个科学任务在 `benchmarks/tasks/<任务标识>/README.md` 维护一份主文档，汇总数据、指标、图表、论文对照和自研结果。**论文是评测设计的来源，不是任务名称。** [任务导航](../benchmarks/README.md)列出全部档案；[任务登记表](../benchmarks/registry.json)决定哪些任务已有计分入口。

| 想回答的问题 | 任务文档 |
|---|---|
| 分子如何改变细胞状态？能否按响应找出其他分子？ | [T1 响应预测](../benchmarks/tasks/perturbation_prediction/README.md) · [T2 固定库检索](../benchmarks/tasks/phenotype_retrieval/README.md) |
| 生成器是否使用表型提示？搜索是否找到更多实测命中骨架？ | [T3 条件生成](../benchmarks/tasks/conditional_generation/README.md) · [T6 多种群搜索](../benchmarks/tasks/population_search/README.md) |
| 疾病目标能否用于筛选已知分子或生成新分子？ | [T4 疾病筛选](../benchmarks/tasks/disease_screening/README.md) · [T5 疾病生成](../benchmarks/tasks/disease_generation/README.md) |
| 不指定目标时，分子是否合法、新颖并接近参考分布？ | [Molecular Generation Quality（分子生成质量评测）](../benchmarks/tasks/molecular_generation_quality/README.md) · 已建档，未注册计分器 |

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

### 需要检查导出文件？

以下演练只写合成数据。两个输出目录都必须是新目录；重复运行请换一个名称，不要覆盖旧结果。

```bash
python3 -B -S scripts/evaluate.py --task phenotype_retrieval --write-example runs/demo-inputs
python3 -B -S scripts/evaluate.py --task phenotype_retrieval --protocol runs/demo-inputs/protocol.json --truth runs/demo-inputs/truth.json --predictions runs/demo-inputs/predictions.json --reference runs/demo-inputs/reference.json --out runs/demo-review
```

先看 `summary.json` 中的协议状态和覆盖率，再看 `metrics.csv`。逐例明细在 `queries.jsonl`，文件摘要在 `sha256.json`。真实项目中，明细和真值不得作为 Issue 或 PR 附件上传。格式校验失败会返回非零退出码；样本不足时可能得到 `null`，不能当成零分。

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
| 查任务定义和主指标 | [任务档案](../benchmarks/README.md) · [任务登记](../benchmarks/registry.json) · [评测指南](../docs/offline_evaluation.md) | 文献报告、第三方复跑和自研实测分开记录；仅比较同任务、同协议、同预算的结果。 |
| 接入自研方法或基线 | [方法表](../methods/registry.json) · [上游维护约定](../third_party/README.md) | 上游原件不修改；转换逻辑留在适配器里。 |
| 查实验与依赖 | [实验表](../experiments/registry.json) · [配置目录](../configs/experiments/) | R1–R4 是实验迭代，不是四个独立方法。 |
| 核对旧结果 | [历史运行](../history/runs.json) · [迁移映射](../history/paths.tsv) | 核验范围以收据为准。历史回放需要额外的本地资产。 |
| 准备变更 | [维护流程](../docs/github-maintenance.md) · [PR 模板](PULL_REQUEST_TEMPLATE.md) | 分开提交代码、协议和文档；不要将服务器工作树整目录入库。 |

## 常见问题

- **`No module named api`**：先确认运行位置是项目根，且当前分支包含 `api/__main__.py`。安装 Python 包本身不会带来仓库的配置和登记表。
- **为什么本机没有历史结果？** 先用 `python3 -B -S -m api runs` 查本机目录，再用 `python3 -B -S -m api runs benchmark_new_r3` 查询登记状态。两者不必相同。
- **如何报告问题？** 提供提交号、Python 版本、最短复现命令和脱敏错误。优先用上面的合成示例；不附原始观测、访问凭据或内部服务器地址。

本页是 GitHub 入口。[根目录的历史说明](../README.md) 已被旧实验按文件摘要引用，保留其原始字节。需要修改使用说明时，请更新本页或[平台手册](../PLATFORM.md)。
