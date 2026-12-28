# PDDGen 工作台

在仓库根目录运行。**先查登记，再查本机文件，最后核验内容**：登记了实验不代表这台机器有数据，更不代表跑出了结果。历史 README 属于已冻结的实验记录，当前分层和入口以本页为准。

```bash
python -B -m api overview
python -B -m api check
python -B -m api preview r4
python -B -m api tasks phenotype_retrieval
```

以上只用 Python 3.10+ 标准库。`overview` 对数据、方法、任务和实验给出登记数量，对权重和运行给出本机发现数量；`preview` 只检查入口、配置和收据是否存在，不会启动任务。`check` 核对源码、登记表关系和导入边界，不要求数据或 GPU。用 `python -B -m api -h` 查看其他子命令。

## 到哪里改

| 问题 | 唯一维护位置 | 边界 |
|---|---|---|
| 数据产品、划分、公开与私有视图 | [data_pipeline](data_pipeline/) · [产品表](data_pipeline/registry.json) | 与模型无关；模型不接收私有真值。 |
| 任务、主指标、输入约定 | [benchmarks](benchmarks/) · [任务表](benchmarks/registry.json) | 任务 ID 与评测引擎一致，不按实验轮次新建任务。 |
| 自研及外部方法 | [methods](methods/) · [方法表](methods/registry.json) | 已冻结的实现保留在 `src/pddgen`，不复制算法或上游源码。 |
| 方法与数据的组合、阶段交接 | [experiments](experiments/) · [实验表](experiments/registry.json) | R1–R4 是实验，不是四个模型。配置仍在 [configs/experiments](configs/experiments/)。 |
| 独立计分、复算 | [evaluation](evaluation/) · [评测内核](src/pddgen/evaluation/) | 校验预测锁后读取私有输入；不加载模型、不重新预测。 |
| 导出一致性 | [analysis](analysis/) | 比对已有结果，不改分数或覆盖原文件。 |
| 运行、权重、数据检索 | [本地优先 SDK](src/pddgen/lab/) · [命令行](api/) | 只有显式 `download` 会从 Hub 安装资产；不训练或隐式选择最新版本。 |
| 版本与历史 | [路径对照表](history/paths.tsv) · [历史运行](history/runs.json) · [上游约定](third_party/README.md) | 固定位置和原始字节；不能用重算后的摘要替代旧证据。 |

## Python 用法

在仓库根使用 `PYTHONPATH=src python`，或在已有环境安装本项目后使用。安装包提供 `pddgen` 内核与 SDK；登记表、实验驱动和数据仍由项目目录提供。安装包在其他目录中使用时请显式传入仓库根。

```python
from pathlib import Path
from pddgen import lab

project = lab.Lab(Path.cwd())  # 换成明确的 PDDGen 目录也可以
print(project.methods.list())
print(project.experiments.preview('r4')['data_receipts_present'])
print(project.runs.describe('benchmark_new_r3'))
```

`data.resolve` 核验登记的收据而非逐条观测；`weights.resolve` 只返回清单中已批准且摘要一致的权重路径，不反序列化模型。历史运行的 `verify-run` 明确返回校验范围；未登记目录不能当作已验证结果。新运行必须从独立记录提供 `--expected`，不能从待核验目录自行生成信任依据。

用 `python -B -S -m api status data sciplex_v1` 查看缺件，`python -B -S -m api verify data sciplex_v1` 核对全部声明文件。只有明确登记远程版本的资产才可下载。见 [Hub 仓库布局、接口与发布契约](docs/hub/README.md)。

## 复核和兼容性

1. 任意源码副本：`python -B -m unittest discover -s tests -p test_platform.py`。有原始上游快照时另跑 `python -B scripts/verify_sources.py`。完整回归用 `python -B -m unittest discover -s tests`，科学计算依赖随测试而异。
2. 带历史资产的副本：`python -B -m api history` 校验三份原始清单；`python -B -m api verify-run benchmark_new_r3` 验证计划及预测；`python -B -m api replay-r3` 只复算开发集 T2 的 M5 对 Ridge，对照三个已归档导出文件的原始字节。没有资产时会明确报缺失，不会自动获取或补造结果。
3. 数据保管端：`python -B -m api splits` 默认仅审查训练和验证折。`--include-test` 及 `python -B -m data_pipeline check-views` 需要私有数据与科学计算依赖。后者在内存中对比四个任务的 14 份文件，不写回历史目录。需要另存时，仅允许 `views --out` 指向新的私有目录，生成新代码版本的清单。
4. R4 的 [新驱动](experiments/ranking_studies/driver.py) 和 [旧命令](scripts/ranking_r4.py) 共用同一入口。用 `python -B -m experiments.ranking_studies --help` 查看接口。阶段锁绑定重构后的源码，不得把旧锁冒充新结果。登记表没有预设 R4 成绩。

本次迁移以 `8c9c8f7` 的源码为基线。`scripts/` 中历史脚本不作批量搬迁；[迁移清单](history/migration.json) 列出拆分项及可选的独立离线审计入口。缺口审计和配对统计若在某个工作区已有，原地保留，不计作 R4 依赖或历史成绩。新增工作的检查方式见 [贡献说明](CONTRIBUTING.md)。
