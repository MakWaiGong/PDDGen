# PDDGen · 从期望的细胞状态变化反推小分子

**当前阶段：已实现分子 VAE、同系细胞背景约束、条件 JEPA 和多种群搜索。** 已完成公开整药五折实测、sci-Plex 骨架留出和肝癌汇总案例；六项项目协议没有外部签收，生成物也不等于已有实验测量。见[分表结果与证据边界](reports/benchmark_results.md)和[实现、数据与复现命令](docs/conditional_metric_runs.md)。

研究目标是复现指定的细胞转录变化，或寻找具有疾病逆转潜力的分子。逆向输入不要求已知靶点、配体、分子名称、起始骨架或成像；候选结构与独立终点分开交接。

## 离线评测

从仓库根运行，Python ≥ 3.10，无需训练、网络或 GPU。下面是合成数据自检，不是模型实测。用 `--write-example 新目录` 替换 `--demo` 可以导出任一任务的输入模板。详见[评测指南与文件契约](docs/offline_evaluation.md)。

```bash
python -B scripts/evaluate.py --task perturbation_prediction --demo
python -B scripts/evaluate.py --task phenotype_retrieval --demo
python -B scripts/evaluate.py --task conditional_generation --demo
python -B scripts/evaluate.py --task disease_screening --demo
python -B scripts/evaluate.py --task disease_generation --demo
python -B scripts/evaluate.py --task population_search --demo
```

## 从哪里开始

1. [开发步骤与阶段验收](docs/roadmap.md) — 先验证表达信号与疾病目标是否有用，再开发生成器。没有时间排期。
2. [基线分组、代码版本和接入障碍](baselines/README.md) — 已下载 10 个竞品项目和 1 个固定版本依赖的源码快照；可查阅不等于可复现。
3. [Benchmark 获取与复用顺序](benchmarks/README.md) — 35 个文件，12 个下载组；优先比对旧资产，不是全量下载订单。
4. [统一评测协议](docs/evaluation.md) · [协议草案](configs/protocol.v0.json) · [数据接口](benchmarks/schemas/README.md) · [初始准备记录](reports/preparation.md)。
5. [原始实验边界](docs/experiment_protocol.md) · [Python 包定义](pyproject.toml)。各基线单独管理环境，共享评测逻辑不放进单个适配器。

## 目录约定

```text
PDDGen/
├─ docs/                         问题、开发顺序、评测和决策记录
├─ configs/{protocol.v0.json,experiments/}  公共协议及各次实验覆盖项
├─ benchmarks/
│  ├─ manifests/                 数据来源、版本、压缩字节、摘要值和准入条件
│  ├─ schemas/                   输入、私有真值和输出约定
│  └─ splits/                    审核后的划分规则与 ID 清单摘要，不放患者明细
├─ baselines/
│  ├─ upstream/<name>/           上游原样源码快照，不在其中编辑或产出结果
│  ├─ manifests/<name>.json      固定提交或归档、各文件 SHA256 与排除统计
│  ├─ adapters/                  每个外部方法单独的输入输出转换器（待实现）
│  └─ controls/                  预留独立上游对照；内部实验臂见 training/
├─ src/pddgen/evaluation/        计分、预算、切分核查、配对统计与导出
├─ src/pddgen/benchmarks/        公开五折原生计分、单疾病签名案例
├─ src/pddgen/{data,models,training}/  数据分折、模型、训练与封存预测
├─ scripts/                      评测入口、数据准备与源码核验；不导入上游模型
├─ tests/                        离线评测和准备工具测试
├─ data/{incoming,raw,interim,processed}/   暂存、只读原始、可重建中间、冻结数据
├─ weights/                      独立管理模型权重与许可证，目前为空
├─ runs/<task>/<protocol>/<run_id>/  运行配置、原始候选、日志及指标
├─ reports/                      里程碑、失败清单、审查记录与最终结果
└─ pdd_map_20261218/              文献调研（仅本地，不属于代码同步范围）
```

本仓库追踪项目代码、协议、测试及基线和数据的版本清单。第三方源码快照、原始数据、权重、运行结果和本地连接信息不随仓库发布。空目录按需创建。

保留服务器原有的 `third_party/`、`checkpoints/pretrained/`、`configs/` 各子目录及 `data/{manifests,splits}/`，不迁移已有内容。新基线源码和下载计划以上面的 `baselines/upstream/` 与 `benchmarks/` 为准，不维护第二套副本。预训练来源清单可独立追踪，权重不入库。每次运行按 run_id 保存实际配置、环境、模型和数据版本、输出及失败记录。

## 无网络核查

从项目根用 Python 3.10+ 标准库即可。新克隆的仓库可直接执行以下命令，不调用训练代码、不安装依赖、不下载数据。

```bash
python -B scripts/benchmark.py
python -B scripts/benchmark.py --group meta
python -B -m unittest discover -s tests -v
```

只有在按 [上游版本清单](baselines/manifests/) 准备好全部本地源码快照后，才运行 `python -B scripts/verify_sources.py`。该工具只做离线校验，不下载或运行第三方代码。

**下一道门槛**：项目正式榜需独立签收新的固定协议、划分和收据。未经校准的生成物不计条件功能增量；没有逐分子终点的搜索不计独立命中。不要把已看的开发结果事后改签为正式盲测。
