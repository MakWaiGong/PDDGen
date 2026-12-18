# PDDGen · 从期望的细胞状态变化反推小分子

**当前阶段：研究设计与源码备齐第一批，尚未开始基准构建和训练。** 两条同等重要的主线：T1 复现指定的药物转录响应；T2 寻找有治疗意义的疾病状态改变。输入以转录组和实验背景为限，不要求提供靶点、配体、分子名称、起始骨架或成像。功能数据只作独立评价或明确标识的对照。

## 从哪里开始

1. [开发步骤与阶段验收](docs/roadmap.md) — 先验证表达信号与疾病目标是否有用，再开发生成器。没有时间排期。
2. [基线分组、代码版本和接入障碍](baselines/README.md) — 已下载 10 个竞品项目和 1 个固定版本依赖的源码快照；可查阅不等于可复现。
3. [Benchmark 获取与复用顺序](benchmarks/README.md) — 35 个文件，12 个下载组；优先比对旧资产，不是全量下载订单。
4. [统一评测协议](docs/evaluation.md) · [协议草案](configs/protocol.v0.json) · [数据接口](benchmarks/schemas/README.md) · [初始准备记录](reports/preparation.md)。
5. [原始实验边界](docs/experiment_protocol.md) · [Python 包定义](pyproject.toml)。主项目使用 Python ≥ 3.10 和 setuptools，目前只有包骨架。各基线单独管理环境，共享评测逻辑不放进单个适配器。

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
│  └─ controls/                  检索、错配、无条件等自建对照（待实现）
├─ src/pddgen/{data,conditions,models,training,evaluation}/  自研实现预留
├─ scripts/                      准备、核验工具；不从上游代码导入模块
├─ tests/                        离线测试，后续追加拆分与评测测试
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

**下一道门槛**：核对旧数据的版本和可复用范围，只对缺失且已获准的元数据执行获取；在确认分子标识、细胞、时间、剂量、基因面板和可用分组数量之前，不下载大矩阵、不锁定实验规模。
