# 比较模型与代码清单

当前已取得 **10 个竞品项目＋1 个固定版本依赖** 的源码快照。以下不是性能表，无一已复现。首轮只排 3 个直接接入候选，另外 2 个有条件扩展，不把库筛、外部预训练和原生宽面板混到同一主榜。方法是否进入主表，以实际能否遵守 [评测协议](../docs/evaluation.md) 为准。

## 一、主榜：同等数据、同等输入，重新训练

| 顺序 | 方法与来源 | 选择理由 | 接入前检查（据固定版本） |
|---|---|---|---|
| 1 | [SmilesGEN](https://github.com/hliulab/SmilesGEN/tree/63f71cdeae5d097bd2e5805201d0edd90b3f10a8) · [论文](https://doi.org/10.24963/ijcai.2025/1008) | 双 VAE，作为序列生成参照；只取条件生成，不给初始分子。 | [数据加载](https://github.com/hliulab/SmilesGEN/blob/63f71cdeae5d097bd2e5805201d0edd90b3f10a8/dataset.py) 按行随机拆分且存在固定 Windows 路径。改用外部实体切分；核对其对照表达依赖。若需额外对照，仅入 L3 配对轨。环境文件原样 UTF-16；GPL-3.0，隔离适配。 |
| 2 | [TransGEM](https://github.com/hzauzqy/TransGEM/tree/3087e7d0028b02181f0024f8b99aae28c8d7ce68) · [论文](https://doi.org/10.1093/bioinformatics/btae189) | 细胞系＋表达差值到 SELFIES，Transformer 参照。 | [加载逻辑](https://github.com/hzauzqy/TransGEM/blob/3087e7d0028b02181f0024f8b99aae28c8d7ce68/TransGEM/dataset.py) 合并三折后编码，词典外部载入。重新建立 train-only 词典、长度与缓存。L5 重训须标为改编版，非原始差值复现。未见仓库级许可，使用前核实。 |
| 3 | [AET5](https://github.com/YuanZhikang-git/AET5/tree/a60c42391da21d3fb1f59ebb06f83a40b8415a1a) · [论文](https://doi.org/10.1371/journal.pcbi.1014703) | 对比学习＋MolT5，连接 T1 和 T2；以单细胞系可比子集开始。 | [加载逻辑](https://github.com/YuanZhikang-git/AET5/blob/a60c42391da21d3fb1f59ebb06f83a40b8415a1a/datasets/torch_dataset.py) 为 ID、SMILES、表达；[说明](https://github.com/YuanZhikang-git/AET5/blob/a60c42391da21d3fb1f59ebb06f83a40b8415a1a/README.md) 要求外部 MolT5。固定同一预训练预算方可同榜，否则另列预训练轨；先拆分后增广，推理遮住 SMILES 和原 ID。MIT。 |
| 扩展 | [FAME](https://github.com/AIMedLab/FAME/tree/1a763a1d4199dd08fb82e36a6d5701b417370d9c) · [论文](https://doi.org/10.1137/1.9781611977172.81) | 补充片段式条件变分生成器。 | [训练脚本](https://github.com/AIMedLab/FAME/blob/1a763a1d4199dd08fb82e36a6d5701b417370d9c/FAME/train.py) 读取预训练权重及邻居表；[采样器](https://github.com/AIMedLab/FAME/blob/1a763a1d4199dd08fb82e36a6d5701b417370d9c/FAME/model/fame.py) 依赖邻居片段。未核词表、邻居来源和预训练范围，不进主榜。未见仓库级许可。 |
| 扩展 | [CURE](https://github.com/EdwardCurry/CURE_TBDD/tree/428b6feca86c4c1c2eb85ea6398ebe528278f393) · [arXiv 版](https://arxiv.org/abs/2605.15243) | 状态对齐＋扩散；优先做真实前后状态轨的强对照。 | [说明](https://github.com/EdwardCurry/CURE_TBDD/blob/428b6feca86c4c1c2eb85ea6398ebe528278f393/readme.md) 分图 VAE、对齐和扩散三段，未在 README 获得明确权重下载地址。全量构词示例改为只用训练侧；照用前核查配置及脚本，不从名称推断泄漏。未见仓库级许可。 |

**保底策略**：任何模型因权利、权重、输入、重训或覆盖不满足门槛都不得占据主榜。先交付可独立实现的随机、训练库近邻、无条件、错配和简单条件生成对照；不能用作者表格数值填入复跑结果。初版统一预处理只代表同协议适配，不冒称论文原结果。

## 二、原生协议、预训练推理与疾病筛选参照

| 项目 | 已取得什么 | 如何比较和仍缺什么 |
|---|---|---|
| [DEG2MOL](https://github.com/KU-MedAI/DEG2MOL/tree/1419ece974513eb407dfd894660e2bbaead02833) · [论文](https://doi.org/10.1021/acsomega.6c07302) | 条件流匹配、GO 编码器及[官方资产哈希表](https://github.com/KU-MedAI/DEG2MOL/blob/1419ece974513eb407dfd894660e2bbaead02833/assets_manifest.json)。未见根许可。 | [原生输入](https://github.com/KU-MedAI/DEG2MOL/blob/1419ece974513eb407dfd894660e2bbaead02833/README.md) 要求 **10,280** 个基因列，不能把 978 列补零后冒充原版。先做官方骨架划分复现；审计因缺少骨架文件而过滤的样本。978 版需另训并标注改编。 |
| [ScafVAE](https://github.com/tiejundong/ScafVAE/tree/21574304f8ee9948f70820e55e423c9da3e6694d) | 按 DEG2MOL 的 gitlink 固定，MIT，独立放置，不计作第 11 个竞品。 | 运行时才在隔离工作副本映射至 `third_party/ScafVAE`；未下载预训练资产。 |
| [GEMGen](https://github.com/DLS5-Omics/GEMGen/tree/3d0a15debbc09ff1c92e7e294da5acf14622e0dc) · [预印本](https://doi.org/10.21203/rs.3.rs-11151710/v1) | 生成、过滤、打分推理；Apache-2.0。 | [仓库说明](https://github.com/DLS5-Omics/GEMGen/blob/3d0a15debbc09ff1c92e7e294da5acf14622e0dc/README.md) 使用细胞类型和有序上、下调基因列表，依赖 NVIDIA GPU 和两套权重。先报告无重排生成，再报自带打分；不能用自评分自证。README 指向另一预印本，权重链接显示编号与实际目标差一位，须核版本和许可。 |
| [GPS](https://github.com/Bin-Chen-Lab/GPS/tree/c11668aaa08a68ec3e2e9d93d79ca4dd1956ba98) · [论文](https://doi.org/10.1016/j.cell.2026.02.016) | RCL、GPS4Drugs、MolSearch 的代码与文档；Apache-2.0，内含独立 BSD 条款。 | 分别作为正向建模、固定库排序和种子优化参照，不能当无种子生成器。[GPS4Drugs](https://github.com/Bin-Chen-Lab/GPS/blob/c11668aaa08a68ec3e2e9d93d79ca4dd1956ba98/GPS4Drugs/README.md) 指定 Python 2.7；只考虑隔离离线复算或另标重实现，不污染主环境。 |
| [GexMolGen](https://zenodo.org/records/11092780) · [论文](https://doi.org/10.1093/bib/bbae525) | 论文指定 Zenodo 代码归档；记录标 MIT，内含 hgraph 的 MIT 声明。 | [说明](https://zenodo.org/records/11092780) 将训练代码列为待办，依赖 scGPT、hierVAE 和外部参数。只考虑无参考配体的 Standard 模式；Screen 和 Retrieving 不入生成主表。 |
| [Gx2Mol](https://github.com/naruto7283/Gx2Mol/tree/a230fc6f65b7659950a5f6780c4679609a72955e) · [会议题录](https://doi.org/10.1007/978-3-032-06066-2_20) | GeneVAE＋LSTM 源码；未见根许可。 | [说明](https://github.com/naruto7283/Gx2Mol/blob/a230fc6f65b7659950a5f6780c4679609a72955e/README.md) 仍称期刊在审，环境文件未见；相关 arXiv 正文出现 HVL2Mol 异名。代码与会议版未建立一一对应，先作为历史对照。 |

额外候选 [TranSiGen](https://github.com/myzhengSIMM/TranSiGen)（[论文](https://doi.org/10.1038/s41467-024-49620-3)）是正向表达预测器而非竞品主榜。本次 Git 连接重置，备用归档元数据返回 HTTP 429，**未获取，未计入已下载**。不影响先开展数据和控制组准备；不可把另一个正向模型未经校准直接当独立裁判。

## 三、快照的边界

`upstream/` 是按文件筛选的源码目录，不是完整克隆。Git 项目固定完整提交，导出常规源文件、环境定义、配置、说明和相关许可证；跳过数据集、模型、演示数据、带输出的 notebook、图片、构建产物和缓存。GexMolGen 代码包在内存中校验后仅保留代码与说明。保留原始文件字节；原 Git 模式在清单中，Windows 文件不是已部署可执行环境。不要直接运行下载脚本、自动解包或反序列化未知模型。

每个项目在 [manifests/](manifests/) 中记录网址、完整提交或归档标识、SHA256、可用的 Git blob 标识与排除统计。完整性校验不代表作者签名验证。无明确许可的项目仅保留供审阅，先澄清再改编、运行或分发；任何代码许可均不自动覆盖权重、数据或依赖。此处不对上游再授权。
