# PDDGen：条件功能度量实现与实测说明

## 到底按什么相邻

编码器将每个规范结构编码为固定的分子后验均值。分子 VAE 只优化带前缀遮挡的字符重构和 KL，不在全局化学空间拉近分子对。细胞输入是匹配对照群体的表达均值。固定状态坐标保留表达，另一个可学习分支用同一细胞系作正例、不同系作负例；没有正例或负例的锚点不计对比损失。目标为停止梯度的实测变化，以训练折全局变化尺度标准化；处理值不作为分子特征。给定对照、剂量、时间，JEPA 响应预测的距离决定候选功能近邻。这不等价于知道机制，也不保证预测正确。

- [分子 VAE](../src/pddgen/models/molecule.py) 用固定可打印 ASCII 字表，无测试词表。采样一次计一次，未终止序列不重抽。
- [条件模型](../src/pddgen/models/conditional.py) 的预测头输出变化量；配对表达任务再加回同一个对照。去分子臂独立重训，作用向量在预测器中始终置零，不是推理时临时屏蔽。没有 EMA 或可退化的可训练目标编码器。
- [搜索](../src/pddgen/models/search.py) 第一批从标准正态采样，四个种群分别变异，按目标距离更新，重复骨架可被其他精英替换；命中层优先展开不同非空骨架。实际评分用 RDKit 规范化后重新编码的分子，不能从提议点直接报分。可选局部几何只在随机二维子空间中用两次 JVP 近似下降／切向方向并记费。正式比较的开发配置关闭该选项；真实验证条件做过五种子调用和动作一致性检查，不是性能消融。
- [模型交接](../src/pddgen/training/predict.py) 按任务限制字段，拒绝未知私有键，目标表型只进入检索或搜索目标，不作为正向预测器特征。程序边界不等于物理权限隔离，正式签收仍需独立执行环境。

## 软件、存储与授权

运行位置为本地 Windows 项目根，Python 3.10.16、PyTorch 2.8.0、RDKit 2025.03.6、NumPy 2.2.4、pandas 2.3.2、h5py 3.15.1、SciPy 1.15.2，RTX 4070 12 GB。激活含这些依赖的环境，确保该环境的 `Library/bin` 在 PATH。CPU 可运行但不承诺逐位相同。以下命令使用新目录；已有运行不得覆盖。原始数据、权重、测试真值和逐条预测不进入 Git，不自动上传。评测器原有 `frozen` 签收规则未改，原生公开基准和汇总案例均无权自行签收。

## 公开整药五折：独立原生轨

来源：[XPert v1.1 开放数据](https://zenodo.org/records/17182939)（CC BY 4.0；[第二发布源](https://figshare.com/articles/dataset/28955141)），[公开基准 v2](https://zenodo.org/records/22095049) 及[固定版本清单](https://github.com/baijinming97/drug-perturbation-benchmark/tree/55edbfefbbd94a8e09387c3b1dc28a6b4f343f0e)。[本次设置](../configs/experiments/drug_blind.json)记录摘要和种子。`data/raw/zenodo17182939/` 保存已校验归档、取出的 SDST 矩阵、药物表和 source.json。`data/raw/zenodo22095049/` 仅取基因顺序、五折身份和 `published/` 下两种对照的主表预测及测试 ID。源索引：[asset_index.csv](https://raw.githubusercontent.com/baijinming97/drug-perturbation-benchmark/55edbfefbbd94a8e09387c3b1dc28a6b4f343f0e/data/analysis/benchmark_predictions/asset_index.csv)。不解包模型、不反序列化上游权重。

按发布的 pert_idx 首次出现顺序、RandomState(131419)、五等分复原，轮换一折测试、后一折验证、余下三折训练。每个 ID 与观测的药物、细胞、角色、顺序均逐一比对源 CSV。所有干预均为 10 μM、24 h。原任务以发布的 standard_smiles 为输入，完整保留原 ID，包括本项目正常单组分规则无法识别的 57 个。补报排除它们及可识别跨折母体的子集；不称骨架、细胞或板留出。基因表发布的是位置索引，面板同时绑定 H5AD 原始基因顺序。

每折从零训练 12 轮 VAE，只用该折训练结构，再冻结其后验均值。为适配 978 维 L1000，背景与作用条件仍来自同一架构，使用 1536 宽状态／预测头、标准化变化 MSE 与相关损失等权加同系损失。两臂共享该折训练得到的同一化学编码器，各自重训 JEPA，最多 60 轮，以验证变化 PCC 选模，连续 10 轮无提升即停。模型只用匹配对照、结构和固定剂量时间；细胞标签仅作训练监督。各折参数与统计量独立，不把其他折权重拿来预训练。完整模型与对照总训练约 325 秒。测试前不据测试分数换模型。

```bash
python -B scripts/drug_blind.py prepare --raw data/raw/zenodo17182939 --ids data/raw/zenodo22095049 --config configs/experiments/drug_blind.json --out data/processed/drug_blind_v1
python -B scripts/drug_blind.py fit --data data/processed/drug_blind_v1 --config configs/experiments/drug_blind.json --out runs/drug_blind_v1 --device cuda
python -B scripts/drug_blind.py score --data data/processed/drug_blind_v1 --runs runs/drug_blind_v1 --out runs/drug_blind_v1/scored
python -B scripts/verify_pddgen_run.py --track drug_blind --data data/processed/drug_blind_v1 --runs runs/drug_blind_v1 --out runs/drug_blind_v1/replay.json --device cuda
python -B scripts/replay_published.py --data data/processed/drug_blind_v1 --runs runs/drug_blind_v1 --archive data/raw/zenodo22095049/published --external reports/dpb_sources.json --raw data/raw/zenodo17182939/l1000_sdst_78453.h5ad --out runs/drug_blind_v1/matched_replay
```

[原生计分](../src/pddgen/benchmarks/drug_blind.py)复现[发布函数](https://github.com/baijinming97/drug-perturbation-benchmark/blob/55edbfefbbd94a8e09387c3b1dc28a6b4f343f0e/experiments/_shared/evaluation/evaluate_all.py)的逐观测变化 Pearson（分母加 1e−8）和逐观测 RMSE，折内取行均，折间等权。与项目按实体宏平均不同。另按 [UnDetect 的定义](https://github.com/CyclopsRay/UnDetect/blob/c7e835915f1b6390efe82294486e2cd7d2c34d62/scripts/analyze_within_plate.py)以完全相同的 float32 对照为背景块，而非物理孔板：同块同药先平均，至少两个测试药，真值与预测各去块均值，预测残差最大绝对值低于 0.001 时作常数，常数记零。区间为折内配对重抽药物 2,000 次、折间等权的百分位区间，不包含重新划分、重新训练及共享候选库的不确定性。

第一次发布回放因 MLP 真值哈希与 XPert 不同中止。复查原始 float64 矩阵后证实：MLP 先相减后转 float32，XPert 先转再减。两种逐折真值和控制都与各自官方哈希完全匹配，最大差异 9.54×10⁻⁷。`matched_replay` 为最终目录，以 XPert 口径统一复算，两种原始分数也独立复核。保留未完成的 `public_replay`，不用于报告。

### 附加诊断，不是公开原榜或从头生成

在冻结的折外预测上，按 drug_id 哈希把干预划为目标或候选，两组不重叠。每个目标取一条合格查询，候选同细胞、时间、剂量，同一个匹配对照块，且与目标对照块不同；选择符合规则的最大库（至少 10 个），距离同分按预置哈希，不按实测打破平局。4,127 个目标中 4,058 个可评，候选库 10–49 个。逐折核实无自匹配和规范母体重叠。XPert 与 MLP 为重排公开预测，非作者发表的检索成绩。

封闭库诊断固定前三个起点，三个种群各迭代三次；不重复查询，均限制为九次折外预测查表，按距离和不同骨架选三项。选定后才查候选各自的实测响应，以余弦 ≥ 0.10 定义方向命中，统计不同非空骨架。这一阈值仅作探索性定义，不表示生物学效应显著。封闭库把变异投影到现有分子，不是解码新分子、更不是新分子湿实验。

```bash
python -B scripts/catalog_diagnostic.py run --data data/processed/drug_blind_v1 --runs runs/drug_blind_v1 --out runs/drug_blind_v1/catalog --device cuda
python -B scripts/catalog_diagnostic.py score --data data/processed/drug_blind_v1 --runs runs/drug_blind_v1 --decisions runs/drug_blind_v1/catalog --out runs/drug_blind_v1/catalog_scored
```

## sci-Plex 3：独立骨架留出开发轨

使用 [chemCPA 发布子集](https://zenodo.org/records/24660655)（记录标 MIT，417,009,839 B）和 [GEO 原始设计注释](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl/GSM4150378_sciPlex3_A549_MCF7_K562_hashTable_metadata.txt.gz)。[配置与原始校验](../configs/experiments/sciplex_scaffold.json)。仅取发布的 977 个共有基因，不用按全体选出的附加高变基因或 DEGs；发布前的归一化不宣称是本地训练折拟合。只用 K562 批 4 和 MCF7 批 2，24 h，10、100、1,000、10,000 nM；A549 设计含 24/72 h，处理文件缺逐行时点，故排除。按原表规范结构交叉核对，187 项剔除非法或多组分 29、合并产品 1、不唯一匹配 1、无环 2。剩余 154 个母体，138 个骨架。组均值至少需 15 个细胞；68 组不足，另有 1 个设计组合在所取批次没有行。对照分折独立，不把群体当作同一细胞前后配对。

先按骨架分组，再只在训练折用 103 个母体预热 800 步，联合优化 64 轮；验证变化 MSE 最小的轮次为完整模型 2、去分子 5。最初无热身试训中，训练分子贪心完全重构 0/103，另一次对照命令漏开去分子参数。两次均在测试前排除，保留于 `runs/sciplex_v1/`。`runs/sciplex_v2/` 沿用原先的划分与推理预算，重训后核验了开关、热身日志一致与权重不同。

检索在 1,000 和 10,000 nM 取独立骨架集合，重复 1 为查询、重复 2 为候选，真实候选响应不输给排序器。条件生成和多种群搜索只用 1,000 nM，单种子 29，每臂 128 次尝试、至多 128 次评分，前 5，选测 3。比较的是相同上限而非相同实际成功次数。错配按训练侧同条件范数中位数分层，组内循环，不把错误提示的响应换成新真值。分组自助区间由独立评测器给出；只反映固定模型下的抽样差异。

```bash
python -B scripts/pddgen.py prepare-sciplex --matrix data/raw/zenodo24660655/sciplex_complete_middle_subset.h5ad --design data/raw/GSM4150378/GSM4150378_sciPlex3_A549_MCF7_K562_hashTable_metadata.txt.gz --config configs/experiments/sciplex_scaffold.json --out data/processed/sciplex_v1
python -B scripts/pddgen.py fit --fit-dir data/processed/sciplex_v1/fit --config configs/experiments/sciplex_scaffold.json --out runs/sciplex_v2/full --device cuda
python -B scripts/pddgen.py fit --fit-dir data/processed/sciplex_v1/fit --config configs/experiments/sciplex_scaffold.json --out runs/sciplex_v2/no_action --device cuda --no-action
python -B scripts/pddgen.py views --cohort data/processed/sciplex_v1 --config configs/experiments/sciplex_scaffold.json --out data/processed/sciplex_views_v2
python -B scripts/pddgen.py submit-sciplex --fit-dir data/processed/sciplex_v1/fit --views data/processed/sciplex_views_v2 --weights runs/sciplex_v2 --out runs/sciplex_v2/predictions --device cuda
python -B scripts/score_sciplex.py --views data/processed/sciplex_views_v2 --runs runs/sciplex_v2/predictions --out runs/sciplex_v2/evaluation
python -B scripts/verify_pddgen_run.py --track sciplex --data data/processed/sciplex_views_v2 --runs runs/sciplex_v2 --out runs/sciplex_v2/replay.json --device cuda
```

## 肝癌汇总案例

[疾病方案](../configs/experiments/hcc_external.json)单独锁定。使用 [MSigDB 上调](https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/ACEVEDO_LIVER_CANCER_UP.html)与[下调集](https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/ACEVEDO_LIVER_CANCER_DN.html)（GSE10842，CC BY 4.0），仅取与面板相交的 107 上调、57 下调，反向单位符号作为目标，未提示基因不补零。按事先指定的公开折 0 训练侧 HuH-7 独立对照向量均值预测。使用 [ChEMBL 37 的 Sanger 药敏](https://www.ebi.ac.uk/chembl/api/data/source/5.json)（[CC BY-SA 3.0](https://www.ebi.ac.uk/chembl/about)，CHEMBL1201861），对照 A549、MCF7、PC-3、HT-29、SK-MEL-28、OVCAR-3。只留严格等号、正值、nM、无重复和有效性标记的 IC₅₀；同药同系取 log₁₀ 中位数，至少 3 个其他细胞系可测。相对中位数敏感至少两倍为阳性。该结果易受可测药物范围、细胞活力和队列选择影响；不是 PRISM，不代表临床疗效或正常细胞安全。用一个汇总案例而非伪造供体，完整库和排除可识别开发母体后分别报告。生成仅按结构验收，不把评分模型当作独立裁判。

```bash
python -B scripts/hcc_case.py prepare --config configs/experiments/hcc_external.json --data data/processed/drug_blind_v1 --source data/raw --out data/processed/hcc_external_v1
python -B scripts/hcc_case.py predict --public data/processed/hcc_external_v1/public.json --runs runs/drug_blind_v1 --out runs/hcc_external_v1/predictions.json --device cuda
python -B scripts/hcc_case.py score --views data/processed/hcc_external_v1 --predictions runs/hcc_external_v1/predictions.json --out runs/hcc_external_v1/summary.json
python -B -m unittest discover -s tests
```

所有比较均为公开数据离线计算。未进行新化合物的合成与实验，未使用其他项目的数据；未将项目方签收规则降级。需要正式项目成绩时，请在新的独立样本上预注册、签收和验收，不把已经看过的开发集重新贴签。
