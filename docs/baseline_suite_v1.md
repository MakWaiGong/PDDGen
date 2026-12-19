# PDDGen v1｜基线、复算与验收

[结果矩阵](../reports/PDDGen_Baseline_Reference.xlsx) · [文本表](../reports/PDDGen_Baseline_Reference.md) · [五折审计](../reports/baseline_suite_v1_audit.json) · [相对去分子模型的配对差](../reports/baseline_suite_v1_contrasts.json) · [交付清单](../reports/baseline_suite_v1_delivery.json)

这是一套**离线性能参照**。原有 v1 的模型、划分和评估器保持不变；不是新训练一版 PDDGen，也不是项目正式签署的盲测。工作簿前六页按任务分表，一行一个方法或对照、一列一个指标。其余新页是补充诊断；灰色“原档”页保留更新前的数据、来源和未测方法。历史成绩不进入本轮实测排名。

## 如何判断下一版是否有进步

| 问题 | 参照与判读 |
|---|---|
| 能否从分子信息获益？ | L1000 整药五折先看变化 PCC，再看对照块内 PCC。去分子臂为 0.63516 / 0；结构核残差迁移为 0.64161 / 0.08051；XPert 为 0.63151 / 0.09205。只看整体 PCC 会把对照表达的贡献误认为分子区分能力。 |
| 能否检索到响应更接近的候选？ | L1000 固定 MSE 排序，取前五的实测响应余弦。PDDGen 0.01986，XPert 0.02277。sci-Plex 骨架留出另算：PDDGen 0.01367，指纹岭回归 0.03361。不得混用两个查询库，也不能把探索性的最佳排序改成主结果。 |
| 真提示是否优于错配？ | sci-Plex 的 PDDGen 真／错配提示合法数分别为 358／382，均以 3,584 次尝试为分母。结构合法性与目标达成不同；输入改变输出也不等于功能增益。 |
| 筛选结果是否稳定？ | 单一 HuH-7 回顾性案例：全库两模型均命中 3/5，排除本项目训练与验证母体后 PDDGen 1/5、GPS4Drugs 2/5。只相差一个；不是可推广的效力差，更不是临床验证。 |
| 疾病提示能否稳定生成合法结构？ | 五个种子、每种子 128 次。PDDGen 20/640，SmilesGEN 符号适配 86/640。训练信息、重排和计算开销不同，不能据此说功能更好。 |
| 多种群搜索是否值得？ | 封闭库按查询计算入选的命中骨架数，PDDGen 0.57368，随机 0.57734，MaxMin 适配 0.58626。主臂减 MaxMin 的 95% 区间为 [−0.03017, +0.00492]，未显示稳定优势。开放搜索没有独立测量。 |

## 冻结、来源与比较口径

- [原索引](../reports/run_index.json) SHA-256 为 `ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c`。逐项检查 200 个文件。正式运行以本机可校验的记录为依据，工作区已有其他改动不属于本次结果。没有以测试集重新选模。补充对照是在已知 v1 结果后增加的，不能作为预注册验证；迭代后需要新的外部确认集。
- [L1000 源矩阵](https://zenodo.org/records/17182939)；[公开预测](https://zenodo.org/records/22095049) v2.0.0；[固定预测索引](https://github.com/baijinming97/drug-perturbation-benchmark/blob/55edbfefbbd94a8e09387c3b1dc28a6b4f343f0e/data/analysis/benchmark_predictions/asset_index.csv)；[评测定义](https://github.com/baijinming97/drug-perturbation-benchmark/blob/55edbfefbbd94a8e09387c3b1dc28a6b4f343f0e/experiments/_shared/evaluation/evaluate_all.py)。固定 SDST 131419，测试折 f，验证折 (f+1) mod 5，其余训练。78,453 条配对记录，8,276 个药物 ID。按药物 ID 留出，不等于骨架留出。原折身份表逐行对齐样本、药物和细胞系；五折测试并集恰覆盖一次。
- 新核取 TranSiGen、DeepCE、MultiDCP、CIGER、PRnet、PertDiT 的 30 份折外预测，另有 10 份归一化真值／对照和 10 份训练均值。复用已锁定的 XPert 和 MLP 各五份预测。逐项检查压缩内容、长度、摘要、形状及有限性。**复算公开预测不等于重训八种模型**。MLP 是仅用对照表达的条件，CIGER 仅作排名诊断，PRnet 与 PertDiT 用发布方归一化口径；后面三种不加入统一原尺度的差值和 RMSE 比较。
- [本地 31 项实现](../src/pddgen/benchmarks/reference_metrics.py)不导入上游评估脚本。原始变化量为处理后减配对对照，按发布真值摘要辨别先相减还是先转精度；跨方法配对差统一用本地变化量。PCC 为逐行相关、折内平均、五折等权；SD 为折间样本标准差。块内诊断只保留有至少两种药物的相同对照表达块，先对“块 × 药物”取均值，再去块均值，近常量预测按原协议计零。相同对照不是物理孔板标识。
- [五折审计](../reports/baseline_suite_v1_audit.json)对 13 组结果共 65 个折次用独立 float64 公式重计变化 PCC。8 个外部模型共 40/40 折通过发布值复核，最大绝对差 7.41×10⁻⁸。外部 1,240 个指标格中，160 个次指标格超过容差：127 个正／负方向 P@K、3 个 Top-K PCC、30 个 MMD。容差为主指标绝对值 2×10⁻⁶，次指标 2×10⁻⁶ × (1 + |发布值|)。保留发布值、本次值、绝对偏差及折号，**不按这些差异格排名**。
- 除 MMD 外最大偏差约 7.35×10⁻⁵，可能受并列排序影响，原因未证实。MMD 使用逐基因有偏高斯核平方距离（γ=1）。对 TranSiGen 折 0 的第 0、489、977 列全样本直接两两求和，与低内存积分实现绝对差均小于 10⁻¹⁰。这是计算实现抽查，不解释六个新增公开模型的 MMD 发布值分歧，不能断言原表有误。
- [结构核残差迁移](../runs/baseline_transfer_v1/summary.json)以各折冻结的去分子模型为背景，只在训练折拟合共享及细胞系残差，用验证折选系数。57 个无法解析的药物 ID、179 行仍保留，仅用背景预测。它借鉴结构迁移思路，不是原版 UnDetect。相对去分子模型的变化 PCC 差为 +0.00644 [ +0.00548, +0.00745 ]，五折同号。PDDGen 减结构迁移为 −0.01945 [−0.02086, −0.01795]。两种差值方向不同。
- [L1000 检索](../runs/baseline_dpb_retrieval_v1/summary.json) 4,058 条固定查询，每库 10–49 项。候选按预测排序，查到哪些候选先封存，实测响应只用于计分；对相同输入的恒定预测按固定哈希顺序破并列。另算余弦排序和无权重双向 KS（非 CLUE 原版），披露第 5、6 位并列数。五折区间在折内按药物 ID／查询药物配对重抽 2,000 次，种子 0，不含换划分、重训及多重比较校正。候选共享，不能把所有入选槽位视为独立样本。
- [sci-Plex 骨架留出](../runs/baseline_sci_v1/summary.json)为 977 基因开发集。响应 442 查询／28 骨架，检索 56 查询／14 骨架，区间按骨架配对。训练侧 1,590 行、103 母体、89 骨架。除均值、近邻、结构桥接和理化性质匹配随机外，[表达到指纹的线性对齐](../runs/baseline_alignment_v1/summary.json)用 800 条训练记录、410 个母体与背景组合；真配对减错配重训的前五实测余弦差为 +0.01260 [ +0.00577, +0.01934 ]，仅说明所示开发集能检出配对信息。

## 生成、筛选与搜索的证据边界

- [SmilesGEN 适配](../baselines/adapters/smilesgen_ref/README.md)核验并使用固定版本双 VAE 网络定义，按本地划分重新训练，未使用作者权重。sci-Plex 预热 100 轮、联合训练 64 轮；[疾病提示适配](../baselines/adapters/smilesgen_hcc_ref/README.md)在整药折 0 训练 46,820 行、验证 15,642 行，8+6 轮，使用 164 位符号而非 978 维连续训练目标。两者均以验证条件 token NLL 选择联合训练第 1 轮，后期过拟合。两份最佳数值权重均已独立回放；原始尝试不因未终止、无效、重复而补抽。疾病提示逐种子去重合计 86，跨种子合并后 85。上游代码及许可见适配说明。
- [线性条件投影](../runs/linear_generation_v1/summary.json)在固定条件下用 406 条训练记录拟合两个岭回归头，复用 v1 联合训练过的分子 VAE，不调用 JEPA 评分，不是完全独立的生成器。真／错配各 3,584 次，全部回放一致。真条件只有 21/28 个查询有合法输出，唯一率和新颖率不满足 80% 覆盖要求，不能填入仅在有输出查询中得到的 100%。
- [筛选基础对照](../runs/baseline_hcc_v1/summary.json)的多种逆转排序共享冻结预测，不算独立训练模型。[独立近邻和核岭](../runs/baseline_hcc_fit_v1/summary.json)只有 26 行、25 个训练母体；近邻 + KS 在排重库的前五截点并列，命中可能为 1–2 个。全库 62 项中 16 阳性，本地排重库 27 项中 7 阳性。这里的阳性按既有相对药敏阈值定义，不代表疾病逆转。
- [GPS4Drugs](../runs/baseline_gps_v1/summary.json)取[固定提交](https://github.com/Bin-Chen-Lab/GPS/tree/c11668aaa08a68ec3e2e9d93d79ca4dd1956ba98/GPS4Drugs)的四个模型与配套特征，核对 Git 对象和字节摘要，只解析既定数值存储，不反序列化外部对象。用 CPU 移植推理，保留上游函数式 dropout，三分块、种子 1，按细胞系取概率中位数。共有面板为 61/164；关 dropout、连续分及扩展 213 项另列。四个细胞系均非 HuH-7，外部训练暴露未知。未合并 PRISM 或采用原论文成绩。
- [封闭库搜索](../runs/baseline_catalog_v1/summary.json)每个方法同三个起点，查 9 选 3，使用相同冻结的折外预测。每臂 36,522 次预测查询、12,174 个入选实测槽位，余弦 ≥ 0.10 算命中。MaxMin 和 GP-UCB 是适配对照。[开放搜索](../runs/baseline_search_v1/summary.json)另用 28 × 128 次，只有结构诊断。[局部几何开关](../runs/geometry_control_v1/summary.json)共同起点，后续随机流不同，实际调用 574（370 次 JVP + 204 次解码后评分），原版 211；两者独立测量均为 0/84，不能填成零命中。
- [外部资产台账](../runs/baseline_assets_v1/inventory.json)是接入前快照，不覆盖后续已运行的 GPS 记录。TransGEM 仍缺匹配词表和许可核查；AET5、CURE、FAME、GexMolGen、Gx2Mol、GEMGen 的完整模型、训练依赖、版本或使用条件未核清；DEG2MOL 要求 10,280 基因，不能用补零伪造同口径。超时表示未知，不表示未公开。未取得独立功能测量的栏位保留缺测。

## 复核与重跑

实验环境：Windows，Python 3.10.16，PyTorch 2.8.0，NumPy 2.2.4，SciPy 1.15.2，pandas 2.3.2，h5py 3.15.1，Numba 0.62.1，RDKit 2025.03.6；GPU 任务使用 RTX 4070 12 GB。CPU 数值库单线程。工作簿使用带 openpyxl、XlsxWriter 的独立 Office 运行时。下列命令均以项目根目录为当前目录，并先激活相应环境。不要用 `-O` 关闭验收断言。

```powershell
$env:PYTHONPATH="$PWD\src"
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:PYTHONIOENCODING='utf-8'
python -B scripts/verify_baseline_suite.py --check
python -B scripts/baseline_contrasts.py --check
python -B scripts/seal_baseline_suite.py --check
python -B tests/test_sci_reference.py --verify-real runs/baseline_sci_v1
python -B tests/test_sci_alignment_reference.py --verify-real runs/baseline_alignment_v1
python -B tests/test_linear_generation_control.py --verify-real runs/linear_generation_v1
python -B -m unittest discover -s tests
```

前一条 `--check` 核对核心证据及 v1 索引，第二条重新计算配对差，第三条核对原 200 项、核心清单、补充运行、资产和交付文件。要重新读取预测、独立计算 PCC 和抽查核距离，使用 `python -B scripts/verify_baseline_suite.py --out runs/fresh_audit.json`，指定不存在的新文件。回放与验证依赖本机数据及检查点；仅有 Git 源码或工作簿不能复算。命令失败应立即停止，不能使用上一次输出替代。

### 按阶段重跑的入口

仅在**保留原 v1 和必要输入、没有本轮输出的独立工作副本**中实跑。下面按 `python -B scripts/<入口>.py <阶段>` 执行；箭头两侧是独立进程。运行时记下上一阶段打印的摘要，逐一作为下一阶段的 `--expected`，不能把新文件自行算出的摘要当作先前承诺。跨运行时间、环境及日志不同会改变摘要。`--fetch` 涉及联网，只在缺少已许可输入时使用；本次已有资产不需要重复获取。

| 入口 | 本次运行顺序 |
|---|---|
| `dpb_assets` | `--fetch` → `--means --fetch`；已有旧版 XPert、MLP 和身份表为前提 |
| `structure_transfer_reference` | `context` → `fit` → `score` → `verify` |
| `dpb_reference` | 不带参数跑默认组 → `--models StructureTransfer --transfer runs/baseline_transfer_v1` |
| `dpb_retrieval_reference` | `predict` → `score --expected <锁摘要>` |
| `sci_reference` / `sci_alignment_reference` | 前者 `predict` → `score`；后者 `fit` → `predict` → `replay` → `score` |
| `smilesgen_reference` / `smilesgen_hcc_reference` | 后者先 `prepare`；再分别 `fit` → `predict` → `verify` → `score` |
| `linear_generation_control` | `fit` → `predict` → `replay` → `score`，CPU |
| `hcc_reference` | `predict` → `score --expected <决策摘要>` |
| `hcc_fit_reference` | `fit` → `predict --expected <拟合摘要>` → `score --expected <决策摘要>` |
| `gps_assets` / `gps_reference` | 资产脚本 `--fetch`；推理脚本 `predict` → `score --expected <决策摘要>` |
| `search_reference` / `catalog_reference` | 前者 `closed --device cpu` → `open --device cuda` → `score`；后者 `run` → `score` |
| `local_geometry_control` | `run` → `score`，CUDA，复核原版第一批输出与预测调用 |

本轮补充脚本采用固定回执，防止混用其他版本结果。`baseline_contrasts.py` 绑定本次核心审计；`report_baseline_suite.py --out <新目录>` 使用本次已核验输入重新排表，不覆盖文件。新实验需另建证据版本，不把新结果写回这份冻结清单。`failed_context_header` 为早期文件头错误的失败尝试，不在正式结构迁移结果内；疾病适配首次跨后端诊断中断也未作为成功结果，见适配记录。文件摘要验证内容是否变化，不证明独立第三方签署、运行时访问隔离或外部模型从未见过测试数据。
