# PDDGen 独立离线评测

评测端只读**已经产生的预测、固定查询与独立验收数据**。不下载数据，不加载权重，不调用模型，不生成分子，不执行训练。[现行 T1 单药与组合](../benchmarks/tasks/perturbation_prediction/protocols/chemical_generalization_v1/API.md)使用 `evaluation.chemical_response`，下文的通用向量示例不能替代专用收件与评分；`scripts/benchmark.py` 仍是数据准备工具。文献原表、公开分数复算和本项目逐例回放不混排。

## 直接运行

在仓库根使用 Python ≥ 3.10。默认示例仅依赖标准库。以下命令分别演示直接计分、导出可编辑输入、从文件回放。每次输出目录必须不存在。

```bash
python -B scripts/evaluate.py --task population_search --demo --out runs/search-demo
python -B scripts/evaluate.py --task population_search --write-example runs/search-inputs
python -B scripts/evaluate.py --task population_search --protocol runs/search-inputs/protocol.json --truth runs/search-inputs/truth.json --predictions runs/search-inputs/predictions.json --reference runs/search-inputs/reference.json --assessments runs/search-inputs/assessments.json --out runs/search-replay
python -B -m unittest discover -s tests -v
```

| 科学任务 | `--task` | 默认主指标 | 独立验收文件 |
|---|---|---|---|
| 响应向量兼容示例（非化学条件泛化协议） | `perturbation_prediction` | 变化量 Pearson ↑ 或潜表征 MSE ↓ | 观测在真值文件 |
| 表型引导的分子检索 | `phenotype_retrieval` | 前 K 个独立实测响应的平均余弦 ↑ | 固定库在真值文件 |
| 表型条件分子生成 | `conditional_generation` | 真条件相对同层错配的匹配增量 ↑ | 需要 |
| 疾病逆转虚拟筛选 | `disease_screening` | 相对全库的选择性药敏富集倍数 ↑ | 固定库在真值文件 |
| 疾病逆转分子生成 | `disease_generation` | 未用于提示的模块响应余弦 ↑ | 需要 |
| 多种群表型分子搜索 | `population_search` | 等额选测的独立实测命中骨架数 ↑ | 需要；无测量只报预测 |

把 `--task` 换成表中的名称即可生成对应模板。非生成任务不要传 `--assessments`。`--reference` 可省略；有对照时计算模型减对照，误差和成本指标越低越好。`--out` 省略时只向标准输出写 JSON 摘要。格式或约束错误返回退出码 2；合法但数据不足时写 `null`、原因与覆盖率，不能仅凭退出码宣称指标达标。

## 交接顺序与信任边界

- 评测方将[准备层逻辑表](../benchmarks/schemas/README.md)整理为 UTF-8 JSON。任何键不能重复；不得用 `NaN`、无穷或补零表示缺测。一次回放只对应一个任务、一种输入轨、一套划分和预算。大规模数据先按预注册的实验单元整理；目前单次回放在内存中计算，不适合直接装载原始表达矩阵。
- `protocol.json` 使用导出模板的结构，**不是**尚未冻结的[项目草案](../configs/protocol.v0.json)。指定 `task`、`status`、`protocol_version`、`split_id`、`split_kind`、`group_by`、非重复非负整数 `seeds`、`minimum_coverage`（大于 0 且不超过 1）以及对应任务参数。`demo` 是合成示例，`development` 用于开发，`frozen` 用于已由项目独立签收的回放。模板的阈值、种子、样本量不构成实验建议。
- `truth.json` 包含 `task`、`split_id`、`source`、有序 `panel`、`training`、可选 `validation`、完整 `queries`。每个查询有唯一 `query_id`、`context_id`（同细胞、剂量、时间、单位和其他可比实验条件）、分组键及本任务字段。只有维度、方向和坐标定义一致的向量才可放入同一面板。剂量和时间是匹配项，不默认作为模型特征。疾病任务指定 `cohort_id`，按 `donor_id` 聚合，同一供体不得跨折。
- 评测端在不暴露真值的环境里运行下例生成四个绑定值。只把不透明摘要、允许的模型输入和连接用的随机 ID 交给运行方，**不要把真值、测量结果、训练/测试成员清单或原药身份给模型**。绑定值应在预测前记录，不能对错折结果重新贴签。

```bash
python -B scripts/evaluate.py --task population_search --protocol runs/search-inputs/protocol.json --truth runs/search-inputs/truth.json --bindings
```

- `predictions.json` 及同格式 `reference.json`：复制对应的四个绑定值，另给 `task`、`run_id`、`method`、`model_sha256`、`rows`。每行是唯一的 `(query_id, seed)`，`status=ok` 时提供对应输出；`failed`、`timeout`、`abstain` 时只附可选 `failure_code`。可另报 `elapsed_ms`。缺行按 `missing_output` 保留在分母内，多行、未知种子、额外查询、未声明字段、非法向量或预算错误拒绝整次计分。生成过程已开始且有记录时，必须保留逐次尝试，不能整行改称失败来抹去成本。
- `assessments.json` 由验收端独立准备，绑定同一协议、面板、训练清单和划分。含两次运行用到的结构映射与 `results`，按 `(query_id, parent_id)` 唯一关联，不接受模型上报的有效性、命中标志或实测真值。配对条件在同一实验背景下复用原查询的验证表，测量必须针对该候选本身。独立实验标签使用 `measurement_source` 记录来源，未测候选省略 `measured`，不要填 `false`。评测器只能检查声明、摘要和文件一致性，不能从摘要证明实验真实性、真正的训练暴露或实际调用次数。须另审训练日志、授权、独立实验与计算轨迹。

## 划分与冻结

每个划分轴要求 `training`、`validation`、`queries` 提供对应键；同一个 `replicate_group` 不得跨折。只检查输入中已给出的成员，不从分子名称猜测身份。`random` 仅作诊断；`unseen_parent`、`unseen_scaffold`、`unseen_cell` 分别检查 `parent_id`、`scaffold_id`、`cell_id`；`unseen_scaffold_and_cell` 同时检查后两轴；`unseen_donor` 检查供体；`external` 检查 `source_id`，`external_deduplicated` 再检查母体和 `plate_id`。外部完整迁移和去重迁移分别报告。无环结构使用 `scaffold_id: null`，骨架留出或按骨架分组时必须给出预先划定的 `acyclic_cluster`。无环分子不贡献非空 Murcko 骨架数。

`bindings(protocol, truth)` 对规范 JSON 分别计算协议、有序面板、训练清单和划分摘要；划分摘要包含私有查询记录、训练与验证记录及划分名。训练清单应附来源版本、原文件摘要与预处理标识；摘要绑定**所给清单**，不是对上游文件的重新鉴定。规范化规则为 `json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)` 后 UTF-8 编码并计算 SHA-256。数组顺序和数值表示必须一致。

正式回放需要额外条件：

- `protocol.freeze` 提供 `eligible_contexts`、`split_ids_sha256`、`training_corpus_sha256`、`panel_sha256`、`primary_metric_version`、`profile_quality_rule`、`exclusion_rules_sha256`、`approved_by`。启用校准代理还需 `calibration_sha256`。可先由 `bindings` 计算后三类输入摘要，再填完冻结块，最后重算协议摘要。运行元数据另给 `code_sha256`、`visible_fields`、`environment`、`pretraining`；比较两次运行会检查输入字段、预训练条件和搜索条件是否一致。
- 独立验收方对已归档的 JSON 对象用 `digest(input_hashes(protocol, truth, predictions, assessments, reference))` 建立受信收据，另行保存。命令传入 `--expected-input-sha256`；Python 接口传 `expected_input_sha256=`。缺收据或不一致即停止。不得对待验文件现场自签或通过修改状态冒充正式成绩。对照或验收文件缺省时用 `None`。签收必须在项目外部执行，离线工具不提供身份认证。

## 各任务如何计分

**细胞扰动响应预测。** `representation=paired_expression` 时提供 `baseline` 与实测 `observed`，提交 `response` 为处理后预测；两端减同一匹配对照后报 `delta_pcc`、MSE、余弦、非零实测维度的符号一致率，另报绝对状态相关和误差。`delta` 直接提交同尺度响应签名，不提供基线。`embedding` 提交同一固定编码器定义的坐标，主报 `embedding_mse`，不伪装基因 PCC。可在训练记录中提供同 `context_id + plate_id` 的 `delta`，计算扣除训练同板均值的相关；测试板另按母体合并，至少两个不同母体且预测完整才分别中心化。常量残差相关为 NA。相同背景和 `goal` 下还可比较预测与真实目标距离（MSE）的 Spearman；配对模式的目标在变化量空间。

**固定库共用契约。** 查询的 `library` 每个母体一条，`context_id` 必须相同。`scores` 是母体到模型分值的完整映射，可提交完整原库或准确排除后的全库，不接受挑选的短名单。按 `score_direction=higher/lower` 先确定方向，按分值排序，同分按母体 ID 字典序；AUROC 和 Spearman 对同分使用平均秩。排名后才读取验收标签，缺测不回填下一名。

- **表型引导的分子检索**：`retrieval_mode=discovery` 先排除目标母体和同一 `replicate_group`。`target` 对比前 `unique_top_k` 个独立响应 `response`，要有 `evidence_type=independent_measurement` 和 `endpoint_source`。无独立测量时省略响应，近零向量不可评。`moa` 为标签列表，至少一个标签重合算相关；Recall 分母为全体合格库中已知相关母体数，Hit 只判是否至少一个，另报标签覆盖。`original_diagnostic` 单开原药准入库，仍排除相同实验重复，报 Hit@K 和倒数排名。
- **疾病逆转虚拟筛选**：提供 `evidence_type=independent_sensitivity`、`endpoint_source`、逐项 `viability_stratum` 和独立 `selectivity`（先统一为越高越选择性），可用 `exclude: true` 排除参与建目标的药物及同族。`selectivity >= sensitivity_threshold` 算阳性。前 K 有标签者阳性率除以全库有标签者阳性率，另报 AUROC、Spearman、各活力层内部重新取前 K 的结果。K 不足、标签覆盖不过线或全库零阳性时不能给出富集倍数。该结果不是疾病恢复。

**生成与搜索共用契约。** `attempts_per_query=N`、`unique_top_k=K`、`scoring_calls_per_query` 为每查询每种子每个实验臂的原始尝试数、唯一输出截断和评分调用上限。`attempts` 数组严格按时间排列，`attempt_id` 从 1 连续，逐次提供 `status`、增量 `score_calls`、`raw_output`，选中者另给 `rank`。允许 `ok`、`invalid`、`timeout`、`decode_failed`、`filtered`、`score_failed`、`duplicate`；超时和解码失败可没有原始输出。即使调用失败也要记账；排名只允许成功项，必须连续覆盖 `min(K, 成功去重母体数)`，不可重复。合法率分母 N，唯一率分母为合法尝试，新颖率分母为合法去重母体；评分失败不抹去已有合法结构。另报条件内去重母体两两 Tanimoto 距离均值、骨架覆盖、训练外骨架及可选 `reference_fingerprint` 最大相似度。

- `chemistry=registry`：独立验收端提供 `registry`，键为 `raw_output` 原文，值为 `{parent_id, scaffold_id, fingerprint}` 或明确已核验为非法的 `null`，缺少映射报错。指纹是非空、去重的非负整数置位列表。训练记录至少包含同规则下的母体和骨架。`chemistry_version` 在协议与验收文件中必须相同。
- `chemistry=rdkit`：在已有 RDKit 的独立环境中使用，`chemistry_version` 必须等于 `rdkit_version()` 返回值（核验版本 2025.03.6），不传注册表。拒绝多组分和歧义结构；去映射，Cleanup、Uncharger、保留立体信息的规范 SMILES，不主动合并互变异构体。Murcko 骨架不含手性，Morgan 指纹半径 2、2048 位、不含手性。训练清单也须先按同版处理。需要中和前的盐或不同标准化规则时应另开输入轨。
- 可选 `query_fcd`：协议与验收文件给相同 `chemnet_sha256`，真值提供 `fcd_reference` 矩阵，验收方提供 `chemnet` 母体到等宽向量的映射。使用 NumPy 和无偏协方差，当前按每查询每种子合法唯一结构集计分，缺向量或任一集合少于两个样本为 NA。并非全数据集混合计算的 FCD；工具不加载 ChemNet。

**表型条件分子生成。** 查询指定 `target`、`signal_bin` 及可选 `mismatch_id`（同背景、同信号层、不同母体）。提交同一错配 ID 和等预算 `permuted_attempts`，与 `attempts` 分账。两个臂都按原查询的验收表计算每个已覆盖候选的 `cos(response, target) − cos(response, 错配目标)`，分别取前 K 均值再做真减错配。缺配对、近零、填充或覆盖不足则不算增量。`response` 来自独立评估端，`in_domain` 标明适用域。此任务和疾病生成均要求 `evaluator_sha256` 绑定，`calibrated=false` 不出功能代理成绩，校准通过后仍拒绝模型或重排器自评。

**疾病逆转分子生成。** `prompt_modules` 不得与 `panel` 中验收模块相交；验收端按同一候选的余弦 ≥ `module_threshold`、`stress_risk` ≤ `max_stress` 和 `viability_risk` ≤ `max_viability_risk` 联合判定，分报三项及联合率。`measured` 是独立实验判定的布尔值，不由代理推断。目标策略比较要求同一个 `model_sha256` 和相同 `reranker_sha256`（不用时双方均省略）。

**多种群表型分子搜索。** 对照要绑定一致的 `start_pool_sha256` 及 `predictor_sha256`。每个成功项都提供 `prediction`，且有收费调用。`target`、`weights`、`scales`、`tolerances` 按同一坐标排列。距离为 `sqrt(sum(weights * ((prediction - target) / scales)^2))`，不超过 `epsilon` 且每个非空容忍值限制的原单位绝对误差都合格才命中。报告全池和最终列表的预测命中率、不同命中骨架、首次预测命中之前及当次的累计调用和尝试数。无评分或未命中时首次成本为 NA，不以预算伪造一次命中。独立 `measured` 为同坐标实测向量，应用相同阈值。

两种有选测预算的任务都只验收已选前 `assay_top_k`，不因缺测改选。仅当全部选测位置都有独立测量才计 `measured_hit_scaffolds` 和 `measured_hit_rate`；不完整时仅报覆盖与已测子集描述。命中后按非空骨架去重，无环命中分子另计。没有真实标签时严格保留预测与实测的区别。

## 输出与复核

`summary.json` 记录输入、源码指纹、环境、方法、版本、分层结果和失败汇总。`metrics.csv` 为长表，`queries.jsonl` 是含逐查询逐种子指标、比例原始分子分母、失败及预算的私有明细。`sha256.json` 是最后写入的文件校验清单；缺失即未完整交付。不要公开私有逐例文件。各输入原件及外部日志由运行方另行只读归档。

先在同一查询内平均有效种子，再在独立组内平均查询，最后等权平均各组。按供体和队列分开的疾病任务不混合汇总。`model_minus_reference` 只在相同查询、种子和指标均有效时先求差，再分组；不是两个总体均值之差。`coverage` 是可评查询×种子占计划单元的比例。`observed_only` 为条件描述；覆盖不足时 `estimate=null`。另列总查询、全部种子完整查询及有效组数。主指标达到覆盖门槛且至少 10 个有效组时，固定随机种子 0 做 1,000 次组重采样，给出 95% 百分位区间；小样本只给描述，不把重复种子当作生物学重复。

从 Python 调用时确保 `src` 在导入路径中，使用 `from pddgen.evaluation import evaluate, export, bindings, digest, input_hashes`。`report, details = evaluate(protocol, truth, predictions, assessments=None, reference=None)` 不落盘，`export(new_directory, report, details)` 写出以上文件。`demo` 只验证计算和交接；正式数据适用性、模型校准、实测独立性与分组覆盖仍需单独审查。
