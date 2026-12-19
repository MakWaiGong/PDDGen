# 统一数据接口 v0（字段约定，尚无真实样本）

这里描述数据准备层的逻辑表。实际计分使用[离线评测 JSON 契约与导出模板](../../docs/offline_evaluation.md)，按查询和种子打包；不把私有真值、结构映射或独立验收端点交给预测模型。

各表使用 UTF-8，主键唯一。`query_id` 等均为随机或重编码的无语义 ID；模型仅接收白名单字段，原始文件名、药名、目标结构、注释、行号和含化合物身份的签名 ID 不进入提示或模型特征。原始数据、患者标识与内部映射不入版本库。

| 表 | 最小字段 | 关键验收 |
|---|---|---|
| `sources` | version, accession, file_sha256, upstream_digest, license_status, preparation_id | 发布版本、字节、来源、使用条件和处理代码可追溯。 |
| `interventions_private` | observation_id, parent_id, canonical_smiles, inchikey, scaffold_id, raw_pert_id, cell_id, dose_value, dose_unit, time_value, time_unit, plate_group, replicate_group, source | 原始结构保留；单位转换明示；盐、异构体和映射冲突逐项记录。 |
| `responses` | observation_id, treatment_id, control_id_or_consensus, assay_level, signature_direction, panel_sha256, vector_key, qc_flags | L3 须有匹配对照及来源；L5 记录共识来源，不虚构逐样本对照。基因顺序可重复，缺失不等同于零。 |
| `cohorts_private` | donor_key, cohort, platform, tissue, disease_group, reference_group, paired_status, batch, sample_key | 参照性质和患者配对经原始记录核实；只纳入已许可去标识数据，不能按猜测拼配。 |
| `queries` | query_id, task, cell_context, dose_or_na, time_or_na, panel_sha256, signature_kind, vector_key, context_mask | 只导出公开条件与必要掩码。疾病查询未知曝光保持 NA。排名基因列表与连续向量分轨。 |
| `private_truth` | query_id, parent_id_or_na, observed_response_key, endpoint, endpoint_source, host_group, split_id | 真值只在评测端使用，标记已测/预测/缺失；不同来源的终点不替代。 |
| `split_membership` | split_id, partition, entity_id, reason, source_version | 输出训练、验证、测试与隔离清单；报告交叉、覆盖与近邻分析。 |
| `candidates` | run_id, method, query_id, seed, attempt_id, raw_output, failure_code, parent_id_or_na, score_calls, rank_or_na, status | 每次尝试一行；无效、重复、超时与重排序失败不丢失；记录种子或参考物是否可用。 |
| `metrics` | run_id, task, protocol_version, split_id, metric, numerator, denominator, eligible_units, total_units, estimator, interval, evidence_type | 同一版本、同一口径才横比。先按条件聚合，再按独立实体估计区间。 |

**交接要求**：每次运行在 `runs/<task>/<protocol>/<run_id>/` 固定配置、代码版本、数据版本、split 哈希、环境指纹、预训练及权重摘要、模型可见字段、失败记录、候选和度量。评估器版本与训练数据另列。可发布报告只含汇总，不将原始干预数据或患者明细随仓库分发。
