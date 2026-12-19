# SmilesGEN / sci-Plex adaptation v1

外部方法的本地独立重训，限 sci-Plex 3 的离线结构诊断。不是 SmilesGEN 原文数字复现，也没有使用作者权重。上游 [SmilesGEN](https://github.com/hliulab/SmilesGEN/tree/63f71cdeae5d097bd2e5805201d0edd90b3f10a8) 按本地 [清单](../../manifests/SmilesGEN.json) 核验 15 项，许可见 [GPLv3](../../upstream/SmilesGEN/LICENSE)。上游快照不在此处重新分发。

## 适配范围

- 直接使用核验过的 `model/RNN.py` 的 EncoderRNN、DecoderRNN、RNNSmilesVAE 及 `model/GeneVAE.py` 的 GeneVAE。加载器只执行两份固定摘要的网络定义源码，临时提供其需要的数值 KL 函数。未运行作者数据加载、设备选择、训练入口、分子优化或模型读写代码。参数只按纯数值 NPZ 保存和回读，禁止 pickle。
- 沿用上游双向 GRU 编码、三层 GRU 解码、64 维双潜变量、随机分子先验和表达后验联合解码，以及处理后表达重构、差分潜变量复原对照的联合目标。适配训练侧构词、BOS 到下一符号 teacher forcing、屏蔽 padding、按元素平均 KL 和重构误差、梯度裁剪。对随机小样本验证了批量 teacher forcing 与原解码步一致。
- 用项目的 977 基因、两个细胞系和已有骨架划分替换作者的 LINCS 978 基因、单细胞系及行随机拆分。训练端使用逐条匹配对照而非全细胞系外部均值；标准化参数只在训练端联合观测与对照估计。推理的表达输入是允许的 `baseline + target`；剂量和时点是固定准入条件，不额外编码，不使用测试结构、药物名或药物 ID。可见目标本身属于本任务的公开提示，不是结构真值。
- 训练折 1,590 条、103 个母体、89 个骨架；验证折 363 条、23 个母体、21 个骨架。预训练使用去重后的训练母体 100 轮，联合训练 64 轮，批量 64，不使用外部预训练。使用验证集条件 token 负对数似然最小的检查点（分子先验均值为零、表达后验取均值），不从验证分子编码抽取潜向量。选择第 1 轮，NLL 1.149956，最终第 64 轮 NLL 2.833394，存在过拟合。验证集未知符号数 0。
- 推理不提供起始结构，先按每个查询的协议种子和标识派生采样随机数，标识不进入编码器。每条固定采样 128 次，首个 EOS 前为结果，192 步未终止记为失败，原始 token 另存。未做功能评分、筛选优化、重试或补抽；按最终采样顺序给前五个合法且不重复的母体标记名次。冻结 PDDGen 采用自带重排，故两者是同查询和同尝试上限的比较，不是相同实际打分调用数或相同训练算力的比较。
- 既有原计分器还要求同层错配对照：匹配查询保持背景、时间、剂量和随机数相同，仅替换目标。主臂 28×128，错配臂单列 28×128；二者不合并分母。28/28 条查询首步 logits 改变，740/3,584 个截到 EOS 的序列改变，说明条件参与计算，但不是目标表型达成或新分子有效的证据。独立评价器未校准，`conditional_gain` 保留空值。

## 复核与结果

实际环境为 Windows、Python 3.10.16、PyTorch 2.8.0、RDKit 2025.03.6、RTX 4070，训练约 119 秒，PyTorch 峰值预留显存 1,006 MiB。下列命令在项目根执行，`fit`、`predict` 和 `score` 拒绝覆盖，重训应使用干净的独立项目副本。现有结果可单独运行 `verify` 进行按固定权重回放，而不再计分和调参。

```powershell
$e=$env:CONDA_PREFIX  # activate the model environment first
$env:PATH="$e;$e\Library\bin;$env:PATH"
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
& "$e\python.exe" -B -m unittest discover -s tests -p test_smilesgen_reference.py -v
foreach ($stage in 'fit','predict','verify','score') {
    & "$e\python.exe" -B scripts\smilesgen_reference.py $stage
    if ($LASTEXITCODE -ne 0) { throw $stage }
}
```

每阶段独立进程。训练和推理启用 Python 文件审计钩子，限制项目数据和其他运行产物的读取；这不是系统级权限隔离。训练进程只读固定摘要的 train/validation/panel，推理进程只读公开视图、清单、配置与已锁定权重。仅在预测封存并重新回放后，计分进程才核对私有评价输入和 PDDGen 对照，逐行比对训练/验证成员摘要，并调用未经修改的 `pddgen.evaluation.evaluate` 和 `export`。结果与既有 PDDGen 计分模型部分逐项相符。

| 方法 | 合法/尝试 | 逐查询去重后合计 | 合法率 | 合法去重产率 | Top-5 填充率 | 入选骨架/查询 |
|---|---:|---:|---:|---:|---:|---:|
| SmilesGEN 适配版 | 44/3,584 | 44 | 1.228% | 1.228% | 31.429% | 1.0357 |
| PDDGen v1 冻结版 | 358/3,584 | 218 | 9.989% | 6.083% | 88.571% | 3.8571 |

SmilesGEN 主臂有 3,533 次无效、7 次未终止；25/28 个查询至少有一个合法结果。唯一率、新颖率在可计算查询上均为 100%，不是全部尝试或跨查询的全局比例。内部多样性仅有 14/28 个查询可计算，低于 80% 最低覆盖，按原规则留空。错配臂合法 49 项、逐查询去重后 48 项。结构结果不能替代功能测量。

运行目录：[摘要](../../../runs/baseline_smilesgen_v1/summary.json)、[原计分器输出](../../../runs/baseline_smilesgen_v1/evaluation/summary.json)、[计划](../../../runs/baseline_smilesgen_v1/plan.json)、[拟合回执](../../../runs/baseline_smilesgen_v1/fit.json)、[参数](../../../runs/baseline_smilesgen_v1/best.npz)、[训练日志](../../../runs/baseline_smilesgen_v1/epochs.jsonl)、[预测](../../../runs/baseline_smilesgen_v1/predictions.json)、[未丢弃的 token](../../../runs/baseline_smilesgen_v1/tokens.json)、[条件核对](../../../runs/baseline_smilesgen_v1/condition_check.json)、[回放回执](../../../runs/baseline_smilesgen_v1/replay.json)。这些本地运行产物不在 Git 中分发。
