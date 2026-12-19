# SmilesGEN / L1000 fold0 HuH-7 sign-164 adaptation v1

这是对现有单个肝癌汇总提示的离线结构质量诊断，不是患者级验证、不评价药敏或活性。复用 [已核查的双 VAE 核心](../smilesgen_ref/core.py) 和 [上游固定版本清单](../../manifests/SmilesGEN.json)（[GPLv3](../../upstream/SmilesGEN/LICENSE)），不加载 sci-Plex 检查点、PDDGen 权重或作者权重。只读原输入，不执行外部脚本。

## 输入和模型边界

- 原整药折 0：训练 46,820 条、4,965 药；验证 15,642 条、1,655 药。药物标识互斥，可识别的规范化母体无训练/验证交叠。原结构训练样本全部保留；按原化学规则有 38 个训练结构和 12 个验证结构未解析，故新颖率参照的是 4,927 个可识别训练母体，不是全部化学空间。
- 只提取原汇总提示对应的 164 位点。训练与验证各自按 `对照 + sign(处理后 − 对照)` 构造双 VAE 的表达输入，差值为零则保留零。提示的 107 个负号和 57 个正号不进训练或选模。推理时只使用原公开 HuH-7 背景在这 164 位点的投影及已给定的单位符号。背景已从 26 条训练记录的 7 个不同对照重新核对。除校验字节摘要外，没有用折 0 测试表达；不取未提示位点的数值、不输入筛选库或任何测试药敏。Python 审计钩子按进程阶段限制项目文件读取，不等同于系统权限隔离。
- 对照与输入共用训练侧坐标标准化，词典仅取训练结构，验证集独立药物序列合计 4 个未知符号位置；未丢弃验证记录。8 轮训练结构预热，6 轮联合训练，按条件 token NLL 最小的验证轮次选模：第 1 轮 1.059350，第 6 轮 1.902845，后期有过拟合。训练 189.015 秒，PyTorch 预留峰值 1,078 MiB，未触及时间上限。
- 区别于 PDDGen 的全 978 维连续表达训练和内部评分重排，也不是作者原版。双 VAE 输入面板和监督形式已针对这份公开提示做适配；不进行额外搜索或评分，按采样顺序取前五个不同的合法母体。只对齐提示、种子、原化学计分规则和尝试上限，不宣称相同信息及计算预算。

## 复现

Windows 环境 Python 3.10.16 / PyTorch 2.8.0 / RDKit 2025.03.6 / RTX 4070。以仓库根目录为工作目录，需已有经过核验的数据及上游源码。完整复跑需干净的独立工作副本；旧运行不可覆盖。已有结果可单独执行 `verify` 重新回放。

```powershell
$e=$env:CONDA_PREFIX  # activate the model environment first
$env:PATH="$e;$e\Library\bin;$env:PATH"
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
& "$e\python.exe" -B -m unittest discover -s tests -p test_smilesgen_hcc_reference.py -v
foreach ($stage in 'prepare','fit','predict','verify','score') {
    & "$e\python.exe" -B scripts\smilesgen_hcc_reference.py $stage
    if ($LASTEXITCODE -ne 0) {throw $stage}
}
```

## 已封存结果

原计分器 `StructuralLedger` 的训练母体登记由折 0 训练数据独立重建，未读取私有药敏文件。五个种子各尝试 128 次，保留无效和未终止，绝不追加抽样。逐种子合法数 14、16、21、18、17，合计 86/640（13.4375%），另有 554 个无效、0 个未终止。逐种子去重后合计 86，跨种子全局去重后为 85，不能把前者当全局不同结构数。逐种子唯一率、新颖率和 Top-5 填充率均 100%，内部多样性均值 0.903899，入选骨架均值 3。本例无独立生物学测量，未提示模块余弦缺测。

首次条件诊断因异后端 GRU 数值差异中止，未封存结果。改用相同后端的零 dropout 解码 GRU 求导并恢复状态，未改模型、种子、尝试或选模规则。五个种子的首步 logits 均逐位匹配，目标到首步 logit 差的局部梯度有 164 个非零分量。该检查仅证明输入参与计算，不证明生成物满足目标。独立进程回放预测、原始 token 和条件诊断摘要一致，另以逐条 token 解码和重新规范化核对 640 条账目。

本地运行证据：[数据摘要](../../../runs/baseline_smilesgen_hcc_v1/fold.json)、[固定计划](../../../runs/baseline_smilesgen_hcc_v1/plan.json)、[日志](../../../runs/baseline_smilesgen_hcc_v1/epochs.jsonl)、[参数](../../../runs/baseline_smilesgen_hcc_v1/best.npz)、[拟合回执](../../../runs/baseline_smilesgen_hcc_v1/fit.json)、[预测锁](../../../runs/baseline_smilesgen_hcc_v1/locked.json)、[回放回执](../../../runs/baseline_smilesgen_hcc_v1/replay.json)、[原计分摘要](../../../runs/baseline_smilesgen_hcc_v1/summary.json)。
