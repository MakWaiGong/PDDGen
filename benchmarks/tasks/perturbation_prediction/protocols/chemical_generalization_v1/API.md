# 化学响应｜离线交接与验证

[协议说明](README.md) · [数据端](../../../../../data_pipeline/scperturbench.py) · [契约](../../../../../src/pddgen/contracts/chemical_response.py) · [计分](../../../../../src/pddgen/evaluation/chemical_response.py) · [执行器](../../../../../evaluation/chemical_response.py) · [实物回归](../../../../../tests/test_chemical_response_data.py)

这是 T1 的 Python / JSON 扩展，不是网络接口。任务号仍为 `perturbation_prediction`。以下从项目根运行；未安装为包时设置 `PYTHONPATH=src`（PowerShell：`$env:PYTHONPATH="$pwd\src"`）。标准库能完成产品、原件和历史表校验。实测端用 NumPy、SciPy ≥ 1.13、AnnData、h5py、pandas；重建索引另需 RDKit，绘图需 Matplotlib。验证环境为 Python 3.12、NumPy 1.26.4、SciPy 1.13.1、AnnData 0.12.3、h5py 3.11、pandas 2.2.2、RDKit 2025.03.6、Matplotlib 3.9.2。

## 1. 数据保管端

```bash
export PYTHONPATH=src
python3 -B -S -m api verify data scperturbench_chemical_v1
python3 -B -S -m data_pipeline.scperturbench
python3 -B -S -m analysis.reference_checks.scperturbench
```

第一条校验登记收据与 36 份索引，第二条还核对四个压缩文件、行分区及键集合。第三条核对历史证据；如另有获准的五份化学原表，可追加 `--tables-dir DIR` 重新计算表间关系。不加载作者实现。

`data/raw/scperturbench/zenodo_14638780/` 存放四份原件。`data/processed/scperturbench_chemical_v1/` 存放闭合索引和收据，不重复存四份矩阵。每个数据集和折各有 `fit/`（训练、辅助和获准对照行号）、`public/`（处理、基因与请求元数据）、`private/`（实测和隔离对照行号）。可用 `python3 -B -m data_pipeline.scperturbench --build NEW_DIR --scratch PRIVATE_TEMP` 在新目录重建，不能覆盖原产品，不自行修改登记。

```python
from pathlib import Path
from pddgen.lab import Lab
from pddgen.contracts.chemical_response import PRODUCT
from data_pipeline.scperturbench import open_fold, queries

root = Path.cwd()
data = Lab(root).data
product, lock = data.resolve(PRODUCT), data.describe(PRODUCT)['sha256']
with open_fold(root, product, lock, 'sciplex3_A549', 1) as (public, metadata, control, read):
    requests = list(queries(public, seed=17))
    # 仅保管端按本折索引取匹配分区：read('train', condition_id)。
    # 将获准的训练切片、对照副本和请求分发到隔离环境，不传 read 或存储路径。
```

按折隔离，不把原件、其他折训练集、完整产品、实测、私有基因筛选或评价回调交给模型。`metadata` 覆盖训练和辅助条件，不代表两者可合训；选择角色需按本折 `fit` 清单。字段校验和摘要不代替操作系统权限、受控导出、模型审计或预算执行。

## 2. 模型只交表达预测

`query_id` 标识条件与划分，`split_seed` 为报告序号 1–3，`seed` 是模型种子。`protocol=t1.wei.chemical.review.1` 仅标识交接格式；算法和划分版本独立。`genes` 是完整有序轴；`members` 是发布身份，不是声称已去盐的母体；结构从同折授权条件元数据取得。请求摘要由 `validate_request(q)` 返回，使用有序键、紧凑 UTF-8 JSON；`control_sha256` 绑定形状和行主序小端 float64 内容。

```python
from pddgen.contracts.chemical_response import answer, validate_request
response = answer(q, 'mean', y_hat)  # y_hat 由方法产生，按 q['genes'] 排序
failure = dict(query_id=q['query_id'], seed=q['seed'], request_sha256=validate_request(q),
               status='unsupported', reason='no_cell_sampler')
```

每个 `(query_id, seed)` 只选一种返回。`mean` 是处理均值 `[G]`，`delta` 为相对所给对照的变化 `[G]`，`cells` 为预测细胞 `[N,G]`。失败状态 `oom/failed/unsupported/missing` 必须有原因、不得夹带值；均可附非负 `elapsed_ms`。不得上传现成分数、真值基因名单或其他字段。重复、外来、过期、错误轴宽和非有限值会拒收。模型未返回的键保留为 `missing`。

## 3. 锁定后独立计分

每份提交只覆盖一个数据集、折和种子。收件方把原始响应与已审信息封成下列 JSON 对象，记录文件字节 SHA-256 到独立账本，再由评价端读该锁；不能在评分时用待检文件临时计算值充当可信锁。

```python
from pddgen.contracts.chemical_response import METRIC_SHA256
submission = dict(method=method, run_id=run_id, budget_id=budget_id,
                  code_sha256=code_hash, model_sha256=model_hash, config_sha256=config_hash,
                  metric_sha256=METRIC_SHA256, product_sha256=lock,
                  split_sha256=public['split_sha256'], dataset=public['dataset'],
                  fold=public['split_seed'], seed=17, predictions=raw_answers)
```

```bash
python3 -B -m evaluation.chemical_response --predictions "$SUBMISSION" \
  --expected-sha256 "$INDEPENDENT_LOCK" --budget-id "$APPROVED_BUDGET" \
  --out "$NEW_PRIVATE_DIR" --scratch "$PRIVATE_TEMP"
```

执行器先校验预测锁、预算标签、产品、请求键与划分，再读私有行。结果目录必须不存在。`units.json` 为逐查询摘要，`summary.json` 为本折完整分母、有效数及估计，`receipt.json` 绑定模型、程序、环境、数据、划分、请求集、控制组、真值、指标与两个文件的摘要。摘要绑定声明，不证明模型声明真实。`official=false`。低层 `score(q, control, truth, pred, budget_id=...)` 和 `batch(requests, controls, truths, answers, budget_id=...)` 仅供可信侧调用；`truth` 只接受 `request_sha256` 与 `observed`。低层函数不代替正式收件锁。

## 4. 只从已核验结果制图

```bash
python3 -B -m analysis.visualization.tasks.perturbation_prediction.chemical_inputs --out NEW_HISTORY
python3 -B -m analysis.visualization.tasks.perturbation_prediction.chemical_panels NEW_HISTORY NEW_FIGURES
```

以上只画历史表 5a、5b 的准确性。项目结果先由保管人按收据逐件验摘要，并核对所有计划折和种子；再调用 `chemical_inputs.candidate(out, run_id, requests, by_method, resources=None, stress=None, strength=None)`。`by_method` 将各方法映射到完整、已验的逐查询结果，不能混用历史表和预测。跨方法必须同真值、同轴、同查询集、同预算。单药汇总须齐三个数据集；多种子须事先配平。合成测试显式标 `synthetic=True`。

- `resources`：相同硬件与四档规模，记录 `method,status,hardware,cells,minutes,cpu_gb`，失败保留空值。
- `stress`：`method,status,factor,level,mse,delta_pcc`，噪声与稀疏各六档；母集、干扰与训练种子另行锁定。
- `strength`：只含全部 A549 请求摘要到非负强度的映射，保管端计算，禁止向模型回传。缺附加输入的图标为 `no_frozen_input`，不补造实测。

## 5. 回归

```bash
python3 -B -m unittest discover -s tests -p 'test_chemical_response*.py'
PDDGEN_CHEMICAL_TEST_ROOT="$PWD" python3 -B -m unittest discover -s tests -p 'test_chemical_response_data.py'
```

第二条仅在有权限的科学环境执行。每折取首个条件的最多 16 行和两组互不重叠的训练对照，对照旧 T1 数值内核和独立 SciPy 公式。另测少量返回时的收据与分母，不把测试输入记录为模型结果。

## 6. 公开查询全量验收

保管端可调用 `evaluation.chemical_response.prepare(root, predictions, expected_sha256, budget_id)`。它只验原始文件锁、登记收据、计分协议、公开索引、请求和答案，返回提交、协议、产品位置、公开元数据及逐请求配对。不得把这个返回值整体交给方法端。成功行的基因宽度、矩阵维度和有限值在打开私有行索引之前检查；未返回项保留 `missing`。`evaluate` 复用同一收件路径，获准后才进入真值读取与计分。

在核准的 research 环境从仓库根执行[集成测试](../../../../../tests/integration/test_chemical_response_public.py)，将 `NEW_RUN_ID` 换成未使用的标识。只读产品收据和 12 份公开索引，不需要原始矩阵。只向新运行目录写入约 53 MiB；若名称已存在则停止。

```bash
PYTHONPATH=src MPLBACKEND=Agg PDDGEN_CHEMICAL_PUBLIC_RUN=NEW_RUN_ID python -B tests/integration/test_chemical_response_public.py -v
```

2026-12-31 实跑 `t1_public_20261231_02`，Python 3.11.18、NumPy 1.26.4、SciPy 1.15.3、Matplotlib 3.10.8。每个视图与折分别封存 `fixture_mean` 和 `fixture_cells`，种子 17。两类均验收 1,008 个单药键和 59 个组合键。另以末行宽度错误的文件验证整批拒收，未进入私有读取或产生评分目录。

| 阶段 | 已核实 | 证据边界 |
|---|---|---|
| 原发布请求收件 | `predictions/` 中 24 份模拟提交，`locks.json` 单列字节摘要；原基因轴和对照绑定不变 | 未运行待测模型，未以真实观测计分 |
| 模拟计分副本 | `synthetic/` 保留查询身份和数值，另绑定合成对照、观测、尺度及数据与划分摘要。均值 2 项、群体 6 项各覆盖 1,067 键 | 不得回填原请求或当作真实成绩；单药等权均值和 SEM 另算核对，组合不算跨集 SEM |
| 比较、绘图及导出 | `figures/perturbation_prediction/chemical_generalization_v1/synthetic/` 内 5 图均导出 PNG、SVG、CSV 和收据，核对 CSV、摘要和模拟水印 | 资源、干扰为模拟轨迹；每个方法的 336 个 A549 强度点来自合成矩阵，不代表作者原图 |

该批 `locks.json` 的 SHA-256 为 `671fe1f56fc592d47879ce4d6fad65fac2127f47970cbd24f57782456b3eade0`，`receipt.json` 为 `759be859c266aed8d7d36846cfd6d0bbce722f00374644aa87484ee3c807bd41`；已回读 24 份预测和收据列出的 28 个文件。首批 `_01` 因负例将矩阵维度错误当成宽度错误而停止，没有完整收据，不作通过证据。

下一步须经授权，由评价端核对上述锁账本，再用原始预测按第 3 节逐折评分，核实全部预期键、真值与对照绑定，按第 4 节从新收据重绘。方法标签和图中必须保留模拟标记；不得把此处的合成轨迹或观测并入该批。
