# 独立评测操作手册

[项目首页](../.github/README.md) · [任务与主指标](../benchmarks/README.md) · [各任务的字段、公式与冻结规则](../docs/offline_evaluation.md) · [平台与 SDK](../PLATFORM.md)

**已有标准预测就可以复算，不必安装提交方的模型、恢复权重或重跑训练。** 还需要同一协议的真值和必要的独立验收文件；只有预测或论文汇总表不能计算正式成绩。先用[合成演练](#用自己的预测替换示例)检查交接，再按[真实提交](#复算真实提交)或 [R4 开发实验](#运行与核验-r4)选择入口。

## 谁能看到什么

| 角色 | 可以做什么 | 不能替代什么 |
|---|---|---|
| 数据与评测负责人 | 预先确定参考总体、划分、字段、预算、主要终点和分组，生成公开输入与绑定值，分开保管私有记录 | 不能等看到输出后更换测试集、分母或排除规则 |
| 方法开发者 | 用获准的训练和验证数据选模；对公开查询推断，适配并提交原始输出、失败和成本记录 | 验证损失、内部诊断和上游程序自报成绩不能充当平台正式结果 |
| 实验负责人 | 确定候选和对照、配平输入和预算，封存两边的预测，独立记录版本与收据 | 不能把未锁定的后补结果混进原运行 |
| 独立评测方 | 检查收据与绑定，读取私有真值和验收记录，调用公共计分器，导出可追溯结果 | 不加载待评模型，不代为补预测、另用模型重排候选或修复失败样本 |
| 分析人员 | 受权后读取汇总或明细，核对覆盖、比较和出图 | 不改计分结果，不用代理预测代替真实测量 |

这里的分工需要通过实际的文件权限、执行环境和交接记录落实。命令行不会自动创建隔离环境，也不会凭一个摘要鉴定实验真实性。即使同一人承担多个角色，也要在接触留出真值前固定预测，并留下可复核记录。

### 当前入口如何选择

| 使用场景 | 现有入口 | 作用 |
|---|---|---|
| 查登记、看依赖 | `python3 -B -S -m api tasks`、`python3 -B -S -m api preview r4` | 仅查询和预检，不代为训练或打分 |
| 标准 JSON 或合成样例 | [scripts/evaluate.py](../scripts/evaluate.py) | 从源码副本调用公共评测 CLI；普通文件回放不自动验证某个特定实验的预测锁 |
| 已在评测进程中准备好输入对象 | [pddgen.evaluation](../src/pddgen/evaluation/__init__.py) 的 `evaluate()`、`export()` | 前者返回汇总与逐例记录，后者另写新目录 |
| R4 阶段交接、R3 历史复算 | [ranking.py](ranking.py) · [replay.py](replay.py) · [sciplex.py](sciplex.py) | 顶层执行器负责核对指定实验的锁、数据视图与对照，再调用同一内核 |

`evaluation/` 是平台独立评测的维护入口。[现有内核](../src/pddgen/evaluation/engine.py)虽位于 `src/pddgen/`，但并不专属于某个方法。不要在每个方法下另写一份正式计分器，也不要把规划中的 `evaluation.api` 当作当前可导入的模块。

## 用自己的预测替换示例

这个 T2 演练只用 Python 3.10+ 标准库。请在仓库根目录、同一个 Bash 会话中依次执行。整个过程用合成数据模拟不同角色，临时目录由 `mktemp` 创建，和既有运行分开。下列候选、查询和分数都只适用于合成模板。

### 第一步：评测方建立模板并交付绑定值

```bash
WORK=$(mktemp -d) || exit 1
printf '演练目录：%s\n' "$WORK"
python3 -B -S scripts/evaluate.py --task phenotype_retrieval --write-example "$WORK/inputs"
python3 -B -S scripts/evaluate.py --task phenotype_retrieval --bindings \
  --protocol "$WORK/inputs/protocol.json" --truth "$WORK/inputs/truth.json" \
  > "$WORK/bindings.json"
```

`--write-example` 生成的是**完整的人工样例**，不是可直接交给模型的真实数据包。真实实验的模型侧只拿允许的公开查询、候选、必要的协议参数及四个不透明绑定值：`protocol_sha256`、`split_ids_sha256`、`training_corpus_sha256`、`panel_sha256`。不要发送整个输入目录。`query_id` 只用于交接关联，不作模型特征。

### 第二步：方法侧把候选分数转换成提交文件

本例公开信息为查询 `one`、`two`，种子 `17`，候选 ID 为 `a` 到 `d`。下面用固定的四个分数代替模型输出；脚本只读绑定值，不打开真值和对照。真实适配器应从公开视图取得 ID 和种子，从模型运行取得分值及模型摘要。

```bash
python3 -B -S - "$WORK" <<'PY'
import hashlib, json, sys
from pathlib import Path

work = Path(sys.argv[1])
tokens = json.loads((work / 'bindings.json').read_text(encoding='utf-8'))
scores = {'a': 3, 'b': 1, 'c': 4, 'd': 2}
submission = {
    **tokens,
    'task': 'phenotype_retrieval', 'run_id': 'demo-adapter-01', 'method': 'toy-ranking',
    'model_sha256': hashlib.sha256(b'toy-ranking-v1').hexdigest(),  # 仅用于无模型演练
    'rows': [dict(query_id=q, seed=17, status='ok', scores=scores) for q in ('one', 'two')],
}
with (work / 'submission.json').open('x', encoding='utf-8') as f:
    json.dump(submission, f, ensure_ascii=False, allow_nan=False)
PY
```

T2 要交整个固定库的分数，或严格按协议排除后的完整合格库分数。不能只交前 K 名。真实实验还需由实验负责人在此时锁定文件、运行 ID、代码、模型、数据和配置版本；本例没有建立真实实验收据。

### 第三步：评测方独立计分

```bash
python3 -B -S scripts/evaluate.py --task phenotype_retrieval \
  --protocol "$WORK/inputs/protocol.json" --truth "$WORK/inputs/truth.json" \
  --predictions "$WORK/submission.json" --reference "$WORK/inputs/reference.json" \
  --out "$WORK/review"
```

此处特意使用新提交的 `submission.json`，而不是样例自带的 `predictions.json`。按模板的降序规则，前两名变为 `c、a`，对应的合成余弦为 0 和 1，平均值应为 **0.5**。如果仍得到首页示例中的 1.0，先核对 `--predictions` 和报告中的 `run_id`。

### 第四步：用 Python 核对 CLI 与内核结果

以下代码只在评测端运行。它检查本次导出的三个文件是否与清单一致，再用同一输入在内存中复算，比较完整汇总及逐例记录。清单一致只说明文件彼此匹配，不等于已经取得独立的正式签收。

```bash
python3 -B -S - "$WORK" <<'PY'
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / 'src'))
from pddgen.evaluation import evaluate
from pddgen.evaluation.cli import load

work = Path(sys.argv[1])
src, out = work / 'inputs', work / 'review'
hashes = load(out / 'sha256.json')
assert set(hashes) == {'summary.json', 'metrics.csv', 'queries.jsonl'}
for name, expected in hashes.items():
    assert hashlib.sha256((out / name).read_bytes()).hexdigest() == expected, name
report, rows = evaluate(load(src / 'protocol.json'), load(src / 'truth.json'),
                        load(work / 'submission.json'), reference=load(src / 'reference.json'))
assert report == load(out / 'summary.json')
assert rows == [json.loads(s) for s in (out / 'queries.jsonl').read_text(encoding='utf-8').splitlines()]
for name, result in report['results'].items():
    for group in result['strata']:
        m = group['metrics'][report['primary_metric']]
        print(name, m['estimate'], m['coverage'], m['interval'])
PY
```

预期 `model`、`reference`、`model_minus_reference` 的估计值依次为 `0.5`、`0.0`、`0.5`，覆盖率均为 `1.0`，区间均为 `None`。若只使用 Python，`from pddgen.evaluation import export` 后可用 `export(work / 'python-review', report, rows)` 写出结果，已有目录不会被覆盖。

## 复算真实提交

### 先按任务确认提交内容

从[任务目录](../benchmarks/README.md#任务目录)选择英文键。用 `--write-example` 查看该任务的 JSON 结构，不沿用合成示例的预算、阈值、身份、摘要或真值。真实输入必须来自已批准的相同版本。各字段的严格定义以[离线评测规范](../docs/offline_evaluation.md)为准。

| 任务 | 方法每个成功单元提交什么 | 评测端另备 `--assessments` |
|---|---|---|
| T1 `perturbation_prediction` | [专用化学响应接口](../benchmarks/tasks/perturbation_prediction/protocols/chemical_generalization_v1/API.md)：`mean`、`delta` 或 `cells`；通用 `response` 仅供向量兼容 | 否；观测只由评价端读取 |
| T2 `phenotype_retrieval` | `scores`，固定候选库的完整打分 | 否；独立响应及排除关系在真值文件 |
| T3 `conditional_generation` | `attempts`，配对时另交 `mismatch_id` 和等预算 `permuted_attempts` | 是；独立结构验收、代理响应与适用域 |
| T4 `disease_screening` | `scores`，固定候选库的完整打分 | 否；独立药敏和分层记录在真值文件 |
| T5 `disease_generation` | `attempts`，保留生成顺序、评分调用数与入选排名 | 是；留出模块响应、风险与可用实测记录 |
| T6 `population_search` | `attempts`，成功项带 `prediction`；运行级绑定起始池和预测器 | 是；预测命中与独立实测命中分开 |

**分子生成质量目前只建档，不能用作 `--task`。** [该任务](../benchmarks/tasks/molecular_generation_quality/README.md)比较整批生成分子与冻结参考分布。现有按查询计分的 `query_fcd` 不能直接冒充全数据集 FCD，也不能把 T3 的提示增量当作无条件生成质量。

### 核对文件、状态和收据

1. **评测前**：锁定任务、输入轨、协议版本、划分、种子、独立分组、参考库、预算及对照。由评测方用 `--bindings` 对最终协议和真值生成绑定值。`protocol.json` 是本次评测协议，不是[未冻结的项目草案](../configs/protocol.v0.json)。
2. **预测后**：封存 `predictions.json`，可选的 `reference.json` 用相同格式、不同 `run_id`。每个 `(query_id, seed)` 最多一行；失败用 `failed`、`timeout` 或 `abstain`，可附 `failure_code`。漏交计入分母。生成与搜索的尝试要保留失败、重复、无效和调用成本，不得只交成功项。
3. **交接时**：评测方先核对独立记录的预测锁和版本，再按任务取得自己的 `truth.json` 与必要的 `assessments.json`。对照须使用可比的可见字段、预训练条件、预算与评测单元，另核对任务特有约束。未测不填零，也不按阴性处理。
4. **选择证据等级**：`demo` 只验证接口；`development` 是开发评估；`frozen` 还需要完整冻结块、运行元数据和独立签收的输入组合摘要。不能仅修改 `status` 升级结果。详见[划分与冻结](../docs/offline_evaluation.md#划分与冻结)。

已签收的 **T2 配对回放模板**如下。只在评测端使用，先设置 `BUNDLE`（已核验输入目录）、`OUT`（不存在的新私有目录）、`INPUT_SHA256`（从独立签收记录取得）。变量未设置时命令会停止。此模板不适用于没有相应真实文件或收据的源码副本。

```bash
python3 -B -S scripts/evaluate.py --task phenotype_retrieval \
  --protocol "${BUNDLE:?}/protocol.json" --truth "$BUNDLE/truth.json" \
  --predictions "$BUNDLE/predictions.json" --reference "$BUNDLE/reference.json" \
  --expected-input-sha256 "${INPUT_SHA256:?}" --out "${OUT:?}"
```

没有对照时去掉 `--reference`，结果中也没有配对差值。T3、T5、T6 必须另传 `--assessments`，其他三个任务不要传，参见[带独立验收文件的 T6 示例](../docs/offline_evaluation.md#直接运行)。输入组合有任何变化都要重新独立签收。若使用 RDKit 或 NumPy 等科学依赖，在经核验的环境运行并去掉 `-S`，否则 Python 不会加载常规安装的第三方包。

| 容易混淆的摘要 | 绑定对象 | 使用方式 |
|---|---|---|
| `--bindings` 的四个值 | 协议、划分记录、训练清单和有序面板 | 预测前交给方法侧，随提交原样返回，不能事后换签 |
| `--expected-input-sha256` | 规范化输入对象的组合摘要，包含本次实际使用的对照和验收文件 | 冻结回放的信任依据；Python 参数为 `expected_input_sha256`，不是某一个文件的散列 |
| R4 的 `--expected` | 上一阶段锁，或 `verify-run` 所需的运行清单摘要 | 必须取自对应阶段独立保存的记录，不能与前两类互换 |
| 导出目录的 `sha256.json` | 三份输出文件的字节摘要 | 排查导出中断或文件变化，不是输入签收凭据 |

## 运行与核验 R4

R4 是响应向量和检索的开发实验，不属于现行 T1 化学条件泛化，比较 `rank` 与 `control`、Ridge。**已有标准预测只需按上节复算。** 只有确实需要从训练开始、已获授权且拥有对应资产时，才使用本节的训练和预测命令。

### 先做只读预检

```bash
python3 -B -S -m api preview r4
python3 -B -S -m experiments.ranking_studies --help
```

核对 [R4 配置](../configs/experiments/ranking_r4.json)和预检列出的依赖。收据缺失就停止。若收据已齐备，再核对实际文件，按返回的 `scope` 确认每条命令检查了哪些内容：

```bash
python3 -B -S -m api verify data sciplex_v1
python3 -B -S -m api verify data sciplex_views_v2
python3 -B -S -m api verify-run response_sciplex_r1
python3 -B -S -m api verify-run sciplex_v2
```

`receipt_only` 只核对收据本身。开始训练前还要确认 R1 的 `warmup.pt`、[开发视图读取器](../data_pipeline/sciplex.py)需要的归档索引 `reports/run_index.json`、[科研环境依赖](../pyproject.toml)、配置要求的库版本和可用计算资源。不要等训练结束才发现预测或计分所需的旧资产缺失。

### 分阶段执行，不要整段串跑

下表是[实验驱动](../experiments/ranking_studies/driver.py)的调用模板。各阶段在仓库根使用同一个新运行标识 `RUN_ID`，例如 `r4-study-01`，首次使用前确认 `runs/` 下没有同名目录。锁值由上一阶段输出后单独保存，下一阶段核对后再设置对应变量。预测与计分共用同一运行目录，不复用其他实验的锁。

| 阶段 | 命令模板（Bash） | 交给下一步 |
|---|---|---|
| 训练端 | `python3 -B -m experiments.ranking_studies fit --out "runs/${RUN_ID:?}" --device cpu` | 保存 `fit lock`，对应运行根下的 `locked.json` |
| 预测端 | `python3 -B -m experiments.ranking_studies predict --out "runs/${RUN_ID:?}" --device cpu --expected "${FIT_LOCK:?}"` | 只用公开查询产生两任务两臂预测，保存 `prediction lock` |
| 评测端 | `python3 -B -m experiments.ranking_studies score --out "runs/${RUN_ID:?}" --expected "${PREDICTION_LOCK:?}"` | 核对全部预测后读取私有记录，保存 `score receipt` 和 `run manifest` 两个不同的值 |
| 复核端 | `python3 -B -S -m api verify-run "${RUN_ID:?}" --expected "${MANIFEST_SHA256:?}"` | 使用上一步的 `run manifest` 摘要，核对运行清单及声明文件，不是重新打分 |

`scores/summary.json` 是实验级比较索引。具体结果在 `scores/<任务标识>/control/` 和 `scores/<任务标识>/ridge/`，分别代表 `rank` 对两个对照。R4 检查上游模型文件与阶段记录的一致性，不等于在计分阶段加载模型推断。任一阶段中断时保留当前目录排查，不删除旧锁或用现场重算值绕过检查。

## 检查结果与排错

先看 `summary.json` 中的 `protocol.status`、`evidence`、`primary_metric`、`input_sha256` 和 `framework_sha256`。再按 `results → 比较项 → strata → metrics → 指标名` 读取每个队列的结果。`metrics.csv` 适合制作汇总表；`queries.jsonl` 是私有逐例明细，只在获授权的环境排查原因。最后核对 `sha256.json`，出图另存，不覆盖这四个文件。

| 现象 | 如何判断和处理 |
|---|---|
| `score IDs do not match the fixed library` | 对照公开候选清单检查漏项、多项、重复映射或擅自截断的前 K 名；不要补零凑齐 |
| `duplicate query and seed` 或 `unknown query or seed` | 检查批次拼接、查询版本、种子集合。不要静默保留最后一行 |
| 绑定不符、`trusted input digest mismatch` | 停止计分，找回原协议、划分、预测、对照、验收版本和外部收据，不修改摘要迁就文件 |
| 输出目录已存在或缺少最终清单 | 保留旧目录，确认上次执行状态，换一个新目录重做获准的阶段 |
| `estimate=null` | 查看 `coverage`、`eligible_units`、`total_units`、`query_seed_reasons` 和 `attempt_failures`；`observed_only` 仅描述可评子集 |
| 有点估计但 `interval=null` | 仅覆盖达标且至少有 10 个有效独立组的主指标才计算区间。增加同一对象的种子数不增加独立组数 |
| 对照差值不等于两个总体均值之差 | 只在两边都有效的查询和种子上先求差，再按查询、独立组汇总；代价和误差越低越好。区间含零时不据此确认优势 |

## 新增任务与版本兼容

**以下是新增实现的目标分工，不是已经迁移完成的目录。** 先在 [benchmarks/tasks](../benchmarks/README.md#如何维护任务档案) 定义独立科学问题，再决定是否新增计分逻辑。仅增加方法时只适配提交；仅新增论文时补充来源和协议映射。不要按论文或模型名称复制计分器。

| 规划位置 | 唯一职责 |
|---|---|
| `evaluation/api/`、`evaluation/engine/` | 统一文件或对象入口，校验交接，选择计分器，组织复算 |
| `evaluation/tasks/<任务标识>/` | 该任务的资格、分母、特殊输入、计分方向与主指标选择；简单任务不必建立空的多层目录 |
| `evaluation/metrics/`、`validators/`、`aggregation/`、`reporting/` | 复用指标、通用校验、分组统计和导出；不能依赖具体模型或训练框架 |
| `methods/<方法标识>/` | 方法自己的训练、推断、诊断与提交适配，不维护第二套正式评分标准 |

迁移前保留[旧路径与源文件摘要](../history/paths.tsv)。当前框架指纹只扫描内核同层的 Python 文件，新增嵌套模块需要让新版指纹覆盖实际执行的源码，并检查打包、导入和阶段锁。保留旧版回放路径，不用新版摘要替换旧证据。

接入验收至少包括：登记键与计分器一致、合成正反例、缺测与错误绑定、同一预测经 CLI 和 Python 计分一致，以及在不导入具体模型和训练依赖时可独立复算。涉及历史路径时，还需在有对应资产的独立副本核对历史回放。通过后再更新任务页的运行状态与第 11 节，不能只改登记表。
