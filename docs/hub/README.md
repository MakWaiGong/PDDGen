# SDK 与 Hugging Face 资产交接

两个同名仓库以 `repo_type` 区分。仓库根目录分别映射到工程中的 `data/` 和 `weights/`。本地只需要一份工程，不要在这两个目录里嵌套 Git 克隆。

| 仓库 | 目录约定 | 资产登记来源 |
| --- | --- | --- |
| [Datasets](https://huggingface.co/datasets/MakWaiGong/PDDGen) | [数据首页](dataset/README.md) | [数据产品表](../../data_pipeline/registry.json) |
| [Models](https://huggingface.co/MakWaiGong/PDDGen) | [模型首页](model/README.md) | [权重索引](../../methods/weights.json) 与 [方法表](../../methods/registry.json) |

本版未登记任何公开载荷。现有四个产品都是本地产品，不能从公开仓库恢复。`configs/hub.json` 只定义仓库位置，不是发布许可。原始数据、划分和来源目录只在有可发布内容时建立，不为占位上传文件。

## 从只读查询开始

从仓库根运行。查询和校验只需 Python 3.10+ 标准库。只有 `download` 使用可选的 `huggingface_hub`，在自己的环境里按需安装 `python -m pip install 'huggingface_hub>=1,<2'`；下载时不要加 `-S`。无需登录即可读取这两个公开仓库。

```bash
python -B -S -m api check
python -B -S -m api status data sciplex_v1
python -B -S -m api weights
python -B -S -m api weights pddgen
```

```python
from pathlib import Path
import sys
root = Path.cwd().resolve()
sys.path.insert(0, str(root / 'src'))
from pddgen import lab

project = lab.Lab(root)
print(project.data.status('sciplex_v1'))
print(project.weights.list())           # 本机 (method, version) 对，沿用旧语义
print(project.weights.list('pddgen'))   # 索引中该方法的发布版本，不依赖本机是否有文件
```

`state` 为 `missing`（目录不存在）、`partial`（缺文件）或 `present`（声明的文件存在）。`integrity=unchecked` 提醒尚未验证载荷。`published` 只表示本地索引有符合规则的远程记录，不表示网络可达。`data.describe()` 的 `available` 和实验预览仍只看收据是否存在。

### 接口对照

| Python | CLI（`python -B -m api` 后接） | 行为 |
| --- | --- | --- |
| `data.describe(id)` | `data ID` | 读取产品登记和收据存在性 |
| `weights.describe(method, version)` | `weights METHOD VERSION` | 读取发布索引和本地清单存在性 |
| `data.status(id)` / `weights.status(method, version)` | `status data ID` / `status weights METHOD VERSION` | 仅本地检查；权重清单存在时先核对身份和已登记的清单摘要 |
| `data.verify(id)` / `weights.verify(method, version)` | `verify data ID` / `verify weights METHOD VERSION` | 检查全部声明文件及摘要，拒绝额外文件与符号链接 |
| `data.download(id)` / `weights.download(method, version)` | `download data ID` / `download weights METHOD VERSION` | 仅接受有发布记录的资产，返回产品目录或主权重路径 |
| `data.resolve(id)` / `weights.resolve(method, version)` | 使用 Python | 不联网；前者核对收据，后者核对主权重和批准状态，均不替代全量 `verify` |

`ID` 等是占位符。现在执行 `download data sciplex_v1` 会在网络请求前被拒绝，属于正确行为。没有权重索引的旧本地版本仍可使用；`verify` 的 `local_manifest` 只表示内部一致，`pinned_release` 才表示有独立的清单摘要。空白检出时看到 `missing` 和空版本列表也属正常。

## 如何登记将来的公开版本

先完成许可、隐私和独立评测边界审查。只分发允许公开的文件；公开子集必须另设产品 ID。不要将旧运行目录、模型检查点全集或任何私有评测文件作为发布包。以下字段是**示意**，占位符不是可用的发布记录。

1. [仓库配置](../../configs/hub.json) 分别指定 `datasets` 和 `models`。不可在配置中保存密钥。产品的 `files` 是相对产品根的文件名到 SHA-256 的映射；不含单列的 `receipt`。`sha256` 固定收据原始字节，不对 JSON 重排后再计算。
2. 在 `data_pipeline/registry.json` 的产品项添加 `remote`，字段如下。没有发布记录时完全省略 `remote`。发布版本不可覆盖既有产品内容。

```json
{"repository":"datasets","path":"processed/<product_id>","revision":"<完整 40 位 Hub 提交>"}
```

3. 权重在 `methods/weights.json` 按方法和版本登记。Hub `manifest.json` 包含 `method`、`version`、`status: approved`、`file`、`sha256` 和可选 `files`（仅附属文件）。先从独立验收记录取得清单摘要，不能信任下载后临时生成的摘要。

```json
{"<method_id>":{"<version_id>":{"repository":"models","path":"<method_id>/<version_id>","revision":"<完整 40 位 Hub 提交>","manifest_sha256":"<清单原始字节的 64 位 SHA-256>"}}}
```

4. 执行 `python -B -S -m api check` 确认索引结构。版本路径和登记 ID 必须一致，不能用 `main`、标签、短提交或任意下载地址。每段文件名用字母、数字开头，后续只用字母、数字、点、下划线、短横线。新增发布先在干净副本演练下载、断网复用与 `verify`，再评估是否推广。

## 下载失败时

- 只有显式下载会访问官方 Hub。客户端使用匿名读取，按固定提交逐文件取得清单内的内容，保留 Hugging Face 自己的缓存机制；安装目录内为独立普通文件，需预留暂存和缓存空间。
- 文件先在目标父目录下临时写入，校验通过后整目录发布。已经存在且校验通过的版本直接复用；不完整、损坏、未声明文件或路径冲突会中止，不自动覆盖或删除原件。请先核查版本和现有文件，在新目录中重试。
- `Hub download failed` 先查网络、代理和指定版本的访问权限。Windows 上若 `httpx` 报 `Invalid port: ':1]'`，检查当前终端 `NO_PROXY` 是否同时有 `::1` 与 `[::1]`；仅在该进程去掉重复的方括号形式。SDK 不更改系统代理。
- 离线回归：`python -B -S -m unittest discover -s tests -p 'test_platform*.py'`。合成测试不代表已经发布真实数据或模型。
