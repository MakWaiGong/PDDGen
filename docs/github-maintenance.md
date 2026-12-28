# PDDGen 的 GitHub 维护流程

[返回 GitHub 首页](../.github/README.md) · [开发边界](../CONTRIBUTING.md) · [平台接口](../PLATFORM.md)

## 1. 先确认维护的是哪份代码

GitHub 分支、服务器工作树和个人镜像是三个不同状态。`git rev-parse HEAD` 只标识已提交版本，不包含本地修改。先在准备操作的副本执行：

```bash
git status --short --branch --untracked-files=all
git rev-parse HEAD
git diff --stat
git diff --cached --stat
git ls-remote --symref origin HEAD 'refs/heads/*'
```

**有未提交改动就先停。** 将改动分为既有个人文件、本次源码、实验资产三类。不要在有实验输出的目录直接切换分支、拉取覆盖或批量清理。若服务器仅有旧提交和新工作树，先核对相对路径与摘要，在独立副本还原正确基线；不要从旧提交整树发布。

## 2. 建立可审查的分支

常规维护从已核实的目标分支开始。第一次取得源码时，以下命令会访问 GitHub；已有干净克隆可从 `git fetch` 开始。

```bash
git clone https://github.com/MakWaiGong/PDDGen.git
cd PDDGen
git fetch origin
git switch -c docs/platform-guide origin/main
git rev-list --left-right --count origin/main...HEAD
```

`main` 用于已审查版本；`iteration/` 保留实验迭代，`docs/`、`fix/`、`refactor/` 分别用于文档、修复和工程调整。这是协作约定，不代表已经启用仓库分支保护。

如果改动依赖尚未合并的迭代，以上示例的 `origin/main` 要换成实际依赖分支，并在 PR 中选择对应的基线。先审前置迭代，再审平台变更，最后审维护文档。不能让一个“只改文档”的 PR 实际带入未经审查的实验代码。

## 3. 核对哪些内容可以入库

| 内容 | 处理方式 |
| --- | --- |
| 方法、任务、适配器、配置、测试和文档 | 按功能分组，逐路径检查。新方法不要按每轮实验另建源码副本。 |
| 来源清单、划分规范、历史映射 | 仅提交已获准的元数据和摘要。修改前先查 [迁移清单](../history/migration.json)。 |
| 原始数据、真实逐例文件、权重、运行结果、第三方源码副本 | 留在对应资产目录。PR 只描述验证范围、版本和可公开的汇总。 |
| 连接信息、环境文件、访问密钥、私有目录 | 不写入代码、日志、PR 或截图。`.gitignore` 不会自动取消已跟踪文件。 |

例：只修订已有的维护文档时，明确点名需要暂存的文件。未准备提交时可以只看 `git diff`。

```bash
git diff -- .github/README.md docs/github-maintenance.md
git add -- .github/README.md docs/github-maintenance.md
git diff --cached --name-status
git diff --cached --check
git diff --cached
git ls-files --cached --ignored --exclude-per-directory=.gitignore
```

最后一条正常应无输出。它只能发现与仓库忽略规则冲突的路径，不能判断文件是否含有隐私信息。即使检查通过，仍要逐项人工审阅。不要在混合工作区使用 `git add .` 或强制添加被忽略的文件。

## 4. 在无数据环境复核

在包含平台入口的仓库根执行，下列步骤不加载模型或私有数据：

```bash
python3 -B -S -m api check
python3 -B -S -m api preview r4
python3 -B -S -m unittest discover -s tests -p 'test_platform*.py' -v
python3 -B -S scripts/evaluate.py --task phenotype_retrieval --demo
```

[离线检查配置](../.github/workflows/offline.yml) 使用 GitHub 托管的 Ubuntu 环境，仅申请源码读取权限。配置进入相应分支且仓库允许 Actions 后，PR 和 `main` 推送会触发检查。检出源码需要网络；仓库测试本身不下载数据或安装依赖。**本地通过不代表 GitHub 已执行。**

涉及共享接口时，在已有科研环境额外执行 `python3 -B -m unittest discover -s tests`。只有具备授权历史资产的副本才运行 `python3 -B -m api history` 和 `python3 -B -m api replay-r3`。分别报告通过、跳过和失败；缺少资产不得写成复现成功。

## 5. 提交、PR 和合并

1. 确认暂存区只含本次改动后，由有权限的维护者分别提交。先用 `git diff --stat origin/main...HEAD` 和 `git log --oneline origin/main..HEAD` 复核全部提交；若目标不是 `main`，两处都换成实际目标。
2. 经授权后仅发布自己的工作分支，例如 `git push -u origin docs/platform-guide`。不要直接覆盖共享分支。GitHub 上选择正确的 **base** 和 **compare**，按 [PR 模板](../.github/PULL_REQUEST_TEMPLATE.md) 填写结果。
3. 在 **Files changed** 检查是否夹带上游源码、结果文件或无关历史。在 **Checks** 确认实际运行及其结论。未触发、待审批、跳过和通过是不同状态。
4. 合并后记录合并提交号。使用全新目录从目标分支克隆，核对 HEAD 后重做第 4 节，确认 GitHub 首页相对链接有效，再通知服务器维护者。不要把更新 GitHub 当成已经同步运行服务器。

## 6. 首页、版本和回退

- [GitHub 的 README 选择顺序](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes) 是 `.github/`、根目录、`docs/`。本项目更新 [GitHub 首页](../.github/README.md)，保留旧运行绑定的 [历史 README](../README.md)。链接相对于所在文件编写。Python 包展示的说明仍由 [包配置](../pyproject.toml) 指定。
- 若文档检查报告历史摘要变化，先查编码、换行和是否误改旧文件。不要直接替换测试中的固定摘要。新协议需另设版本并保留旧证据。
- 需要撤销已合并更改时，在 GitHub 上创建 Revert PR 或在独立修复分支上针对已确认的提交执行 `git revert`。合并提交需先确认主线父提交。重新验收后再合并；不强推、不移动旧标签。未提交的服务器工作树须另用该次部署的备份和回退清单，GitHub Revert 不会还原它。
