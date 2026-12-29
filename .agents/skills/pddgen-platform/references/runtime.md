# 换服务器或切换任务时，先确认 Conda 和 Python

**同一角色不意味着相同的 Conda 根、环境名或解释器。** 人工登录显示 `(base)`，非交互 SSH 却可能找不到 `conda`、`python`，而 `python3` 指向系统解释器。这只能说明当前会话没有加载相应环境，不能断言服务器没有 Conda、已有依赖缺失或需要重装。

获准在兼容主机新建 `research` 环境时，可参考 [Linux x86_64 科研环境锁与验证步骤](../../../../configs/environments/research-linux-64/README.md)。版本锁只描述依赖，不指定服务器、安装前缀或执行权限。

## 先核对，再登记

1. 在实际计算主机核对授权连接、逻辑服务器 ID、Git 根、执行用户和数据映射。SSH 别名、IP、登录节点与计算节点不能相互替代。主机名只用来匹配配置，不是身份认证；遇同名克隆、重装或连接身份变化，先由维护者确认。不要采集原始机器码、密钥或整份环境变量。
2. 查该工程的 `configs/server.local.json`。这是私有本机配置，不能提交、打包、同步到别的服务器或复制到镜像。首次登记用[示例](../templates/server.example.json)的格式；普通独立检出只写本机一项。多台机器共用同一工作树时可按 ID 分项；不收集无关主机信息。模板是虚构占位，不是默认配置。
3. 若无记录，优先向维护者核实安装根或从已激活终端取得 `conda info --base`、`conda env list`。非交互会话用确认过的 `"$CONDA_ROOT/bin/conda" info --base` 和 `"$CONDA_ROOT/bin/conda" env list --json` 核对。只读检查获准路径，不遍历其他用户目录。无匹配时说明检查范围，不直接创建、克隆、升级或修改任何环境。

## 每个服务器条目的约定（Linux）

| 字段 | 如何填写 |
|---|---|
| `servers.<server_id>.hostname` | 本机 `socket.gethostname()` 的完整值。精确匹配，忽略大小写；不要以 IP 前缀或主机名片段模糊匹配。 |
| `conda_root` | 该机已确认的真实安装根绝对路径。由此定位 `bin/conda` 及可选的 `etc/profile.d/conda.sh`。 |
| `environments.<role>` | 按实际用途登记，例如 `research`、`plot` 或方法专属角色。没有映射就停止该任务；同一前缀可供多个已核准角色复用。 |
| `name` / `prefix` | 名称仅用于说明，按路径创建的环境可省略名称。**必须写环境真实绝对前缀**，不能用 `<安装根>/envs/<名称>` 猜，更不能只按名称激活。同名环境可能在不同盘。 |
| `state` | `planned` 代表候选，哪怕后来同名目录出现也不能自动使用。维护者核准并实测后才改成 `bound`。绑定不是当前依赖可用、训练或发布授权。 |

## 每次执行

从真实仓库根执行。`python3 -B -S` 只用于可信的标准库预检（可换成该机可信的 Python 3.10+ 绝对路径）；`-S` 会跳过 site 初始化，**不能用于判断科研包是否已安装**。

```bash
CHECK=.agents/skills/pddgen-platform/scripts/preflight.py
python3 -B -S "$CHECK"
python3 -B -S "$CHECK" --server node-a --runtime research
```

第二行命令中的 `node-a` 和 `research` 是示例，按实际授权的主机和任务替换。无参数模式只盘点；`bootstrap_python` 是预检解释器，`selected_runtime` 为空不表示已选中环境。无配置、未知主机或未创建环境时，仍可完成与科研环境无关的只读、文档和标准库检查。配置格式错误或身份冲突先排查。

指定 `--server` 和 `--runtime` 时，两者必须同时提供。主机或角色不符、环境仍在计划中、Conda 不可执行、前缀无 `conda-meta/history` 或缺少可执行 Python 均返回非零。**不可退回系统 Python、base、其他项目环境或另一台机器的配置。** 脚本不执行配置指向的程序，`paths_only` 仅说明静态路径检查通过。

确认可执行文件可信后，将 `CONDA_ROOT` 和 `ENV_PREFIX` 分别设为本次预检的 `runtime.conda_root` 和 `selected_runtime.prefix`，不要 `eval` 配置。非交互式 SSH 优先用绝对路径：

```bash
"$CONDA_ROOT/bin/conda" run --prefix "$ENV_PREFIX" "$ENV_PREFIX/bin/python" -I -B -c \
  'import os,sys; print(sys.executable, sys.prefix, sys.version); sys.exit(0 if os.path.samefile(sys.prefix,sys.argv[1]) else 1)' "$ENV_PREFIX"
```

需要激活钩子时用 `conda run --prefix`，或在**同一次**受信 Bash 会话中依次 `source "$CONDA_ROOT/etc/profile.d/conda.sh"`、`conda activate "$ENV_PREFIX"`、核对 `sys.prefix` 和执行任务。任一步失败即停，不能假定下次 SSH 命令会继承激活。无钩子依赖时可直接使用 `"$ENV_PREFIX/bin/python"`。核对实际解释器、版本、所需包导入及任务最小样例；GPU 任务另核对驱动和框架实际可用性。不要因某个包在默认解释器中不可见而给系统或 base 装包。

交接和实验记录区分**预检解释器、配置目标、实测环境**。私有记录写主机 ID、角色、前缀、解释器、版本、环境锁、核验时间与失败项；公开记录只保留脱敏角色与可复现版本。切换服务器、执行节点或任务后重新核对，不复用上次的激活状态。
