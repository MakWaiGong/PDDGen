# PDDGen · research 环境（Linux x86_64）

这是一个可复用的科研依赖组合，不是任何服务器的默认设置。使用 CPython 3.11、RDKit 2025.03.6、PyTorch 2.9.1（CUDA 12.8 构建）。适用于兼容的 Linux x86_64 主机；GPU 驱动由宿主管理。CPU 专用、其他架构或有独立依赖约束的方法请另行选型，不直接复用这份二进制锁。

- [conda.lock.txt](conda.lock.txt) 锁定 Python、pip 与基础库的 conda-forge 包、构建和 SHA-256。
- [requirements.txt](requirements.txt) 锁定该解释器上的 PyPI wheel 版本及 SHA-256，包括科学计算、绘图、表格、Hub 客户端和 CUDA 用户态依赖。
- 不包含项目源码、数据、模型权重、私有路径或访问凭据。从实际检出的仓库根运行平台；环境锁不代表所有第三方方法可运行或历史实验已复现。

## 在新机器上创建

先按[逐机环境规则](../../../.agents/skills/pddgen-platform/references/runtime.md)检查现有资产、许可与磁盘空间。只在获准后创建，使用支持 SHA-256 显式规格的 Conda。将 `CONDA_ROOT` 和 `ENV_PREFIX` 分别设为**本机**已核实的 Conda 安装根和获准的新环境绝对路径。安装会访问软件源，不下载研究数据。已存在的前缀须单独核验，不在原环境上覆盖安装。

```bash
(
  set -eu
  : "${CONDA_ROOT:?set the verified Conda root}" "${ENV_PREFIX:?set a new absolute prefix}"
  case "$CONDA_ROOT" in /*) ;; *) exit 2 ;; esac
  case "$ENV_PREFIX" in /*) ;; *) exit 2 ;; esac
  test ! -e "$ENV_PREFIX" && test ! -L "$ENV_PREFIX" || exit 2
  LOCK=configs/environments/research-linux-64
  "$CONDA_ROOT/bin/conda" create --copy --no-default-packages --prefix "$ENV_PREFIX" --file "$LOCK/conda.lock.txt"
  "$ENV_PREFIX/bin/python" -I -B -m pip install --only-binary=:all: --require-hashes -r "$LOCK/requirements.txt"
  "$ENV_PREFIX/bin/python" -I -B -m pip check
)
```

## 验收与绑定

以下命令不训练模型，不安装包，不需要真实数据。科研依赖探测不能加 `-S`。如需 GPU，除检查版本还要在获准设备上运行实际张量操作；没有 GPU 不等于 CPU 评测不可用。

```bash
"$CONDA_ROOT/bin/conda" run --prefix "$ENV_PREFIX" "$ENV_PREFIX/bin/python" -I -B -c \
  'import os,sys,torch,numpy,scipy,pandas,h5py,sklearn,matplotlib,anndata; from rdkit import rdBase; print(sys.executable,sys.prefix,rdBase.rdkitVersion,torch.__version__,torch.version.cuda,torch.cuda.is_available()); sys.exit(0 if os.path.samefile(sys.prefix,sys.argv[1]) else 1)' "$ENV_PREFIX"
"$ENV_PREFIX/bin/python" -B -S -m api check
"$ENV_PREFIX/bin/python" -B -m unittest discover -s tests -p 'test_platform*.py'
```

核对任务依赖、实际输出与退出码后，才把该主机的私有 `research` 记录从 `planned` 改成 `bound`，并执行 `preflight.py --server <本机ID> --runtime research`。每次换机要重新核验，不复制其他机器的本地配置。新增依赖时在独立环境重新解算、校验和回归，不把项目目录或机器专有包地址直接导出到公开锁文件。
