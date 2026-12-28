---
pretty_name: PDDGen Data
tags:
  - pddgen
  - research-data
---

# PDDGen · 数据仓库

[工程与 SDK](https://github.com/MakWaiGong/PDDGen) · [数据产品登记表](https://github.com/MakWaiGong/PDDGen/blob/main/data_pipeline/registry.json) · [模型仓库](https://huggingface.co/MakWaiGong/PDDGen)

**发布状态：目前仅有仓库说明，尚无可下载的数据产品。** 代码仓库中的数据名称是平台登记记录，不是本仓库的发布清单。

PDDGen 研究细胞状态变化与小分子干预之间的关系。这里用于分发可公开、可追溯的数据产品，优先适配 PDDGen SDK。数据处理代码、任务定义和独立计分程序由 GitHub 工程维护。

## 怎样定位一份数据

使用 **产品 ID**，不要用下载站点、实验轮次或某台服务器上的绝对路径查找数据。一个产品可以依赖多个来源，同一来源也可以派生多个用途不同的产品。

| Hub 相对路径 | 用途 | 本地对应位置 |
| --- | --- | --- |
| `processed/<product_id>/` | 经过校验、可以独立使用的产品，含校验收据和声明的文件 | `data/processed/<product_id>/` |
| `raw/<source_id>/` | 仅在许可允许且有复用需要时保留原始发布文件 | `data/raw/<source_id>/` |
| `splits/<split_id>/` | 独立复用且可以公开的划分规范或成员标识 | `data/splits/<split_id>/` |
| `manifests/` | 来源、许可、版本和派生关系等可公开记录 | `data/manifests/` |
| `examples/` | 不依赖真实研究数据的示例 | 按示例说明使用 |

这是目录约定，空目录不会预先建立。SDK 的产品下载只覆盖登记的 `processed/` 文件，不会顺带下载其他目录。划分已经随产品提供时，不再维护第二份副本。

## 版本与使用

1. 在 [PDDGen 工程](https://github.com/MakWaiGong/PDDGen) 根目录运行 `python -B -S -m api data`，查看当前代码识别的产品 ID。用 `python -B -S -m api data <product_id>` 查看登记信息。尖括号内容请替换为实际 ID。
2. 选择有明确发布记录的产品。记录应列出 `repo_type=dataset`、相对路径、完整 Hub 提交 SHA，以及校验收据和各文件的 SHA-256。没有远程记录的产品只能使用已获授权的本地副本。
3. 使用支持该发布记录的 SDK 版本显式下载，保留相对路径。校验文件齐全且摘要匹配后再使用。实验记录同时保存代码提交、产品 ID 和 Hub 提交；不要只写 `main`。

本仓库保留项目所需的原生文件格式，不承诺所有产品都能通过通用的 `load_dataset()` 接口直接读取。具体字段、适用任务和限制以各产品发布说明为准。

## 公开范围与引用

- 公开可访问不代表允许再次分发。每项产品单独说明来源、许可、处理版本、引用方式及适用范围；未获授权的原件只引用其来源。
- 不发布私有评测真值、受限成员清单、身份映射、凭据或逐例实验记录。目录名不能代替访问控制。
- 若公开版删减了字段或成员，使用新的产品 ID 和校验记录，不把它当作完整历史产品。合成演示也不作为实测结果。

发现文件缺失、版本不一致或许可问题时，请通过 [项目 Issues](https://github.com/MakWaiGong/PDDGen/issues) 提供产品 ID、版本和脱敏后的错误说明，不要附原始样本。
