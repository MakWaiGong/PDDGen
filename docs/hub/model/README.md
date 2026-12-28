---
tags:
  - pddgen
  - research-models
---

# PDDGen · 模型仓库

[工程与 SDK](https://github.com/MakWaiGong/PDDGen) · [方法登记表](https://github.com/MakWaiGong/PDDGen/blob/main/methods/registry.json) · [数据仓库](https://huggingface.co/datasets/MakWaiGong/PDDGen)

**发布状态：目前仅有仓库说明，尚无正式发布的权重。** 方法已有代码、实验曾经运行或登记表中出现方法名，都不表示这里已经提供可下载的模型。

这里用于分发经验证、获准公开且能明确关联到代码与数据版本的权重。模型架构和加载逻辑由 PDDGen 工程维护；本仓库不保存日常训练目录，也不为每轮实验另建一个模型项目。

## 如何识别一个模型

使用 **方法 ID + 版本 ID** 标识一个可独立加载的版本。方法 ID 来自工程的方法登记表。实验轮次、任务、随机种子和对照角色属于来源记录，不直接充当方法名。

```text
<method_id>/<version_id>/
├── manifest.json       版本身份、批准状态和文件摘要
├── <weight_file>       清单指定的主权重文件
├── config.json         必要时提供的结构和加载参数
└── README.md           该版本的来源、适用范围及限制
```

这是逻辑布局，不是已上传文件清单。**Hub 根目录不再加一层 `weights/`**。安装到本地后，对应工程根目录下的 `weights/<method_id>/<version_id>/`。

## 一个正式版本应说明什么

| 内容 | 要求 |
| --- | --- |
| 身份 | `method` 和 `version` 与目录一致，`status` 为 `approved`。 |
| 文件 | `file` 指向主权重，`sha256` 校验主文件。`files` 逐项记录附属配置和说明文件的相对路径及 SHA-256，不重复主文件或清单自身。 |
| 复现 | 记录兼容的代码提交、数据产品版本、模型选择依据、环境和必要依赖。完整 Hub 提交 SHA 和清单摘要由工程发布索引固定。 |
| 边界 | 说明授权、预期用途、已验证任务和已知限制，区分开发集表现与独立评测。第三方权重必须有明确再分发许可。 |

## 使用方式

1. 在 [PDDGen 工程](https://github.com/MakWaiGong/PDDGen) 根目录执行 `python -B -S -m api methods` 查看方法，`python -B -S -m api weights` 查看本地已发现的权重目录。两者都不会自动下载模型。
2. 选择已经登记的发布版本，确认仓库类型为 `model`，使用完整提交 SHA，先核对清单再核对其中声明的文件。不要从目录时间猜测“最新版”。
3. 在安装完成的项目中，`lab.weights.resolve(method, version)` 返回经过检查的主权重路径。解析路径不等于执行推理，也不会自动反序列化模型。请按该版本说明使用兼容的实现。

本仓库优先适配 PDDGen SDK，不保证所有模型都使用同一种格式或支持 `from_pretrained()`。报告问题时，请提供方法、版本、代码提交及脱敏错误，不要上传私有数据或未经授权的权重。
