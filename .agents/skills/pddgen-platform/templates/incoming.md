# PDDGen 外部资源待审区

这里按来源或批次收件，正式平台按科学任务组织。下载、校验通过或缓存中出现文件均不表示获准使用、训练、注册或发布。缓存不提交 Git，不作为正式评测输入。

1. 先在工程根查 `PLATFORM.md` 的「外部资源缓存区」和 `benchmarks/INTAKE.md`。核对授权、许可、已有资产、版本及磁盘容量，再决定是否下载。
2. 新包用 `data/incoming/<package_id>/`。保留只读原件，说明来源、版本、字节数、SHA-256 及许可；整理、适配、测试和模拟入库只在隔离区。现有缓存不因新规范重命名。
3. 新审阅包从 `.agents/skills/pddgen-platform/templates/` 取模板。交付 `acceptance.md`、`gates.tsv`、`migration.tsv`、可复核证据和待迁移文件。实际大文件只存一份；链接、外部路径和通配符不能当作迁移清单。
4. 从工程根运行 `python3 -B -S .agents/skills/pddgen-platform/scripts/check_acceptance.py 包标识`。检查不迁移文件、不授予许可。提交逐项证据，等授权人明确批准范围后再接入；禁止自动覆盖、清理或整包搬迁。

本说明来自项目 Skill 的 `templates/incoming.md`。这里只是本地导航副本，验收口径以匹配版本的仓库规范为准。
