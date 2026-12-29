# PDDGen · Agent 接管入口

适用于本仓库全部目录、主 Agent、子 Agent 和独立审阅者。**第一次实质操作前先加载 `pddgen-platform`**；如果没有 Skill 工具或目录里找不到它，直接读取[仓库中的完整规范](.agents/skills/pddgen-platform/SKILL.md)。只看到名称或摘要不算读过。优先遵守宿主的上级规则和本次用户授权。

1. **找准工程。** 确认实际执行主机与 Git 根。通过 Remote SSH 工作时以服务器工作树为准，不把 Windows 镜像当正式工程。比对目标仓库的入口、Skill 版本及内容；有差异先读目标原文。只读问题不要触发写入、下载、训练或迁移。
2. **改前检查。** 在可信仓库根运行 `python3 -B -S .agents/skills/pddgen-platform/scripts/preflight.py`，检查 `git status --short --branch`。再读[平台分工](PLATFORM.md)和相关模块的现有实现、接口与测试。科研运行前按[服务器与环境](.agents/skills/pddgen-platform/references/runtime.md)指定本机 Conda 根及任务环境，用 `--server <服务器ID> --runtime <用途角色>` 核对，不沿用另一台机器或父会话的激活状态。规则缺失、预检失败或并行修改冲突未解除，停止受影响写入并说明原因。不要覆盖他人工作、重写历史或放宽规则来通过检查。
3. **守住边界。** 平台按科学问题和终点组织任务，方法只返回标准预测，真值与计分独立。新论文按[入库规范](benchmarks/INTAKE.md)先查已有任务，准备阶段只写获准的 `data/incoming/<包标识>/`。正式接入、注册、训练、删除、变更协议与发布要有相应授权；检查通过不授予权限。
4. **交接和验收。** 分派时传递本入口、版本、目标根、允许路径、禁止动作与验收条件；子 Agent 自行核对，整合者复审。按[接管手册](.agents/skills/pddgen-platform/references/handoff.md)验证并报告实际改动、通过/失败/跳过、证据和限制。仅做普通维护时不启动论文接入流程。
