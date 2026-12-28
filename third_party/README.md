# 第三方上游

旧快照原位保存在 `baselines/upstream/<name>`，对应的版本、来源、文件列表和摘要见 [原始清单](../baselines/manifests/)。`python -B scripts/verify_sources.py` 只验字节，不运行上游代码。

新项目的上游放在本目录，适配、配置和补丁归 `methods/<name>`。不要再复制已有快照。已固定的 11 份来源中 ScafVAE 是 DEG2MOL 依赖，不单列为方法；上游源码存在不代表可复现、已获许可或已得到同协议成绩。每增加一份上游，先补独立来源清单及核验，再更新 [方法表](../methods/registry.json)，不要扩写历史验收脚本。
