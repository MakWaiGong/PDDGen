# Wei 等 · scPerturBench 文献与历史证据

[返回 T1 任务](../../README.md) · [成绩分表](../../leaderboards/README.md) · [来源审计](AUDIT.md) · [方法表征](REPRESENTATIONS.md) · [历史表说明](tables/README.md) · [网站快照](website/README.md)

本页只给既有 `perturbation_prediction` 的化学协议提供来源。**论文名次、作者发布表的二次统计、第三方模型复跑和自研实测互不替代。** 本批没有后两类成绩。其余场景只保留索引与审计，不新增任务，也不与化学条件泛化合榜。

## 版本与范围

[Wei 等，Benchmarking algorithms for generalizable single-cell perturbation response prediction](https://doi.org/10.1038/s41592-025-02980-0)，Nature Methods。2025-12-11 在线；卷期为 2026 年 2 月，23(2):451–464。来源标识中的 2025 指在线年份。下文页码沿用原审阅件的 PDF 顺序，不是期刊页码。主文见第 1–14 页，方法和可用性第 15–18 页，扩展图第 19–23 页。正刊、全文与原图包不在本目录。[补充材料登记](supplement_register.csv)只说明定位与缺件，不表示本次发布包含补充 PDF 或工作簿。

原研究比较 23 个已发表方法和 4 个基线，另有一个探索方法。[方法表](methods.csv)与[数据集映射](dataset_map.tsv)覆盖原研究范围，不能解释成已接入所有方法或数据。化学部分仅涉及 [Zenodo 14638780](https://zenodo.org/records/14638780) 的三个单药视图及一个组合视图；无细胞系后缀的 sciplex3 是背景视图。单药 9 个原方法，组合 6 个；化学 CPA 与 chemCPA 是两个方法。

| 化学视图 | 发布划分与报告序号 | 条件名 × 划分键 | 历史同键覆盖 |
|---|---|---:|---:|
| A549、K562、MCF7 单药 | 各取 `split_ood_multi_task1/2/3` 的 `ood`，分别 36 / 148 / 152 键 | 每集 336，共 1,008 | 336 / 184 / 334，共 854 |
| sciplex3_comb 组合视图 | 报告序号 1/2/3 对应 `split_ood_multi_task4/5/6` 的 `test`，分别 22 / 20 / 17 键 | 59 | 59 |

12 组测试条件名能对上公开成绩键，训练和测试的条件名没有交集。1,067 是跨划分的键数，不是不同母体、独立重复或配对细胞数；组合视图中仅 52 个键含 `+`，不能据此推断成员可见度。`release_provided` 不能证明原始逐细胞训练成员、规范母体、骨架或预训练语料隔离。项目计分版本 `pddgen_t1_chemical_v1` 也不把历史数据变成项目复跑；另建的拆分、特征或预算均应另报。

## 原图定位与可复核部分

[面板表](panels.tsv)与[机器索引](figures.json)共 53 条，含主图 35 条、扩展图 18 条。`source_candidate_id` 仅为旧审阅编号；只有 `task_figure` 非空的五项纳入本协议。以下均为 PDF 第 11 页，`check_status` 说的是既有验图范围，不表示在此重新出图。

| 原图 → T1 | 原图信息 | 目前证据及缺口 |
|---|---|---|
| 5a → PP-F05 | 单药三视图，综合前三为 chemCPA、biolord、trainMean | 已基于公开表重绘准确性部分；无完整鲁棒性、资源及各项运行底稿 |
| 5b → PP-F23 | 组合视图，综合前三为 baseReg、trainMean、PRnet | 仅历史准确性；PRnet 存划分风险。原印 PCC-delta 第一为 baseReg；按同键有符号相关取均值时最高为 baseMLP，不能替换原图结论 |
| 5c → PP-F10 | 资源随规模变化 | 只有合成验图；缺同硬件的完整规模、耗时、内存和失败轨迹 |
| 5d → PP-F09 | 技术噪声与掉零 | 只有合成验图；缺真实逐强度、种子与干扰记录 |
| 5e 右 → PP-F24 | A549 实测扰动强度与 MSE 的关系 | 原图标注 Pearson r = 0.55，双侧未校正 P = 9.95e−25。仅有合成验图，缺逐点原值；左图为遗传场景，不纳入 |

[原印名次](tables/printed_ranks.csv)保留 5a/b 各 21 项和历史风险标志；[两条文献诊断统计](../../leaderboards/reported.csv)不是模型成绩。[同键复算](checks/chemical/replay/historical.csv)只汇总公开旧表，未读取原模型预测重新计分。勿用均值反推逐例分布、误差条或未公开的实验。

## 先看修订，再读数值

- [固定版本审计](upstream/CODE_AUDIT.md)：作者撤用的是**遗传 CPA** 的旧成绩，不是化学 CPA。背景 baseReg、baseMLP 修正了训练方向，但原表未随之更新。旧排名无法通过删行自动修复。
- [隔离清单](checks/derived/excluded.csv)：PRnet 第三划分可能复制第二划分，故本地同键表排除四个化学视图中的 PRnet。这是审计选择，不是作者对化学结果的撤回。
- [作者网站](website/README.md)与论文标签独立留档；例如背景 IID Top100 存在版本差异。不跨版本补数，不把展示分、印刷名次或缺失占位值当模型实测。
