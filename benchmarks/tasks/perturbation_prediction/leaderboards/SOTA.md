# T1 · 分协议文献对照（开发参考，不合榜）

[任务页](../README.md) · [证据类型](README.md) · [核对与生成](../../../../analysis/reference_checks/chemical_tables.py)

## Wei 等 · 化学条件泛化

### 论文标注的前三名

[原印标签](../references/wei_scperturbench_nm2025/tables/printed_ranks.csv)是名次，不是绝对成绩。† 表示划分待核；保留原印次序，不删除后顺延。

| Fig.5a · 单药 | 第 1 | 第 2 | 第 3 |
|---|---:|---:|---:|
| Overall | chemCPA | biolord | trainMean |
| MSE | chemCPA | biolord | trainMean |
| PCC-delta | chemCPA | biolord | trainMean |
| E-distance | trainMean | baseReg | baseControl |
| Wasserstein | chemCPA | biolord | cycleCDR |
| KL-divergence | chemCPA | CPA | cycleCDR |
| Common-DEGs | baseMLP | baseControl | cycleCDR |

| Fig.5b · 组合 | 第 1 | 第 2 | 第 3 |
|---|---:|---:|---:|
| Overall | baseReg | trainMean | PRnet† |
| MSE | baseReg | trainMean | baseMLP |
| PCC-delta | baseReg | trainMean | baseMLP |
| E-distance | baseReg | trainMean | baseMLP |
| Wasserstein | baseReg | trainMean | PRnet† |
| KL-divergence | baseReg | trainMean | PRnet† |
| Common-DEGs | baseControl | baseMLP | PRnet† |

### 公开旧表 · Top100 同键均值

[原方法池](../references/wei_scperturbench_nm2025/checks/derived/paper_top100.csv)共 33 组，PRnet 第三划分疑似重复第二划分，4 组标「—」，不参与下表统计；非作者撤稿。[同键表](../references/wei_scperturbench_nm2025/checks/chemical/replay/historical.csv)含 29 组、174 个值。单药覆盖 854/1,008，组合单列。按条件与划分的共同键等权，非独立分子数；无逐键误差项，不补区间。

保留有符号 `cor`；组合原印 PCC-delta 第一为 baseReg，但同键 `cor` 均值最高为 baseMLP。二者不能互换。`wasserstein` 不等于项目经验 W1，`DEG_score` 不反推基因数。见[指标差异](../references/wei_scperturbench_nm2025/upstream/CODE_AUDIT.md)。

| sciplex3_A549 · 336/336 | mse ↓ | cor ↑ | edistance ↓ | wasserstein ↓ | sym_kldiv ↓ | DEG_score ↑ |
|---|---:|---:|---:|---:|---:|---:|
| CPA | 0.635976 | -0.0614601 | 10.694 | 97.421 | 43.9618 | 0.00047619 |
| PRnet | — | — | — | — | — | — |
| baseControl | 0.143486 | -0.00949762 | 1.38771 | 84.3875 | 47.8383 | 0.0383631 |
| baseMLP | 0.156308 | 0.236971 | 1.5856 | 85.782 | 47.9453 | 0.0708929 |
| baseReg | 0.111513 | 0.314018 | 1.24985 | 81.159 | 47.8566 | 0.000297619 |
| biolord | 0.113675 | 0.601898 | 4.56609 | 45.1907 | 47.3231 | 0.000178571 |
| chemCPA | 0.110615 | 0.626579 | 4.06071 | 44.8902 | 42.8762 | 0.0109821 |
| cycleCDR | 0.127472 | 0.439633 | 3.65224 | 46.8447 | 45.5802 | 0.0181845 |
| trainMean | 0.127441 | 0.393276 | 1.24286 | 82.5912 | 47.8302 | 0 |

| sciplex3_K562 · 184/336 | mse ↓ | cor ↑ | edistance ↓ | wasserstein ↓ | sym_kldiv ↓ | DEG_score ↑ |
|---|---:|---:|---:|---:|---:|---:|
| CPA | 0.405191 | 0.0774832 | 8.32665 | 76.4424 | 43.5952 | 0 |
| PRnet | — | — | — | — | — | — |
| baseControl | 0.083125 | 0.0014087 | 0.93664 | 80.3888 | 46.9635 | 0.0413043 |
| baseMLP | 0.160472 | 0.27568 | 1.65583 | 88.2072 | 47.227 | 0.0790217 |
| baseReg | 0.0666087 | 0.259367 | 0.883215 | 78.7107 | 46.9919 | 5.43478e-05 |
| biolord | 0.0702576 | 0.530322 | 4.28354 | 42.949 | 48.4004 | 0 |
| chemCPA | 0.0701707 | 0.595378 | 3.92839 | 42.8629 | 41.8457 | 0.00701087 |
| cycleCDR | 0.0718283 | 0.47956 | 3.00421 | 42.9338 | 44.041 | 0.0115217 |
| trainMean | 0.074194 | 0.377202 | 0.856567 | 79.3224 | 46.9659 | 5.43478e-05 |

| sciplex3_MCF7 · 334/336 | mse ↓ | cor ↑ | edistance ↓ | wasserstein ↓ | sym_kldiv ↓ | DEG_score ↑ |
|---|---:|---:|---:|---:|---:|---:|
| CPA | 0.729008 | -0.0879731 | 11.9063 | 103.826 | 41.9492 | 2.99401e-05 |
| PRnet | — | — | — | — | — | — |
| baseControl | 0.116442 | -0.00915509 | 0.988665 | 66.1257 | 42.4244 | 0.0442216 |
| baseMLP | 0.176521 | 0.24508 | 1.64895 | 72.4506 | 42.6453 | 0.0859281 |
| baseReg | 0.0894581 | 0.298825 | 0.921369 | 63.4158 | 42.4569 | 0 |
| biolord | 0.0865159 | 0.599479 | 4.02161 | 39.5768 | 45.8137 | 2.99401e-05 |
| chemCPA | 0.0887192 | 0.65546 | 3.55209 | 39.6345 | 38.7011 | 0.0102994 |
| cycleCDR | 0.107576 | 0.415989 | 2.93965 | 41.5404 | 42.2477 | 0.0100599 |
| trainMean | 0.105293 | 0.485503 | 0.889861 | 64.8926 | 42.4212 | 0 |

| sciplex3_comb · 59/59 | mse ↓ | cor ↑ | edistance ↓ | wasserstein ↓ | sym_kldiv ↓ | DEG_score ↑ |
|---|---:|---:|---:|---:|---:|---:|
| CPA | 0.873173 | 0.503069 | 13.0238 | 157.236 | 19.6219 | 0.000677966 |
| PRnet | — | — | — | — | — | — |
| baseControl | 0.582053 | 0.000884746 | 4.41229 | 177.028 | 18.846 | 0.0298305 |
| baseMLP | 0.444053 | 0.62832 | 3.62155 | 163.411 | 18.8832 | 0.0289831 |
| baseReg | 0.322681 | 0.603664 | 2.55583 | 150.28 | 18.7025 | 0.000169492 |
| trainMean | 0.336351 | 0.584731 | 2.65755 | 151.745 | 18.7144 | 0.000677966 |

这些是已核历史表，不是从预测独立计分。正式目录未收录[补充原件与图 5 制图底表](../references/wei_scperturbench_nm2025/supplement_register.csv)，不据此宣称整篇覆盖。Top5000 档的[公式及缺件核对](../references/wei_scperturbench_nm2025/checks/chemical/replay/table_checks.csv)另列，不套用 Top100 均值。
