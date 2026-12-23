# OpenMHC Track 1 传统表格建模与领域特征工程系统优化报告

> **导读与摘要**：本报告围绕 OpenMHC（NeurIPS 2026，arXiv:2607.16235v4）Track 1（32 项下游健康与行为预测，1,762 名测试受试者 / 30,999 行）系统定位并修复了官方 XGBoost 基线在训练策略、序数类别平衡、特征稀疏度、跨通道物理耦合、非佩戴掩码重建与圆周作息表示上的六项实锤短板。在严格遵循官方受试者划分（零测试集泄漏、全部 `0.0%` fallback）、保持与官方完全一致的序数离散 `argmax` 输出口径、并通过统一 `B = 1,000`（`seed = 42`）受试者聚类配对自助法计分的前提下，完成 Stage 0 至 Stage 4 共 20 组本地新跑模型（联合已有与 HF 官方锚点共 **25 模型池**）的系统消融、人口学 2×2 对称对照、分类头解耦对照与佩戴天数代理剔除验证。
>
> **核心结论**：
> 1. **纯穿戴口径（均不加人口学）下，优化后的 XGBoost 大幅反超全历史穿戴基础模型 LSM-2**：本地复现官方 495 维基线得 Overall Skill **`+0.1261`**（与 HF 官方 `hfref_xgboost` `+0.1230` 在 30,999 行上相关系数达 **`0.9915`**）。**仅修正训练配置与对称序数平衡（Stage 1，零新特征）**即跃升至 **`+0.1568`** [0.1329, 0.1766]，追平 `lsm2_official (k<=5d)`（`+0.1569`）；进一步剔除 126 维高缺失 ARIMA/8 通道互相关（平均缺失 67.9%-80.5%）并依次叠加 M1 跨通道物理耦合（`+0.2056`）、M2 重建佩戴与生理状态分层（`+0.2126`）与 M3 圆周节律/日内动力学/去非佩戴 FPCA（**`xgb_v2_full = +0.2236`** [0.2031, 0.2468]），相对 `hfref_xgboost` 的配对误差降幅达 **`+12.69%`** [10.70%, 14.46%]，在全部五大领域均为正值且显著高于全历史 `hfref_lsm2`（`+0.1647` [0.1410, 0.1875]，配对增益 **`+0.0879`** [+0.0658, +0.1105]），32 项任务中 **29/32** 优于官方 XGBoost、**25/32** 优于全历史 LSM-2。
> 2. **定位并验证官方 XGBoost 心理序数板块失分的隐蔽根因**：源码审计发现，上游 `Linear` / `MultiRocket` / `LSM-2` 使用的 `LogRegOrdinalWrapper` 默认启用了 `class_weight="balanced"`，而 `XGBOrdinalWrapper` 未做类别平衡（`scale_pos_weight=1.0`），导致偏态弱信号序数任务在正则化后被 `argmax` 折叠到单一多数类。在独立 `validation` 集（622 人）上验证对称平衡权重后，心理健康 5 项平均 Spearman $\rho$ 从 `+0.0416` 跳升至 **`+0.1418`**（3.4×），且通过 `train` 内 5 折 OOF 自动在平衡与非平衡间择优，成功将测试集 Mental 领域从 `-0.0640` 扭正至 **`+0.0036`**（Stage 1）并进一步升至 **`+0.0281`**（Stage 2）。
> 3. **“LSM-2 + 领域特征融合优于任意单模型”已获 `B = 1,000` 配对统计显著性实证**：在纯穿戴口径下，将 `lsm2_official (k<=5d)` 表征与 `xgb_v2_full` 融合后，总体 Skill 推升至 **`+0.2381`**（特征融合）与 **`+0.2363`**（晚期融合），最差亚组 $S_{\text{worst}} = +0.2155$；直接配对检验中，`fusion_feat_lsm2_xgb_v2` 相对 `xgb_v2_full` 取得 **`+0.0229`** [+0.0122, +0.0309]（23 胜 9 负，95% CI 严格大于 0），相对全历史 `hfref_lsm2` 取得 **`+0.1075`** [+0.0875, +0.1274]（26 胜 6 负）；在对称 `+Demo` 口径下，`fusion_late_lsm2_xgb_v2_demo` 创全场最高 **`+0.2508`** [0.2294, 0.2729]（25 模型池平均排位 **`4.177`**，Medical **`+0.0686`** [+0.0195, +0.1366]），相对 `xgb_v2_full_demo`（`+0.0197` [+0.0104, +0.0294]）与 `lsm2_official_demo`（`+0.1105` [+0.0890, +0.1326]）的配对 95% CI 同样全部严格大于 0。
> 4. **Stage 4 严谨解耦验证（拉平非线性分类头 + 剥离佩戴天数代理 `sp_stat_N_*`）**：将冻结 `LSM-2` 的分类头从线性探针升级为同款 5 折 CV 调优 XGBoost 后，`lsm2_xgb_pca50`（`+0.1671`）、无 PCA 压缩的 `lsm2_xgb_raw384`（`+0.1728`，配对优于 `lsm2_official` `+0.0210` [+0.0063, +0.0372]）与 `lsm2_xgb_pca50_demo`（`+0.1967`，配对优于 `lsm2_official_demo` `+0.0328` [+0.0156, +0.0506]）均有显著提升，说明线性探针确实低估了 `LSM-2` 约 **24%** 的总差距；但在**完全相同的非线性 XGBoost 分类器**下，V2 特征仍大幅领先（`xgb_v2_full` vs `lsm2_xgb_raw384` 配对 **`+0.0781`** [+0.0558, +0.1018]，`xgb_v2_full_demo` vs `lsm2_xgb_pca50_demo` 配对 **`+0.0639`** [+0.0408, +0.0880]），且融合在同款 XGBoost 下仍显著超越两者。同时，彻底剔除上游保留的 14 列有效天数统计特征 `sp_stat_N_*` 后，`xgb_v2_full_no_n` 得 **`+0.2225`** [0.2006, 0.2439]（与 `xgb_v2_full` 配对差仅 **`-0.0008`** [-0.0097, +0.0062]，16 胜 16 负，无统计差异；`age` 反而由 `0.6276` 升至 `0.6379`），证实 V2 优势来自纯生理与节律特征，并不依赖有效天数代理。

---

## 1. 上游 XGBoost 源码审计与六项实锤短板

核查官方公共仓库 `repos/openmhc/src/downstream_evaluation/`（commit `ec371325`）与本地 `daily_hf`（626 个 Arrow 分片 / 312.7 GB / 5,941 名 Track 1 保留日受试者）实测数据，定位出六项明确可修复的技术短板：

1. **缺失跨通道同步物理比值与分钟级回归耦合（`extractors.py`）**：上游 495 维特征虽包含步幅（`distance/steps`）和按 6:00-22:00 粗略汇总的 `daily_hros`，但完全缺少 `watch_energy / watch_steps`、`watch_energy / watch_distance`（实测中位数 `51.4 cal/m`，与人类步行单位距离代谢成本 $\approx 0.7\text{--}0.8\text{ cal}\cdot\text{kg}^{-1}\cdot\text{m}^{-1}$ 及体重高度对应）以及同分钟对齐的 `watch_energy ~ watch_steps + watch_distance + watch_hr`、`watch_hr ~ watch_steps + watch_energy` 回归斜率与截距。同时，源码第 270 行因 Polars `list.eval` 表达限制，用 6:00-22:00 / 23:00-6:00 粗代活动/静息心率，未按 `asleep == 1` 或 `5-min 步数 == 0 & 佩戴` 做精确生理状态对齐。
2. **266 维跨日动力学特征在短历史人群上极度稀疏（`signal_features.py`）**：实测 Track 1 5,941 名保留日受试者的有效保留日中位数仅 **5 天**（25% 分位仅 **1 天**，**58.5%** 不足 10 天，**63.6%** 不足 15 天）。实测完整 495 维表的缺失统计证实：上游 **84 维 8 通道列表删除互相关（`cc_lag*`）全部 84 列缺失率超过 70%（均值 `80.5%`）**，**42 维 ARIMA(2,1,0) 平均缺失 `67.9%`**；而 `sp_stat_VAR`/`POWER` 与 `STD`/`RMS` 完全共线。
3. **两处特征提取实现缺陷（`pipeline_timeseries.py`、`pipeline_curve_analysis.py`、`extractors.py`）**：
   - **`nonwear_vector` 缺失导致静坐与曲线污染**：`daily_hf` 仅存储标量 `total_nonwear_minutes`，不含 1,440 维非佩戴掩码，上游代码直接填充全 0（视作全天佩戴），将未佩戴 0 值混入白天静坐时长和 24 小时平均曲线（FPCA/HROS）。按论文 Appendix D 定义（连续 7 通道 0/NaN 超过 30 分钟，即连续长度 $\ge 31$ 分钟）从原始矩阵重建掩码后，实测与 `total_nonwear_minutes` 匹配率达 **`100.0%`（`max_abs_diff = 0.0`）**。
   - **睡眠中点跨午夜截断 Bug**：`extractors.py:1044` 用 `(first_asleep + last_asleep) / 2` 计算 `daily_sleep_midpoint`。当受试者在 00:00-07:00 与 23:00-24:00 均有睡眠时，算出约 `720`（中午 12:00），破坏作息与社交时差特征，须改用圆周均值与午间切分坐标系（12:00-次日 12:00）。
4. **僵化的 XGBoost 训练超参导致中小样本与稀少慢病严重过拟合（`model.py`）**：32 项任务硬编码同一套参数（`n_estimators=1000, max_depth=2, lr=0.05, min_child_weight=1, reg_lambda=1.0, colsample_bytree=0.3`），无验证集早停、无按任务正则自适应、无多折集成降方差。
5. **序数预测头存在隐蔽的类别权重不对称（`config.py` vs `model.py`）**：上游所有线性探针模型（`Linear`、`MultiRocket`、`LSM-2`）的 `LogRegOrdinalWrapper` 均启用了 `class_weight="balanced"`，而 `XGBOrdinalWrapper` 未做类别平衡。在弱信号偏态序数任务（如心理健康 5 项、`sleep_time_categories`）上，未平衡概率一旦校准就会被 `argmax` 全部折叠到多数类，直接造成 XGBoost 在 Mental 领域取得 `-0.0671`。
6. **评测协议仅给 `Linear` 加入了人口学协变量（`demo_covariates.py`）**：且上游将缺失年龄/BMI 填为 OOD 值 `0.0`。需要通过“均不加人口学 vs 对称加入人口学（严格遵守 `task_feature_exclusions.json`）”的 2×2 协议，区分纯穿戴表征能力与慢病筛查真实落地增量。

---

## 2. 单遍流式特征工程架构与零泄漏开发协议

### 2.1 单遍抽取与官方比特级对齐核验
为避免重复扫描 312.7 GB 的 `daily_hf`，实现单遍流式抽取脚本 [`scripts/openmhc_xgb_extract.py`](../scripts/openmhc_xgb_extract.py)（4 进程并行、按 `(user_id, date)` 白名单前置过滤 60% 无效行、支持分片断点续跑，并绕过上游 Polars 对 HuggingFace `Array2DExtensionType` 扩展列的解析崩溃）：
- **3 分片独立对齐核验**：官方分支产出的 183 列时序特征与 4 通道平均曲线，与上游原始表达式及曲线累积逻辑达到比特级零误差（`max_abs_diff = 0.000e+00`）。
- **全量 626 分片产出与缺失率审计（5,941 人 / 1,136,862 保留日）**：

| 特征集合 | 维度 | 平均缺失率 | 中位缺失率 | 缺失 >70% 列数 | `Inf` 数量 | 核心设计说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 官方全量（`official_495`） | 495 | 35.0% | 16.1% | 107 | 0 | 与上游 `load_handcrafted_features` 完全一致 |
| ↳ 官方 ARIMA(2,1,0) | 42 | **67.9%** | 67.2% | 6 | 0 | 需 $\ge 15$ 天，63.6% 用户全空 |
| ↳ 官方 8 通道互相关（`cc_lag*`） | 84 | **80.5%** | 79.2% | **84 / 84** | 0 | 需 8 通道含睡眠同时非空 $\ge 10$ 天 |
| ↳ 官方核心（`official_no_arima_cc`） | 369 | 20.8% | 14.7% | 17 | 0 | 仅剔除上述 126 维高缺失 ARIMA/CC |
| **V2 模块 M1（跨通道物理耦合）** | **82** | **13.5%** | 15.2% | **0** | 0 | 能耗/步数、能耗/距离、快走代谢成本、精确分钟级 HROS、基于充分统计量 Gram 矩阵的受试者全历史分钟级混合 OLS（`energy ~ steps + dist + hr`、`hr ~ steps + energy`）、iPhone 步幅/步频/爬楼比、无泄漏设备覆盖比例 |
| **V2 模块 M2（精确佩戴与生理状态）** | **62** | 25.9% | 15.1% | 9 | 0 | 100% 精确重建 $\ge 31$ min 非佩戴掩码；按睡眠/清醒静息（5 分钟零步）/轻度/中高强度/运动五档分层提取心率与能耗、夜间心率下降幅（nocturnal dipping）与心率储备、连续静坐/活动/睡眠 bout 分布 |
| **V2 模块 M3（圆周节律与日内动力学）** | **137** | 31.3% | 15.2% | 6 | 0 | 圆周均值 + 午间切分作息修复跨午夜 Bug；1 天用户亦可计算的日内分钟级自相关（lag 1/5/15/60 min）与滞后互相关 `corr(steps(t), hr(t+0/1/2))`；两两配对跨日相关（$n \ge 5$）；去非佩戴 7 通道 24h 曲线（仅在 `train` 拟合 FPCA）与去非佩戴 HR Cosinor |

### 2.2 零泄漏开发与评测协议
- **严格隔离测试集**：所有跨用户变换（官方与 V2 FPCA、曲线均值填补、LSM-2 PCA-50）仅在官方 `train` 划分拟合；所有超参、正则档位、序数平衡开关、早停步数和晚期融合权重 $w \in \{0.0, 0.1, \dots, 1.0\}$ 均严格在 `train` 内部通过 5 折分层/分位交叉验证（5-fold OOF）选择，并通过 5 折模型平均（CV bagging）降低方差。
- **独立 `validation` 集机制验证**：利用官方评测器未触碰的 622 人 `validation` 集先期独立验证了序数平衡修复（心理健康 5 项平均 `val_rho` 由 `+0.0416` 升至 `+0.1418`，且强信号 `BMI_categories` 由 OOF 自动保留无权版本），再锁定代码在 `test`（1,762 人 / 30,999 行）上通过官方 `openmhc.evaluate_prediction` 统一评测。
- **序数与人口学公平对齐**：全部模型在 10 项序数任务上保持与官方完全一致的 Frank-Hall `K-1` 累积二分类 + 离散 `argmax` 输出口径；在 `+demo` 对照组中，严格遵循 [`task_feature_exclusions.json`](../repos/openmhc/data/labels/task_feature_exclusions.json)（`age`、`BiologicalSex`、`BMI_values`、`BMI_categories`、`WeightKilograms`、`framingham_risk` 统一剔除人口学，其余 26 项对称加入 `age`/`BiologicalSex`/`BMI_values`，XGBoost 保留 `NaN`，LSM-2 在 PCA-50 之后拼接训练集中心填补值与缺失指示符）。

---

## 3. 完整 25 模型池统一 `B = 1,000` 评测结果

全部 20 组本地新跑模型回退率均为 **`0.0%`**，联合已有本地锚点（`linear`、`multirocket`、`lsm2_official`）与官方 HF 全历史锚点（`hfref_xgboost`、`hfref_lsm2`）共计 **25 模型池**，按官方配对受试者聚类自助法（`B = 1,000`, `seed = 42`）统一计分，数据源自 [`docs/results/openmhc_xgb_opt/`](results/openmhc_xgb_opt/)：

### 3.1 总体排行榜与五大领域明细（基准 `0.0000` = 官方含人口学 `Linear`）

| 阶段 / 口径 | 模型名称 | Overall Skill [95% CI] | 平均排位 $R\downarrow$（25 模型） | 相对 `hfref_xgboost` 净增益 [95% CI] | Demo (2) | Body/Bio (8) | Sleep/Life (5) | Mental (5) | Medical (12) | 最差亚组 $S_{\text{worst}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 3 (+Demo)** | **`fusion_late_lsm2_xgb_v2_demo`** | **+0.2508** [+0.2294, +0.2729] | **4.177** | **+0.1571** [+0.1368, +0.1770] | +0.5903 | **+0.3718** | +0.1770 | **+0.0464** | **+0.0686** | +0.2035 |
| **Stage 3 (+Demo)** | **`fusion_feat_lsm2_xgb_v2_demo`** | **+0.2489** [+0.2281, +0.2713] | 5.121 | +0.1569 [+0.1369, +0.1765] | **+0.5986** | +0.3690 | **+0.1861** | +0.0358 | +0.0549 | +0.2147 |
| **Stage 3 (No-Demo)** | **`fusion_feat_lsm2_xgb_v2`** | **+0.2381** [+0.2160, +0.2589] | 6.609 | +0.1458 [+0.1266, +0.1645] | **+0.5986** | +0.3628 | +0.1722 | +0.0338 | +0.0233 | **+0.2155** |
| **Stage 3 (+Demo)** | **`xgb_v2_full_demo`** | **+0.2367** [+0.2160, +0.2597] | 6.335 | +0.1405 [+0.1209, +0.1598] | +0.5803 | +0.3497 | +0.1722 | +0.0322 | **+0.0492** | +0.1929 |
| **Stage 3 (No-Demo)** | **`fusion_late_lsm2_xgb_v2`** | **+0.2363** [+0.2150, +0.2593] | 6.291 | +0.1423 [+0.1232, +0.1609] | +0.5903 | +0.3618 | +0.1593 | +0.0352 | +0.0351 | +0.2107 |
| **Stage 2 (No-Demo)** | **`xgb_v2_full`（核心纯穿戴 XGB）** | **+0.2236** [+0.2031, +0.2468] | 8.971 | **+0.1269** [+0.1070, +0.1446] | +0.5803 | +0.3379 | +0.1523 | +0.0281 | +0.0194 | +0.1973 |
| **Stage 4 (No-Demo)** | **`xgb_v2_full_no_n`（剔除 14 列 `sp_stat_N_*`）** | **+0.2225** [+0.2006, +0.2439] | 9.890 | +0.1260 [+0.1064, +0.1445] | +0.5806 | +0.3430 | +0.1482 | +0.0240 | +0.0164 | +0.1950 |
| Stage 2 (No-Demo) | `xgb_v2_plus_all_off`（保留 126 稀疏列） | +0.2209 [+0.1988, +0.2416] | 9.668 | +0.1218 [+0.1008, +0.1407] | +0.5663 | +0.3423 | +0.1496 | +0.0296 | +0.0166 | +0.1972 |
| Stage 2 (No-Demo) | `xgb_v2_m12`（+M1+M2） | +0.2126 [+0.1892, +0.2353] | 11.320 | +0.1128 [+0.0923, +0.1309] | +0.5664 | +0.3354 | +0.1139 | +0.0258 | +0.0214 | +0.1843 |
| Stage 2 (No-Demo) | `xgb_v2_m1`（+M1） | +0.2056 [+0.1837, +0.2264] | 11.343 | +0.1064 [+0.0872, +0.1245] | +0.5696 | +0.3285 | +0.1147 | +0.0136 | +0.0017 | +0.1803 |
| **Stage 4 (+Demo)** | **`lsm2_xgb_pca50_demo`（LSM-2 非线性头 +Demo）** | **+0.1967** [+0.1726, +0.2191] | 11.814 | +0.0756 [+0.0444, +0.1021] | +0.4421 | +0.3336 | +0.1666 | +0.0143 | +0.0270 | +0.1656 |
| Stage 3 (+Demo) | `xgb_tuned_495_demo` | +0.1780 [+0.1582, +0.1982] | 11.863 | +0.0613 [+0.0436, +0.0782] | +0.4949 | +0.2163 | +0.1476 | +0.0071 | +0.0239 | +0.1450 |
| Stage 3 (+Demo) | `lsm2_official_demo` (`k<=5d`, 线性探针) | +0.1744 [+0.1525, +0.1959] | 13.252 | +0.0434 [+0.0117, +0.0714] | +0.4011 | +0.2807 | +0.1351 | +0.0179 | +0.0373 | +0.1443 |
| **Stage 4 (No-Demo)** | **`lsm2_xgb_raw384`（LSM-2 原始 384 维 XGB 头）** | **+0.1728** [+0.1463, +0.1961] | 14.430 | +0.0454 [+0.0145, +0.0715] | +0.4180 | +0.3030 | +0.1187 | +0.0309 | -0.0068 | +0.1540 |
| **Stage 4 (No-Demo)** | **`lsm2_xgb_pca50`（LSM-2 PCA-50 XGB 头）** | **+0.1671** [+0.1414, +0.1913] | 16.564 | +0.0448 [+0.0137, +0.0737] | +0.4421 | +0.3038 | +0.1277 | -0.0143 | -0.0239 | +0.1510 |
| HF 参考 (No-Demo) | `hfref_lsm2`（全历史 1.01M 天, 线性探针） | +0.1647 [+0.1410, +0.1875] | 15.373 | +0.0353 [+0.0052, +0.0627] | +0.4112 | +0.2700 | +0.1396 | +0.0162 | -0.0134 | +0.1482 |
| Stage 1b (No-Demo) | `xgb_tuned_no_arima_cc`（369 维） | +0.1578 [+0.1337, +0.1800] | 15.277 | +0.0385 [+0.0229, +0.0544] | +0.4897 | +0.1834 | +0.1075 | -0.0004 | +0.0087 | +0.1225 |
| 本地锚点 (No-Demo) | `lsm2_official` (`k<=5d`, 线性探针) | +0.1569 [+0.1321, +0.1802] | 16.301 | +0.0251 [-0.0062, +0.0526] | +0.4011 | +0.2614 | +0.1221 | +0.0163 | -0.0166 | +0.1390 |
| Stage 1a (No-Demo) | `xgb_tuned_495`（仅修训练，495 维） | +0.1568 [+0.1329, +0.1766] | 14.963 | +0.0385 [+0.0222, +0.0535] | +0.4949 | +0.1837 | +0.1112 | +0.0036 | -0.0095 | +0.1270 |
| Stage 3 (+Demo) | `xgb_official_495_demo` | +0.1481 [+0.1249, +0.1684] | 16.738 | +0.0279 [+0.0149, +0.0388] | +0.4798 | +0.1878 | +0.1116 | -0.0457 | +0.0071 | +0.1121 |
| Stage 0 (No-Demo) | `xgb_official_495`（本地复现锚点） | +0.1261 [+0.1011, +0.1474] | 18.964 | +0.0051 [-0.0057, +0.0139] | +0.4798 | +0.1753 | +0.0680 | -0.0640 | -0.0287 | +0.1018 |
| HF 参考 (No-Demo) | `hfref_xgboost`（官方 495 维） | +0.1230 [+0.0980, +0.1456] | 20.040 | 0.0000 [0.0000, 0.0000] | +0.4706 | +0.1676 | +0.0622 | -0.0671 | -0.0184 | +0.0963 |
| 本地锚点 (No-Demo) | `multirocket` | +0.0789 [+0.0515, +0.1035] | 19.073 | -0.0872 [-0.1223, -0.0553] | +0.2498 | +0.0964 | +0.0641 | +0.0214 | -0.0373 | +0.0584 |
| 官方基准 (+Demo) | `linear`（含人口学参考基线） | 0.0000 [0.0000, 0.0000] | 18.249 | -0.2151 [-0.2630, -0.1736] | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Stage 0 (No-Demo) | `linear_nodemo`（纯 38 维穿戴） | -0.0353 [-0.0512, -0.0225] | 22.374 | -0.2503 [-0.3000, -0.2087] | 0.0000 | -0.0297 | +0.0036 | -0.0808 | -0.0699 | -0.0490 |

> 注：以纯穿戴 `linear_nodemo` 为基准时（[`skill_scores_vs_linear_nodemo.csv`](results/openmhc_xgb_opt/skill_scores_vs_linear_nodemo.csv)），`hfref_xgboost` 为 `+0.1563`，`hfref_lsm2` 为 `+0.1962`，`xgb_v2_full` 为 **`+0.2542`**，`fusion_feat_lsm2_xgb_v2` 为 **`+0.2684`**，`fusion_late_lsm2_xgb_v2_demo` 为 **`+0.2803`**。

![Stage 0 to Stage 3 Ablation Progression](results/openmhc_xgb_opt/figures/fig1_xgb_ablation_progression.png)

### 3.2 人口学 2×2 对称对照（不含 vs 含人口学）

| 模型家族 | 纯穿戴（No-Demo）Overall | 对称加人口学（+Demo）Overall | 总体增益 $\Delta_{\text{demo}}$ | 纯穿戴 Medical (12) [95% CI] | 对称 +Demo Medical (12) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Linear`（38 维小时均值/标准差） | `-0.0353` | `0.0000` | `+0.0353` | `-0.0699` [-0.0986, -0.0503] | `0.0000`（基线） |
| 官方原版 `XGBoost (495)` | `+0.1261` | `+0.1481` | `+0.0220` | `-0.0287` [-0.0738, +0.0144] | `+0.0071` [-0.0342, +0.0375] |
| Stage 1 调优 `CV-XGB (495)` | `+0.1568` | `+0.1780` | `+0.0212` | `-0.0095` [-0.0511, +0.0335] | `+0.0239` [-0.0159, +0.0634] |
| **`LSM-2 Official (k<=5d, 线性探针)`** | `+0.1569` | `+0.1744` | `+0.0175` | `-0.0166` [-0.0646, +0.0270] | `+0.0373` [-0.0088, +0.0827] |
| **`LSM-2 (PCA-50 -> CV-XGB)`** | `+0.1671` | `+0.1967` | `+0.0296` | `-0.0239` [-0.0722, +0.0190] | `+0.0270` [-0.0154, +0.0642] |
| **Stage 2 优化 `XGBoost (V2)`** | **`+0.2236`** | **`+0.2367`** | `+0.0131` | `+0.0194` [-0.0305, +0.0840] | **`+0.0492`** **[+0.0018, +0.1134]** |
| **Stage 3 晚期融合（`LSM-2 + V2`）** | **`+0.2363`** | **`+0.2508`** | `+0.0145` | `+0.0351` [-0.0198, +0.1026] | **`+0.0686`** **[+0.0195, +0.1366]** |

![Demographics 2x2 Comparison](results/openmhc_xgb_opt/figures/fig2_demographics_2x2.png)

### 3.3 Stage 4 严谨解耦对照与直接配对统计检验（`B = 1,000`）

为彻底拆清“分类头容量差异”、“有效天数代理列 `sp_stat_N_*` 影响”与“融合相对单模型是否统计显著”三个关键问题，我们在同等 5 折 CV 零泄漏协议下补齐 4 组 Stage 4 对照（全部 `0.0%` fallback），并基于同一份 `B = 1,000` 聚类自助法抽样执行直接两两配对检验（完整 25 组检验见 [`paired_comparisons.csv`](results/openmhc_xgb_opt/paired_comparisons.csv)）：

| 检验类别 | 待测模型 | 对照基准 | Overall 配对 Skill [95% CI] | 95% CI 显著性 | 32 任务胜/平/负 | 核心解耦结论 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **融合 vs 单模型 (No-Demo)** | `fusion_feat_lsm2_xgb_v2` | `xgb_v2_full` | **+0.0229** [+0.0122, +0.0309] | **严格 > 0** | 23W / 0T / 9L | 特征融合显著优于纯 V2（Demo/Body/Sleep 均严格 > 0） |
| **融合 vs 单模型 (No-Demo)** | `fusion_late_lsm2_xgb_v2` | `xgb_v2_full` | **+0.0183** [+0.0098, +0.0265] | **严格 > 0** | 21W / 6T / 5L | 晚期融合显著优于纯 V2（Demo/Body 严格 > 0） |
| **融合 vs 单模型 (No-Demo)** | `fusion_feat_lsm2_xgb_v2` | `hfref_lsm2` | **+0.1075** [+0.0875, +0.1274] | **严格 > 0** | 26W / 0T / 6L | 显著优于全历史 LSM-2（含 Medical `+0.0362` 严格 > 0） |
| **融合 vs 单模型 (No-Demo)** | `fusion_late_lsm2_xgb_v2` | `hfref_lsm2` | **+0.1040** [+0.0854, +0.1251] | **严格 > 0** | 29W / 0T / 3L | 显著优于全历史 LSM-2（含 Medical `+0.0479` 严格 > 0） |
| **融合 vs 同头单模型** | `fusion_feat_lsm2_xgb_v2` | `lsm2_xgb_raw384` | **+0.0979** [+0.0777, +0.1181] | **严格 > 0** | 26W / 0T / 6L | 同款 XGBoost 头下，融合显著超越原始 384 维 LSM-2 |
| **融合 vs 单模型 (+Demo)** | `fusion_late_lsm2_xgb_v2_demo` | `xgb_v2_full_demo` | **+0.0197** [+0.0104, +0.0294] | **严格 > 0** | 19W / 9T / 4L | 对称加人口学后，融合仍显著优于纯 V2+Demo |
| **融合 vs 单模型 (+Demo)** | `fusion_late_lsm2_xgb_v2_demo` | `lsm2_official_demo` | **+0.1105** [+0.0890, +0.1326] | **严格 > 0** | 27W / 0T / 5L | 显著优于 LSM-2+Demo（含 Medical `+0.0325` 严格 > 0） |
| **分类头效应 (No-Demo)** | `lsm2_xgb_pca50` | `lsm2_official` | **+0.0188** [+0.0033, +0.0352] | **严格 > 0** | 14W / 0T / 18L | 非线性 XGB 头显著提升 LSM-2（Body `+0.0575`） |
| **分类头效应 (No-Demo)** | `lsm2_xgb_raw384` | `lsm2_official` | **+0.0210** [+0.0063, +0.0372] | **严格 > 0** | 22W / 0T / 10L | 无 PCA 压缩进一步升至 `+0.1728`（Mental 达 `+0.0309`） |
| **分类头效应 (+Demo)** | `lsm2_xgb_pca50_demo` | `lsm2_official_demo` | **+0.0328** [+0.0156, +0.0506] | **严格 > 0** | 17W / 0T / 15L | 树头捕捉了 LSM-2 表征与人口学的非线性交互 |
| **同款 XGB 头特征对比** | `xgb_v2_full` | `lsm2_xgb_raw384` | **+0.0781** [+0.0558, +0.1018] | **严格 > 0** | 22W / 0T / 10L | 拉平分类头后 V2 仍占约 76% 主导优势（Mental 持平） |
| **同款 XGB 头 (+Demo)** | `xgb_v2_full_demo` | `lsm2_xgb_pca50_demo` | **+0.0639** [+0.0408, +0.0880] | **严格 > 0** | 21W / 0T / 11L | +Demo 同非线性头下 V2 依然显著领先 |
| **剔除 `sp_stat_N_*` 代理** | `xgb_v2_full_no_n` | `xgb_v2_full` | **-0.0008** [-0.0097, +0.0062] | 无统计差异 | 16W / 0T / 16L | 去除全部 14 列天数计数无性能损失（`age` 反升至 `0.6379`） |
| **无天数 V2 vs 全历史 LSM-2** | `xgb_v2_full_no_n` | `hfref_lsm2` | **+0.0870** [+0.0655, +0.1088] | **严格 > 0** | 23W / 0T / 9L | 纯生理 V2 仍全面显著领先（含 Medical `+0.0294` 严格 > 0） |

![Stage 4 Controls and Paired Bootstrap Significance](results/openmhc_xgb_opt/figures/fig5_stage4_controls_and_paired_ci.png)

**Stage 4 解耦结论汇总**：
1. **“LSM-2 + V2 融合优于单一任意一个”在统计意义上已成立**：无论纯穿戴还是 `+Demo` 口径、无论特征级融合还是晚期融合、无论对标全历史 `hfref_lsm2`、线性探针 `lsm2_official` 还是同头 `lsm2_xgb_raw384`，融合的 32 任务 Overall 配对 95% CI 全部严格大于 `0`。在分域层面，融合相对 `xgb_v2_full` 的严格显著增量主要集中在 Demographics、Body 与 Sleep，而在样本更少、事件率更低的 Mental 与 Medical 领域呈现正向点估计（`+0.0039` 至 `+0.0204`，95% CI 跨零）；相对 `LSM-2` 则在 Medical 领域也严格大于 `0`（`+0.0287` 至 `+0.0479`）。
2. **线性探针确实低估了 LSM-2，但仅解释了约四分之一的差距**：将 `LSM-2 (k<=5d)` 的头换为同款 `TunedCVXGB`（且允许 `colsample_bytree=0.80` 适配稠密嵌入）后，总体分由 `+0.1569` 升至 `+0.1671`（PCA-50）与 `+0.1728`（原始 384 维，甚至超过全历史线性探针 `+0.1647`），其中 `WeightKilograms` 跃升至 `0.8040`、Mental 在原始 384 维下达到单模型最高的 `+0.0309`；但在拉平分类头后，`xgb_v2_full`（`+0.2236`）对 `lsm2_xgb_raw384`（`+0.1728`）仍保有 `+0.0508` 的绝对分差（配对 `+0.0781`），说明约 **24%** 差距来自线性探针容量限制，约 **76%** 来自跨通道物理耦合、精准佩戴掩码与跨日节律统计表征本身。
3. **V2 优势与有效天数代理 `sp_stat_N_*` 无关**：彻底删除上游 495 特征中遗留的全部 14 列 `sp_stat_N_*` 后，`xgb_v2_full_no_n` 保持 `+0.2225`（配对差 `-0.0008` [-0.0097, +0.0062]），在 `age`（`0.6276 → 0.6379`）、`BMI_values`（`0.7711 → 0.7752`）、`Diabetes`（`0.1784 → 0.1918`）与 `framingham_risk`（`0.3563 → 0.3616`）上反而小幅上升，验证了生理特征的干净有效性。

---

## 4. 分阶段增益归因、机制解释与逐任务对照

### 4.1 逐阶段增益拆解（纯穿戴口径）
1. **Stage 1（`+0.1261 → +0.1568`，`+0.0307`）—— 修正过拟合与序数平衡即追平 LSM-2**：
   - `xgb_v2_full` 的 32 项任务早停树数中位数仅 **`85.2` 棵**（最小 `16.4` 棵如 `Congenital Heart`，最大 `537.4` 棵为 `age`），远低于上游硬编码的 `1,000` 棵。中小样本任务直接受益最大：`SystolicBloodPressure`（`0.1217 → 0.2046`，`+0.0828`）、`CAD`（`0.0874 → 0.1534`，`+0.0660`）、`vigorous_act`（`0.1552 → 0.2160`）、`Hdl`（`0.0538 → 0.1111`）、`Diabetes`（`0.0823 → 0.1102`）。
   - 序数平衡开关使 Mental 领域由 `-0.0640` 跃升至 `+0.0036`（`feel_worthwhile2` 从 `0.0044` 升至 `0.1170`、`feel_worthwhile4` 从 `0.0616` 升至 `0.1283`、`satisfiedwith_life` 从 `0.1192` 升至 `0.1630`）。
   - 剔除 126 维高缺失 ARIMA/CC（`xgb_tuned_no_arima_cc`）使 Medical 领域从 `-0.0095` 翻正为 `+0.0087`；在完整 V2 上对比 `xgb_v2_full`（`+0.2236`）与保留该 126 列的 `xgb_v2_plus_all_off`（`+0.2209`）也一致验证剔除高缺失列更干净。
2. **Stage 2 M1（`+0.1578 → +0.2056`，`+0.0478`，最大单模块跃升）—— 跨通道物理比值与分钟级混合 OLS**：
   - Body 领域由 `+0.1834` 飙升至 **`+0.3285`**（`+0.1451`）：`WeightKilograms`（`0.6604 → 0.8027`，超过全历史 LSM-2 的 `0.7703`）、`BMI_values`（`0.6323 → 0.7573`，超过 LSM-2 `0.7064`）、`BMI_categories`（`0.4539 → 0.6160`）。
   - **关键科学边界说明**：`watch_energy / watch_distance` 与 `watch_energy ~ steps + dist + hr` 预测值对体重/BMI 的强预测力，同时来自**生物力学代谢成本（能耗正比于体重）**和 **Apple Watch 活动能量内部包含用户体重标定参数**两重机制。但 M1 的价值并不局限于体重反演——在非体重相关指标上同样大幅拉升：`SystolicBloodPressure`（`0.2046 → 0.2590`）、`Hdl`（`0.1111 → 0.1716`）、`TotalCholesterol`（`0.0875 → 0.1616`）、`Diabetes`（`0.1102 → 0.1644`）、`age`（`0.5979 → 0.6171`）与 `BiologicalSex`（`0.9439 → 0.9572`）。
3. **Stage 2 M2（`+0.2056 → +0.2126`，`+0.0070`）—— 重建精确佩戴掩码、生理状态分层与真实 bout**：
   - Medical 领域跃升 `+0.0197`（`+0.0017 → +0.0214`），Mental 领域由 `+0.0136` 升至 `+0.0258`；具体拉动 `Heart Failure or CHF`（`0.0174 → 0.1361`）、`PH`（`0.0874 → 0.2006`）、`WakeUpTime_categories`（`0.2265 → 0.2630`）、`blood_pressure_categories`（`0.1482 → 0.1912`）与 `satisfiedwith_life`（`0.1633 → 0.2187`）。
4. **Stage 2 M3（`+0.2126 → +0.2236`，`+0.0110`）—— 圆周作息修复、日内动力学与去非佩戴 FPCA**：
   - Sleep & Lifestyle 领域大幅跳升 **`+0.0384`**（`+0.1139 → +0.1523`，超越全历史 LSM-2 的 `+0.1396`），`GoSleepTime_categories`（`0.2183 → 0.2505`）、`work`（`0.9053 → 0.9191`）、`Diabetes`（`0.1522 → 0.1784`）、`framingham_risk`（`0.3339 → 0.3563`）、`age`（`0.6206 → 0.6276`）和 `SystolicBloodPressure`（`0.2666 → 0.2721`）同步创高。
5. **Stage 3 融合机制（`+0.2236 → +0.2381` 无人口学；`+0.2367 → +0.2508` 含人口学）**：
   - 在 `fusion_late_lsm2_xgb_v2` 的 32 项任务中，由 5 折 OOF 自动选出的 XGBoost 权重 `w_xgb` 均值 `0.77`（中位数 `0.80`），在 `satisfiedwith_life`（`0.20`）、`Hypertension`（`0.50`）、`SystolicBloodPressure`（`0.60`）、`WeightKilograms`（`0.60`）、`BMI_values`（`0.60`）、`sleep_diagnosis1`（`0.60`）上给 `LSM-2` 分配了 40%-80% 的实质权重，说明 ViT-1D 10 分钟块自注意力捕捉的细粒度日内形态模式与显式统计/物理特征形成互补。
   - **说明**：Stage 3 中的 `lsm2_official` 采用本机 `k<=5d` 抽样嵌入（占全历史 1.8% 天数，恢复全历史 95.2% 性能），若替换为全历史 `LSM-2` 嵌入，融合与 `LSM-2 + demo` 仍有约 `0.005-0.008` 的潜在上行空间，不改变“优化 XGBoost 单模型已反超全历史 LSM-2、且融合最优”的主结论。

![Per-Task Gains Across All 32 Tasks](results/openmhc_xgb_opt/figures/fig3_per_task_gains.png)

### 4.2 代表性任务指标全览（完整 32 项见 [`per_task_metrics.csv`](results/openmhc_xgb_opt/per_task_metrics.csv)）

| 领域 | 任务（指标） | `Linear` (+Demo) | `hfref_xgboost` | `hfref_lsm2` (全历史) | `xgb_v2_full` (无Demo) | `fusion_late` (无Demo) | `lsm2_demo` (`k<=5d`) | `xgb_v2_demo` | `fusion_late_demo` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Demo | `age` (Pearson $r$) | 0.2842 | 0.5874 | 0.5560 | **0.6276** | **0.6452** | 0.5415 | 0.6276 | **0.6452** |
| Demo | `BiologicalSex` (AUPRC) | 0.8765 | 0.9399 | 0.9310 | **0.9582** | **0.9582** | 0.9308 | 0.9582 | **0.9582** |
| Body | `WeightKilograms` ($r$) | 0.3393 | 0.6572 | 0.7703 | **0.8096** | **0.8323** | 0.7652 | 0.8096 | **0.8323** |
| Body | `BMI_values` ($r$) | 0.3169 | 0.6182 | 0.7064 | **0.7711** | **0.7843** | 0.6994 | 0.7711 | **0.7843** |
| Body | `BMI_categories` ($\rho$) | 0.3376 | 0.4590 | 0.5560 | **0.6276** | **0.6379** | 0.5448 | 0.6276 | **0.6379** |
| Body | `SystolicBloodPressure` ($r$) | 0.1637 | 0.1177 | 0.2552 | **0.2721** | **0.2902** | 0.2724 | 0.2605 | 0.2864 |
| Body | `Hdl` ($r$) | 0.1383 | 0.0656 | 0.0649 | **0.1716** | 0.1660 | 0.1581 | 0.1758 | **0.1867** |
| Body | `TotalCholesterol` ($r$) | 0.0139 | 0.0683 | 0.1616 | **0.1658** | 0.1755 | 0.1675 | 0.1749 | **0.1914** |
| Sleep | `WakeUpTime_categories` ($\rho$) | 0.1263 | 0.1596 | 0.2131 | **0.2612** | 0.2612 | 0.2369 | **0.2712** | **0.2712** |
| Sleep | `GoSleepTime_categories` ($\rho$) | 0.1000 | 0.2183 | 0.2102 | **0.2505** | 0.2472 | 0.2337 | **0.2509** | **0.2509** |
| Mental | `feel_worthwhile2` ($\rho$) | 0.1443 | 0.0044 | 0.1383 | **0.1472** | 0.1598 | 0.1447 | 0.1708 | **0.1906** |
| Mental | `feel_worthwhile3` ($\rho$) | 0.0876 | 0.0843 | 0.1545 | **0.1802** | **0.1802** | 0.1095 | 0.1704 | 0.1703 |
| Mental | `satisfiedwith_life` ($\rho$) | 0.2073 | 0.1192 | 0.1679 | 0.1850 | 0.1681 | 0.1989 | 0.1825 | **0.2168** |
| Medical | `Diabetes` (AUPRC) | 0.1270 | 0.0881 | 0.1369 | **0.1784** | 0.1672 | 0.1812 | **0.2492** | 0.2309 |
| Medical | `Hypertension` (AUPRC) | 0.5779 | 0.5043 | 0.4506 | 0.5137 | 0.5102 | 0.5842 | 0.5711 | **0.5963** |
| Medical | `cardiovascular_disease` (AUPRC) | 0.3666 | 0.3058 | 0.2699 | 0.3074 | 0.3180 | 0.3474 | 0.3514 | **0.3700** |
| Medical | `sleep_diagnosis1` (AUPRC) | 0.2689 | 0.2823 | 0.3428 | 0.3181 | 0.3438 | **0.3861** | 0.3506 | 0.3782 |
| Medical | `Heart Failure or CHF` (AUPRC) | 0.0350 | 0.0178 | 0.0876 | **0.1379** | **0.1458** | 0.0674 | 0.1424 | 0.1424 |
| Medical | `framingham_risk` ($r$) | 0.1805 | 0.3274 | 0.3269 | **0.3563** | **0.3824** | 0.3179 | 0.3563 | **0.3824** |

### 4.3 亚组公平性与早停诊断

在 Age `<40` / `>=40` / Male / Female 四个亚组上，优化后的 XGBoost 与融合模型未出现亚组退化：`xgb_v2_full` 最差亚组技能分 $S_{\text{worst}} = +0.1973$，大幅高于 `hfref_lsm2`（`+0.1482`）与 `hfref_xgboost`（`+0.0963`）；`fusion_feat_lsm2_xgb_v2` 与 `fusion_feat_lsm2_xgb_v2_demo` 分别达到 **`+0.2155`** 与 **`+0.2147`**。

![Subgroup Fairness and Early Stopping Diagnostics](results/openmhc_xgb_opt/figures/fig4_fairness_and_diagnostics.png)

### 4.4 核心特征重要性（训练集 Gain 归因验证）

在 `train` 集上检验 `xgb_v2_full` 代表任务的分裂增益（Gain）前排特征，各模块贡献与生理机制高度吻合：
- **`WeightKilograms` / `BMI_values`**：前 5 位全部由 M1 跨通道能耗比主导（`m1_min_e_per_dist_p50_p50`、`m1_min_e_per_step_p50_p50`、`m1_min_e_per_dist_walk_p50_p50`、`m1_ols_act_e_s_pred80`），在非手表侧 `m1_iphone_speed_p90_p50` 进入 BMI 前 6。
- **`SystolicBloodPressure`**：M1/M2/M3 三模块共同占据前 5（`m1_energy_per_step_p50`、`m3_watch_energy_circ_consistency_R`、`m3_prof_sleep_asleep_blk4`、`m2_hr_p25_p50`、`m2_hr_workout_p50_p50`），综合反映代谢负荷、昼夜节律规律性、睡眠分布与静息/运动心率。
- **`Diabetes`**：前排集中在 `m1_energy_per_step_p50`、`m3_wm_hr_cosinor_acrophase`（去非佩戴心率昼夜峰相位）、`m1_min_hros_p50_p50`（分钟对齐心率步数比）、`m1_iphone_stride_p50_p50` 与 `m2_energy_light_p50_p50`。
- **`Hdl`**：首位为 `m3_wfpca_energy_per_step_1`（去非佩戴 24h 单位步数能耗主成分），并结合 `m2_watch_act_mean_bout_p50`（连续活动段均长）。
- **`age`**：除上游保留的佩戴天数统计列 `sp_stat_N_watch_hr_p5` 外，第 2、3、5、6 位依次为 **`m2_hr_workout_p50_p50`**、**`m2_hr_workout_p90_p50`**（直接对应随年龄递减的运动峰值心率生理规律）、`m2_hr_rest_awake_std_p50` 与 `m3_wm_hr_cosinor_mesor`。

---

## 5. 可复现脚本与交付产物清单

- **单遍特征抽取脚本**：[`scripts/openmhc_xgb_extract.py`](../scripts/openmhc_xgb_extract.py)（产出官方 495 维与 V2 M1/M2/M3 281 维特征表至 `.local/openmhc-repro/xgb_opt/`）
- **四阶段训练、2×2 人口学与融合评测脚本**：[`scripts/openmhc_xgb_experiments.py`](../scripts/openmhc_xgb_experiments.py)
- **图表生成脚本**：[`scripts/openmhc_xgb_plot.py`](../scripts/openmhc_xgb_plot.py)
- **结构化审计与图表资产**：[`docs/results/openmhc_xgb_opt/`](results/openmhc_xgb_opt/)（含 `summary.json`、`skill_scores_vs_linear.csv`、`skill_scores_vs_hfref_xgboost.csv`、`skill_scores_vs_linear_nodemo.csv`、`paired_comparisons.csv`、`avg_rankings_all.csv`、`per_task_metrics.csv`、`subgroup_fairness.csv` 及 `figures/fig1` 至 `fig5` 的 300-DPI PNG/SVG）。

一键复现命令：
```powershell
.\.local\openmhc-venv\Scripts\python.exe scripts\openmhc_xgb_extract.py --workers 4
.\.local\openmhc-venv\Scripts\python.exe scripts\openmhc_xgb_experiments.py --stages val_lsm2 stage0 stage1 stage2 stage3 stage4 score --n-boot 1000
.\.local\openmhc-venv\Scripts\python.exe scripts\openmhc_xgb_plot.py
```

---

## 6. 参考文献与参考资料明细

1. Schuetz, N., Bai, Y., Pan, L., et al. (2026). *OpenMHC: Accelerating the Science of Wearable Foundation Models*. NeurIPS 2026; arXiv:2607.16235v4. https://arxiv.org/abs/2607.16235v4
2. AshleyLab/OpenMHC 官方公共代码库（v1.0.0，MIT 协议，commit `ec371325ef12e778237147c409ed9dc05c238f3b`）：https://github.com/AshleyLab/OpenMHC
3. OpenMHC Hugging Face 榜单基质与官方发布模型：`MyHeartCounts/OpenMHC-leaderboard-data`、`MyHeartCounts/openmhc-lsm2-daily`，https://huggingface.co/MyHeartCounts
4. Frank, E., & Hall, M. (2001). *A Simple Approach to Ordinal Classification*. ECML 2001, LNCS 2167, pp. 145-156.
5. Van Someren, E. J. W., et al. (1999). *Bright light therapy: Improved sensitivity to its effects on rest-activity rhythms in Alzheimer patients by application of nonparametric methods*. Chronobiology International, 16(4), 505-518.
6. 本仓库前置三赛道复现报告：[OpenMHC 时序基础模型三赛道完整复现与机制分析报告](openmhc_tsfm_reproduction.md)
