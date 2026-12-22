# OpenMHC (NeurIPS 2026 / arXiv:2607.16235v4) 深度技术解析

> 本文档依据论文原文 [openmhc_2607.16235v4.pdf](../openmhc_2607.16235v4.pdf)（92 页，SHA-256 `ca782d282400a1169ccaa3357826c3c885193e33709f5fc7bc695ad0a3da16c9`）、官方评测与训练代码库 [AshleyLab/OpenMHC](https://github.com/AshleyLab/OpenMHC)（核对提交 `ec371325ef12e778237147c409ed9dc05c238f3b`，v1.0.0）以及研究训练代码库 [NarayanSchuetz/OpenMHC](https://github.com/NarayanSchuetz/OpenMHC)（核对提交 `87c9ce05e650599d159150694ce7e8591d09b697`）整理，并核对本机 `datasets/openmhc/data/` 实测数据规模与格式。

---

## 1. 论文基本信息与开源生态

| 项目 | 详情 |
| :--- | :--- |
| **标题** | OpenMHC: Accelerating the Science of Wearable Foundation Models |
| **发表/版本** | NeurIPS 2026；arXiv 推荐引用版本 `2607.16235v4`（2026-06-25 首版提交） |
| **核心团队** | Stanford University（Narayan Schuetz, Euan A. Ashley, Ehsan Adeli 等）、Imperial College London（Yuze Bai, Lianggang Pan, Kelly W. Zhang 等）、University of Washington / Google（Xin Liu, Akshay Paruchuri） |
| **公开基准代码库** | `https://github.com/AshleyLab/OpenMHC`（MIT 协议，含公共 API、Hydra CLI、Track 1/2/3 评测引擎、PyPOTS 插补与预测训练管线、LSM-2 与 WBM 模型实现） |
| **研究级训练代码库** | `https://github.com/NarayanSchuetz/OpenMHC`（含 LSM-2/WBM Lightning 预训练脚本、Chronos-2/Toto LoRA 微调脚本及 W&B Sweep 配置） |
| **模型权重与榜单** | Hugging Face 组织 `https://huggingface.co/MyHeartCounts`（BigScience OpenRAIL-M 协议，14 个 OpenMHC 模型发布包 + 榜单基质数据集 `MyHeartCounts/OpenMHC-leaderboard-data`） |
| **数据集发布** | Harvard Dataverse：Full v1.4（`doi:10.7910/DVN/XNBITM`，11,894 人）、XS v1.2（`doi:10.7910/DVN/RIKSK4`，5% 开发子集）；受 Stanford DUA 约束，仅限非商业科研 |
| **本地原文与文本** | PDF：[papers/openmhc_2607.16235v4.pdf](../openmhc_2607.16235v4.pdf)；提取全文：[papers/analyses/openmhc_raw.txt](openmhc_raw.txt) |

---

## 2. 数据集构建、通道定义与预处理口径

### 2.1 队列规模与边界
- **数据来源**：Stanford My Heart Counts（MHC）iOS ResearchKit 研究（2015 年 3 月至 2025 年 12 月，时间跨度约 13 年，原始总队列 16,993 人 / 超 8,000 万小时）。OpenMHC 发布其中同意广泛共享（broad consent）的 **11,894 名受试者**、**2,822,500 个受试者-天（participant-days）**，合计 **超过 6,700 万小时** 的 Apple HealthKit 被动传感器数据，以及 170 项关联变量（163 项自报问卷/行为变量 + 7 项稀疏 HealthKit 指标如 VO2max）。
- **数据类型澄清**：OpenMHC 的 19 个连续与事件通道全部为 iPhone 和 Apple Watch 导出的**分钟级派生指标**（步数、距离、爬楼、心率、活动能量、睡眠状态、10 类运动事件），**不包含原始 PPG / ECG / 加速度计波形**。心率通道（`watch_hr`）由手表光电容积脉搏波派生，与原始波形数据集（如 PulseDB、PPG-DaLiA、WildPPG）分属不同输入层级。
- **人群分布局限**：中位年龄 39 岁（IQR 30-52），男性占 77.1%，自报种族中白人占 82.4%（仅 31.7% 填报种族），主要位于美国（约 85%）、英国（约 14%）和中国香港（约 1%）；设备覆盖 14 代 iPhone 与 16 代 Apple Watch（92 个机型）。受试者流失率较高：中位贡献天数为 8 天，约 50% 少于 1 周，约 30% 超过 1 个月，13.1% 达到 1 年及以上（最长 10.7 年）。
- **隐私脱敏**：邮编替换为州/地区与三位邮编级 RUCA 编码；每位受试者全部时间戳施加独立的整周级随机平移（小于 1 年），保留个体内相对时间间隔与星期周期。

### 2.2 19 个传感器通道定义（Table 11）

每日分钟级矩阵形状为 $X^{\mathrm{min}}_{i,d} \in \mathbb{R}^{19 \times 1440}$（小时级为 $19 \times 24$，转置拼接缺失掩码后为 $24 \times 38$）：

| 索引 | 类别 | 通道名 | 类型 | 单位（分钟级） | 有效受试者数（未过滤） |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 0 | Activity（Phone） | `iphone_steps` | 连续 | steps/min | 11,631 |
| 1 | Activity（Phone） | `iphone_distance` | 连续 | m/min | 11,630 |
| 2 | Activity（Phone） | `iphone_flights` | 连续 | count/min | 2,752 |
| 3 | Activity（Watch） | `watch_steps` | 连续 | steps/min | 7,010 |
| 4 | Activity（Watch） | `watch_distance` | 连续 | m/min | 7,006 |
| 5 | Physiology（Watch） | `watch_hr` | 连续 | count/s（小时级/评估常称 bpm，需核对单位） | 7,020 |
| 6 | Physiology（Watch） | `watch_energy` | 连续 | cal/min | 6,993 |
| 7 | Sleep | `sleep_asleep` | 二值 | 0 / 1 | 2,704 |
| 8 | Sleep | `sleep_inbed` | 二值 | 0 / 1 | 2,784 |
| 9-18 | Workout（10 类） | Walking, Cycling, Running, Other, Mixed Cardio, Strength, Elliptical, HIIT, Functional Strength, Yoga | 二值 | 0 / 1 | 176-2,607 |

> 注：Table 11 中 `HeartRate` 单位标注为 `count/s`（约等于 bpm/60，见 Figure 14 纵轴 0.0-1.5），实际复现时须严格检查 `hourly_trajectory` 与 `daily_hf` 内的原始数值量纲。

### 2.3 清洗、佩戴时间过滤与官方划分（Appendix D）
1. **设备识别与主导源选择**：按四阶段启发式区分 iPhone / Apple Watch / ambiguous；同一设备类别每日仅保留记录条数最多的单一主导源，避免多设备重复计数。
2. **极值过滤与跨午夜切分**：剔除时区偏移不一致、负时长或超 24 小时记录；速率阈值包括步频 $\le 5\text{ steps/s}$、步行/跑步距离 $\le 10\text{ m/s}$、活动能量 $\le 250\text{ cal/s}$、心率 40-200 bpm。跨午夜记录按时长比例切分。
3. **非佩戴与缺失值语义**：连续通道若某受试者有数据天数占比 $<10\%$ 则全填 `NaN`；7 个连续通道同时为 0 或 `NaN` 超过 30 分钟记为非佩戴（non-wear）。
4. **基准质量过滤（保留日 Retained Day）**：
   - **佩戴时间过滤**：每日非佩戴分钟数 $\le 720$（即 $\ge 12$ 小时佩戴），剔除 59.0% 的受试者-天。
   - **低方差过滤**：剔除连续非零近常数异常天（步数/距离/能量方差阈值 1.0，心率阈值 $10^{-4}$），再剔除 1.8%。
   - **Zero-to-NaN 转换**：心率等于 0 置为 `NaN`；步数/距离/能量整天全 0 置为 `NaN`；单日总睡眠不足 3 小时时，睡眠通道中的 0 置为 `NaN`。
   - **保留周（Retained Week）**：连续 7 个日历日中至少包含 5 个保留日（WBM 专用输入门槛）。
5. **官方受试者级划分（`sharable_users_seed42_2026.json`，60% / 10% / 30%，零个体泄漏）**：

| 阶段 / Track | Train（人 / 样本） | Validation（人 / 样本） | Test（人 / 样本） |
| :--- | :---: | :---: | :---: |
| 全量发布队列（所有天） | 7,136 / 1,682,478 | 1,189 / 285,540 | 3,569 / 854,482 |
| 保留日（$\ge 12\text{ h}$ 佩戴 + 低方差） | 3,542 / 666,175 | 622 / 122,107 | 1,777 / 348,580 |
| **Track 1 预测**（32 任务合计人-任务对） | 61,797 对（单任务 544-3,429 人） | 10,592 对（100-606 人） | 30,999 对（276-1,730 人） |
| **Track 2A 插补**（验证/测试限 91 天/人） | 3,542 / 666,175 | 622 / 17,923 | 1,777 / 49,942 |
| **Track 2B 预测**（训练不限；验证/测试限 100 窗/人） | 1,621 / 596,047（限 100 索引为 83,510） | 289 / 16,061 | 827 / 43,563 |

---

## 3. 统一评测协议与核心指标（Appendix B / F.4 / G.1.4）

因为三大任务横跨连续回归、二值分类、序数分类以及量纲迥异的 19 个传感器通道，论文采用两项跨任务汇总指标：

1. **Skill Score（$S_j$，百分比，越高越好）**：相对固定基准模型 $b$ 的几何平均相对误差下降比例：
   $$S_j = 1 - \text{GeometricMean}\!\left(\operatorname{clip}\!\left(\frac{E_{r,j}}{E_{r,b}},\, \ell,\, u\right)\right), \quad \ell = 0.01,\; u = 100$$
   - Track 1 基准 $b$ = `Linear`（含年龄/性别/BMI）；主指标转为误差 $E = 1 - \text{Metric}$（二值用 AUPRC，序数用 Spearman $\rho$，连续用 Pearson $r$）。
   - Track 2A 基准 $b$ = `LOCF`；连续通道误差为受试者内池化 MAE，二值通道误差为 $\max(1 - \text{ROC AUC},\, 0.005)$，且在 Sleep（2 通道）和 Workout（10 通道）类内先做类内折叠（collapsed）再与 Activity（5 通道）、Physiology（2 通道）等权层级几何平均。
   - Track 2B 基准 $b$ = `Seasonal Naive`（前一日同时刻）；先在每个受试者、每个通道内求相对误差比并跨受试者几何平均得 $R_m^{(c)}$，再在 4 个类别（Activity / Physiology / Sleep / Workout）内几何平均，最后 4 类等权几何平均，防止 10 个 Workout 通道主导总分。
2. **Average Rank（$R$，越低越好）**：在各任务或各受试者内对参与比较的全部模型按误差升序排位（并列取平均），再按相同类别平衡层级算术平均；不依赖参考基线与截断阈值。
3. **不确定性与亚组报告**：以**受试者（participant）**为聚类抽样单元执行 1,000 次自助法（bootstrap）重采样，报告 95% 分位数区间；按性别（男/女）与年龄（$<40$ / $\ge 40$）分层计算最差亚组技能分 $S_{\text{worst}}$。
4. **缺失预测回退机制（Fallback）**：测试集绝不因模型能力限制而丢弃样本。Track 1 中 WBM 缺少有效周时回退到 `Linear`（发生率 62.7%）；Track 2A 缺失值回退至训练集 `Mean/Mode`；Track 2B 预测输出 `NaN` 时自动回退至 `Seasonal Naive` 并报告回退率。

---

## 4. 三大评测赛道、时序基础模型训练与论文核心结果

### 4.1 Track 1：健康与行为结局预测（32 任务，5 大领域）
- **输入与探针协议**：所有表征型模型（WBM、LSM-2、Chronos-2、Toto、MultiRocket）冻结编码器，对受试者所有有效时段表征取均值池化，在训练集拟合 **PCA-50** 降维后，接统一线性探针（二值 Logistic Regression、序数 Frank-Hall $K-1$ 二值阈值法、连续 OLS）。**仅 `Linear` 基线额外输入了年龄、性别、BMI 协变量**（与预测目标重合时剔除）。
- **核心模型与论文表 2 结果（测试集，0 = Linear 基线）**：

| 类别 | 模型 | 输入分辨率与上下文 | $R\downarrow$ | $S\uparrow$ (%) | $S_{\text{worst}}\uparrow$ (%) | Demo | Medical | Vitals | Mental | Sleep/Life |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 传统/统计 | **XGBoost**（495 特征） | 分钟级全历史 | 3.65 | +12.3 | +9.6 | **+47.1** | -1.8 | +16.8 | -6.7 | +6.2 |
| 传统/统计 | **MultiRocket** | 小时级日段（6,216 核→PCA50） | 3.53 | +8.1 | +5.6 | +27.7 | -4.8 | +9.2 | +1.6 | +6.9 |
| 传统/统计 | **Linear**（参考，含人口学） | 小时级均值/标准差 + 人口学 | 4.71 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 监督神经 | **GRU-D** | 小时级日段（端到端） | 5.19 | +3.6 | +0.6 | +19.6 | -4.1 | +10.4 | -7.1 | -0.6 |
| **通用 TSFM** | **Chronos-2 (FT)** | 小时级（微调后末层 768d 均池） | 5.88 | -3.3 | -4.1 | +10.8 | -9.4 | -15.6 | -2.9 | +0.9 |
| **通用 TSFM** | **Toto (FT)** | 小时级（微调后末层 768d 均池） | 6.23 | -5.5 | -7.5 | +1.0 | -8.8 | -11.5 | -6.8 | -1.5 |
| **穿戴基模** | **LSM-2\***（ViT-1D MAE） | 分钟级单日（384d→PCA50） | **2.43** | **+16.5** | **+14.8** | +41.1 | -1.3 | **+27.0** | **+1.6** | **+14.0** |
| **穿戴基模** | **WBM\***（Bi-Mamba2） | 小时级周段（256d，62.7% 回退） | 4.40 | +5.3 | +2.3 | +23.8 | -2.6 | +8.8 | -2.6 | -0.7 |

- **关键消融发现（Appendix E.5）**：在 WBM 无需回退的 620 人匹配子集上，LSM-2（+24.5%）和 XGBoost（+19.4%）仍明显高于 WBM（+13.5%）。将 LSM-2 预训练人群限制为与 WBM 相同后，技能分从 +24.5% 降至 +16.6%；进一步把 LSM-2 输入从**分钟级降采样为小时级**后，技能分大幅跌至 **+4.5%**。这表明**细粒度分钟级时间分辨率**是 LSM-2 在健康表征任务上领先的最大单一因素。另外，面向预测目标微调的通用 TSFM（Chronos-2、Toto）直接做静态健康探针表现不及基线（-3.3%、-5.5%）。

### 4.2 Track 2A：多变量分钟级插补（6 种真实缺失场景）
- **六类掩码**：
  - **结构性掩码（Tier 1，连续+二值）**：`random_noise`（30 分钟分块，掩码率 0.5）、`temporal_slice`（30-60 分钟全通道连续断流，掩码率 0.25）、`signal_slice`（随机整通道 50% 或整设备 iPhone/Watch 丢失）。
  - **语义性掩码（Tier 2，仅评分连续通道）**：`sleep_gap`（睡眠时段屏蔽非睡眠通道）、`workout_gap`（运动时段屏蔽手表心率与活动能量）、`intensity_failure`（心率连续 $\ge 5$ 分钟 $>160$ bpm 时屏蔽手表心率与活动能量）。
- **核心模型与论文表 3 结果（测试集，0 = LOCF 基线）**：

| 范围 | 模型 | $R\downarrow$ | $S\uparrow$ (%) | $S_{\text{worst}}\uparrow$ (%) | Activity | Physio | Sleep | Workout | Semantic |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 单日（1,440 min） | **LSM-2** | **3.6** | **+61.4** | **+59.4** | +40.0 | **+31.4** | **+90.0** | **+94.9** | **+30.2** |
| 单日 | Linear 插值 | 6.4 | +21.5 | +20.0 | +4.5 | +9.8 | +62.6 | +56.5 | -0.8 |
| 单日 | BRITS（PyPOTS） | 7.1 | +6.8 | +0.4 | +18.8 | -28.5 | +39.0 | +28.0 | -5.7 |
| 单日 | LOCF（参考） | 7.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 单日 | DLinear（PyPOTS） | 7.4 | -5.7 | -11.5 | +29.3 | -5.1 | -11.1 | +58.2 | -45.9 |
| 单日 | FEDformer（PyPOTS） | 10.4 | -53.7 | -64.1 | +28.9 | -14.6 | -214.6 | -53.7 | -67.7 |
| 单日 | TimesNet（PyPOTS） | 10.0 | -66.0 | -79.1 | +9.6 | -18.6 | -216.2 | +0.4 | -103.2 |
| 长上下文（7 天） | **LSM-2-Sparse (7-day)** | **3.2** | **+64.7** | **+63.1** | +41.0 | **+34.6** | **+92.2** | **+95.7** | **+34.6** |
| 长上下文（7 天） | LSM-2 (7-day dense, 表 32) | 5.5 | +46.9 | — | — | — | — | — | — |
| 长上下文（7 天） | DLinear (7-day) | 8.6 | -28.3 | -36.7 | +19.9 | -2.7 | -40.0 | +22.9 | -69.5 |

- **关键掩码消融（Appendix F.6，Table 35）**：默认 PyPOTS 训练仅采用点级随机掩码（r=0.2），改为 10 分钟随机分块掩码（r=0.5）训练后，DLinear 插补技能分从 -9.8% 跃升至 **+35.0%**，BRITS 从 +6.8% 跃升至 **+49.0%**；但二者仍低于单日 LSM-2（+61.4%）。

### 4.3 Track 2B（代码内称 Track 3）：未来 24 小时多变量预测
- **任务定义**：基于小时级受试者轨迹，以午夜为起点滚动预测未来 $H=24$ 小时全部 19 通道。目标日必须为有效保留日，且过去 7 天中至少有 3 天为有效日（`H_7_3`）；验证/测试集每名受试者最多抽样 100 个窗口（`S_100`），训练集不设上限（596,047 窗）。所有神经/基础模型使用 336 小时（14 天）上下文输入（Chronos-2 与 Toto 支持长上下文，微调阶段同样使用 336 小时窗口）。
- **核心模型与论文表 4 结果（测试集 827 人 / 43,563 窗，0 = Seasonal Naive）**：

| 类别 | 模型 | $R\downarrow$ | $S\uparrow$ (%) | $S_{\text{worst}}\uparrow$ (%) | Activity | Physio | Sleep | Workout |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 统计基线 | Seasonal Naive（参考） | 7.72 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 统计基线 | AutoARIMA（单变量 336h） | 7.64 | +5.9 | +2.0 | -1.8 | -9.0 | +7.0 | +24.0 |
| 统计基线 | AutoETS（单变量 336h） | 7.07 | +14.3 | +10.2 | +0.6 | -26.8 | +37.6 | **+31.4** |
| 从头训练神经 | MixLinear（PyPOTS） | 5.68 | +29.2 | +27.1 | +23.4 | +13.4 | +64.6 | -7.2 |
| 从头训练神经 | **DLinear**（PyPOTS） | 4.63 | +35.9 | +33.1 | +25.0 | +16.5 | **+71.5** | +5.5 |
| 从头训练神经 | **SegRNN**（PyPOTS） | 4.35 | +34.6 | +33.4 | +25.4 | +20.8 | +68.2 | +2.5 |
| **通用 TSFM** | Toto（Zero-Shot） | 5.49 | +26.8 | +24.1 | +29.2 | +6.8 | +50.5 | +11.9 |
| **通用 TSFM** | Toto（LoRA FT） | 4.68 | +30.9 | +28.7 | +29.5 | +26.1 | +46.1 | +18.8 |
| **通用 TSFM** | **Chronos-2（Zero-Shot）** | 4.17 | +36.4 | +33.8 | +30.5 | +26.5 | +62.3 | +14.8 |
| **通用 TSFM** | **Chronos-2（LoRA FT）** | **3.56** | **+37.6** | **+34.6** | **+30.7** | **+26.9** | +63.9 | +17.0 |

- **通道级细节（Table 50 & Table 51）**：Chronos-2 零样本在心率（+28.9%）和活动能量（+24.0%）上已大幅超越所有从头训练神经网络（DLinear 心率 +12.3%、SegRNN +17.4%）；LoRA 微调把 Chronos-2 进一步推至心率 +29.2%、能量 +24.5%、总体 +37.6%。Toto 零样本在心率上严重失灵（-8.7%），微调后跃升至 +27.5%。DLinear 在 Sleep 通道（Asleep +69.5%、InBed +73.4%）领先所有模型。

---

## 5. 时序与穿戴基础模型架构与训练超参汇总

### 5.1 LSM-2（ViT-1D Masked Autoencoder + AIM，Appendix F.7.1）
- **分块与 Token**：输入 $19 \times 1440$，patch size $p=10$ 分钟，每通道 144 个 patch，全天共 $N_{\mathrm{day}} = 19 \times 144 = 2,736$ 个 token；采用 2D 正弦位置编码（通道维 + 日内时间维各占一半）。
- **编解码结构**：Encoder 为 12 层 ViT（$d_{\mathrm{enc}}=384$，6 头）；Decoder 为 4 层 Transformer（$d_{\mathrm{dec}}=256$，4 头）；MLP 扩展比 4.0。
- **自适应与继承掩码（AIM）**：将真实缺失 patch 记为继承掩码 $M^I_i$，再等概率叠加随机（$r=0.5$）、时间切片（50% 时间步全通道）或传感器切片（50% 通道全时段）人工掩码 $M^A_i$。通过优先级分数 $s_i = 100(M^I_i \lor M^A_i) + \epsilon_i$ 物理丢弃 50% token（$\rho=0.5$），剩余仍被掩码的 token 在注意力中置 $-\infty$。
- **混合重建损失**：仅在 $M^A_i=1 \land M^I_i=0$ 位置计算；连续通道（0-6）用 MSE（心率通道仅在非零分钟计算），二值通道（7-18）用 BCEWithLogits，各通道等权。
- **论文超参与算力（Table 5 & Table 37）**：AdamW，`lr=2.447e-4`，`wd=1.500e-3`，`batch_size=16`，Cosine 调度，25 epochs，666,175 个日样本，**1× A100 40GB 耗时约 45 GPU-h**。
- **LSM-2-Sparse（7 天）**：冻结单日编码器，4 层解码器交替执行日内注意力（2,736 tokens）与跨日 120 分钟窗口注意力（$7 \times 19 \times 12 = 1,596$ tokens，配合日历偏移 RoPE），50 epochs，`lr=2.12e-4`。

### 5.2 WBM（双向 Mamba-2 对比编码器，Appendix E.3.5）
- **结构**：输入周张量 $168 \times 38$（19 小时值 + 19 掩码），2 层 MLP（h=64→d=256）+ 4 层双向 Mamba-2（8 头，FFN 4×）+ 掩码均值池化（256d）+ 线性投影（128d L2 归一化）。
- **目标**：时间步随机丢弃（$p_{\mathrm{drop}}=0.223$）构造双视图，对称 InfoNCE（$\tau=0.2$）+ 平方距离 KoLeo 正则（$\lambda=0.689$）。
- **算力与平台约束**：83,889 个有效周，1× 80GB GPU 约 3 GPU-h / 20 epochs；**强依赖 CUDA `mamba-ssm` 算子，无法在无 NVIDIA GPU 的设备上原生运行**。

### 5.3 Chronos-2（编码器式多变量 TSFM + LoRA，Appendix G.2.4）
- **基座**：`amazon/chronos-2`（Transformer 编码器 + 分组注意力 Group Attention，原生支持多变量交互与缺失值，最大上下文 8,192）。
- **论文 LoRA 微调配方（Table 48 & `run_foundational_model_finetuning.py`）**：
  - `finetune_mode="lora"`，`r=16`，`lora_alpha=16`，`lora_dropout=0.0`，目标模块 `["self_attention.q", "self_attention.v", "self_attention.k", "self_attention.o", "output_patch_embedding.output_layer"]`。
  - 输入 `n_steps=336`（最小上下文 168），`prediction_length=24`，`lr=4.65e-5`，`batch_size=760`（按单通道行计，相当于 40 个 19 通道多变量样本/batch），25 epochs。
  - 评估时将 LoRA 合并回主权重（`tools/forecasting/merge_chronos_lora.py`）以 `Chronos2Pipeline.from_pretrained` 加载；论文在 1× A100 80GB 上全测试集推理约 1 GPU-h，基础模型微调（含 sweep）最高可达 1,000 GPU-h。

### 5.4 从头训练的神经预测模型（PyPOTS，Appendix G.2.2，Tables 44-46）

| 模型 | 关键架构超参 | 论文选定 `lr` | 论文选定 `batch_size` | 论文训练轮数 / 早停 |
| :--- | :--- | :---: | :---: | :---: |
| **DLinear** | `n_steps=336`, `n_pred_steps=24`, `moving_avg_window_size=301`, `individual=False`, `d_model=64` | `3.686e-4` | 512 | 30 epochs / patience 10 |
| **MixLinear** | `n_steps=336`, `n_pred_steps=24`, `period_len=6`, `lpf=2`, `alpha=0.5`, `rank=2` | `2.214e-4` | 1024 | 30 epochs / patience 10 |
| **SegRNN** | `n_steps=336`, `n_pred_steps=24`, `seg_len=12`, `d_model=64`, `dropout=0.1` | `2.025e-3` | 256 | 30 epochs / patience 10 |

> 关键预处理细节：三者均使用**仅在训练集拟合的通道级 `StandardScaler`** 标准化，推理时通过发布包中的 `standard_scaler_stats.json` 反变换回原始物理单位。`mhc-forecast-train` 支持对不足 336 小时的短历史窗进行左端 `NaN` 填充（`include_short_history=True`），使训练与评测分布一致。

---

## 6. 对 Watch_LSM 复现与研发的直接启示

1. **输入层级差异决定模型选型**：OpenMHC 是分钟/小时级多模态行为与生理派生指标，LSM-2 的核心优势来自 10 分钟精细分块 + AIM 真实缺失感知掩码，这与 Watch_LSM 在原始 PPG 波形上的结论形成互补——跨时间尺度的表征不能简单互替。
2. **评测严谨度标杆**：OpenMHC 的受试者级严格隔离、受试者级 cluster bootstrap、类别平衡几何平均 Skill Score 以及非静默 NaN 回退率报告，均可直接复用于本仓评测。
3. **本机（TU-LAPTOP，无 NVIDIA CUDA）复现边界与策略**：
   - **可严格全量复现（训练 + 官方全测试集评测）**：Track 2B 的 `Seasonal Naive`、从头训练的 `DLinear` / `MixLinear` / `SegRNN`（及对比官方 HF 发布权重），以及 Track 1 的 `Linear`、`MultiRocket` 与冻结表征线性探针。
   - **基础模型微调与预训练复现（需按实测吞吐透明界定预算）**：`Chronos-2` Zero-Shot 与官方 LoRA 权重评测、本机 `Chronos-2` LoRA 微调训练，以及 `LSM-2`（ViT-1D MAE + AIM）预训练与 Track 2A / Track 1 评测。受限于本机无 A100/H100 GPU（Intel Core Ultra 5 125H + Intel Arc iGPU），所有在缩减训练步数/样本规模下自训的模型均须单独标注训练预算并与官方发布权重分开报告，避免把局部/低预算复现混同于论文全量 45-1,000 GPU-h 算力下的上限表现。
   - **明确无法在本机原生运行的项**：`WBM`（依赖 CUDA `mamba-ssm` 算子）；`Toto`（官方要求独立旧版依赖栈且 43k 窗推理需 33 A100 GPU-h）。

---

## 7. 参考资料明细

1. Schuetz, N., Bai, Y., Pan, L., et al. (2026). *OpenMHC: Accelerating the Science of Wearable Foundation Models*. NeurIPS 2026; arXiv:2607.16235v4. URL: https://arxiv.org/abs/2607.16235v4 （PDF 已保存至 [papers/openmhc_2607.16235v4.pdf](../openmhc_2607.16235v4.pdf)）
2. AshleyLab/OpenMHC 官方公共仓库（v1.0.0，提交 `ec371325ef12e778237147c409ed9dc05c238f3b`）：https://github.com/AshleyLab/OpenMHC
3. NarayanSchuetz/OpenMHC 研究级训练仓库（提交 `87c9ce05e650599d159150694ce7e8591d09b697`）：https://github.com/NarayanSchuetz/OpenMHC
4. OpenMHC Hugging Face 模型权重与榜单数据（NeurIPS 2026 固定修订）：https://huggingface.co/MyHeartCounts 、https://huggingface.co/datasets/MyHeartCounts/OpenMHC-leaderboard-data
5. OpenMHC Harvard Dataverse 数据集发布页：Full v1.4 https://doi.org/10.7910/DVN/XNBITM ；XS v1.2 https://doi.org/10.7910/DVN/RIKSK4
6. Xu, M. A., Narayanswamy, G., et al. (2025). *LSM-2: Learning from Incomplete Wearable Sensor Data*. Google Research（论文引用 [83]）.
7. Erturk, E., et al. (2025). *Beyond Sensor Data: Foundation Models of Behavioral Data from Wearables (WBM)*. Apple（论文引用 [26]）.
8. Ansari, A. F., et al. (2025). *Chronos-2: From Univariate to Universal Forecasting*. Amazon（论文引用 [9]）.
9. Cohen, B., et al. (2025). *This Time is Different: An Observability Perspective on Time Series Foundation Models (Toto)*. Datadog（论文引用 [17]）.
10. 用户长期领域调研仓库 OpenMHC 条目（核对提交 `f2122ef5d012a07c3188c89abaccde176c0a2d6f`）：https://github.com/tujy859/Wearable-Physiological-Foundation-Models/blob/main/docs/datasets/wearable_datasets.md#openmhc
