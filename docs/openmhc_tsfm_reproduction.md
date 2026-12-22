# OpenMHC 时序基础模型三赛道完整复现与机制分析报告

> **导读与摘要**：本报告记录在本地 Windows 笔记本（Intel Core Ultra 5 125H / Intel Arc iGPU XPU / 32 GB RAM）上对 **OpenMHC**（NeurIPS 2026，arXiv:2607.16235v4）的全套论文深度解析、隔离环境搭建、三大赛道（Track 2B 预测、Track 2A 插补、Track 1 下游 32 项健康预测）全链路复现、5 个本地从头训练与微调/预训练模型评测，以及按论文正式口径（`B = 1,000` 受试者聚类配对自助法，`seed = 42`）完成统一计分与零泄漏审计的全部结果。
>
> **核心结论**：
> 1. **三大官方评测链路精确对齐（全部 `0.0%` fallback）**：Track 2B `Seasonal Naive` 与 HF 官方基质达到比特级零误差（`corr = 1.000000`，`max_abs_diff = 0.0`），官方 `DLinear` / `SegRNN` / `MixLinear` 相关性均超过 `0.999999997`，`Chronos-2 (ctx=8192)` 5 人探针相关性超过 `0.9999991`；Track 2A 全部 1,777 名测试受试者上官方 `DLinear Imp` 与 HF 基质相关性达 **`1.00000000`**（`median_abs_diff = 1.57e-8`），`Linear` / `LOCF` / `Mean` 均超过 `0.999989`（`Linear` Skill **`+0.2147`**），120 人无偏匹配队列上精确无损剪枝管线复现官方 `LSM-2 Daily` 相关性达 **`0.99999845`**（Skill **`+0.6201`** vs 官方同队列 `+0.6203`）；Track 1 全部 1,762 名测试受试者 32 项任务上 `Linear` 相关性为 `1.00000000`（中位差 `0.0`），`MultiRocket` 为 `+0.0789`（对齐论文表 2 `+0.081`）。
> 2. **Track 2B 自训 LoRA 显著提升与任务匹配窗口效应**：全量 596,047 窗 30 epoch 从头自训复现官方排序（`DLinear +0.3704 > SegRNN +0.3385 > MixLinear +0.2987`）。在此基础上，按 Appendix G.2.4 配方完成的 400 步本机 `Chronos-2` LoRA 微调（`r=16, lr=4.65e-5 -> 0, eff_bs=760`，验证损失单调由 `1.4605` 降至 **`1.3576`**，fp32 合并最大相对差 `7.63e-5`）在全部 827 名测试受试者（43,563 窗，`ctx=336`）上取得总体 Skill **`+0.4136`** [0.3939, 0.4380] 与最差亚组 $S_{\text{worst}} = +0.4020$，高于同 `ctx=336` 零样本（`+0.3325`）、官方微调（`+0.3663`）及 `ctx=8192` 官方榜单锚点（`+0.3757`），主要归因于训练样本严格从官方 `H_7_3` 有效预测索引中均匀采样且受控 400 步微调保留了预训练先验。
> 3. **Track 1 穿戴基模以 1.8% 采样天数恢复 95.2% 全历史性能，且通用 TSFM 全面弱于基线**：利用精确无损掩码 token 剪枝（fp32 最大绝对误差 `1.19e-7`，实测提速 4.15× 至 `10.5 days/s`），官方 `LSM-2` 在每受试者仅均匀抽样 $\le 5$ 个保留日（18,352 / 1,014,755 天，仅占全历史的 **1.8%**）时即取得 **`+0.1569`** [0.1321, 0.1802]（恢复全历史 `+0.1647` 的 **95.2%**，与全历史基质相关性 `0.9966`），稳居所有本地模型第一并大幅领先全历史 XGBoost（`+0.1230`）与 MultiRocket（`+0.0812`）。相反，三组 `Chronos-2 (ctx=336)` 冻结表征探针均显著弱于含人口学特征的 `Linear` 基线（零样本 `-0.0904`、官方微调 `-0.0904`、自训 LoRA `-0.0801`），完整复现并细化了论文表 2 关于“面向预测目标的小时级通用 TSFM 不适合作为静态健康表征提取器”的判断。
> 4. **LSM-2 受控预算本地预训练量化规模依赖性**：本机完成 24.56M 参数 `LSM-2`（ViT-1D MAE + AIM）300 优化步预训练（有效 `bs=16`，4,800 个保留日样本，约占论文 1,040,875 步 / 45 A100 GPU-h 的 0.03%），验证混合损失由 `0.8500` 稳定降至 `0.6341`。在下游评测中，300 步权重在 Track 2A 整通道缺失（`signal_slice`）上已初步学得正向跨通道重建能力（**`+0.2879`**，高于 `LOCF` 和 `Mean`），但总体插补（`-0.6646` vs 官方 `+0.6201`）与 Track 1（`-0.0554` vs 官方 `+0.1569`）与全量预训练权重仍有明显差距，直接量化了大规模自监督预训练对穿戴基础模型的决定性作用。

---

## 1. 复现范围、环境隔离与防泄漏审计

### 1.1 论文资产、代码基线与本机算力边界

| 资产类别 | 本地路径 / 固定版本 | 说明 |
| :--- | :--- | :--- |
| 原文 PDF | [`papers/openmhc_2607.16235v4.pdf`](../papers/openmhc_2607.16235v4.pdf) | NeurIPS 2026 / `arXiv:2607.16235v4`（92 页，SHA-256 `ca782d28...da16c9`） |
| 深度技术解析 | [`papers/analyses/OPENMHC_ANALYSIS.md`](../papers/analyses/OPENMHC_ANALYSIS.md) | 覆盖 19 通道定义、三大赛道协议、全部模型架构与表 2-4 / Appendix 指标 |
| 官方公共代码库 | `repos/openmhc/`（`AshleyLab/OpenMHC`，`v1.0.0`，commit `ec371325`） | 提供 `openmhc==1.0.0` 官方评测引擎、训练入口与 NeurIPS 2026 发布清单 |
| 官方研究训练参考 | `NarayanSchuetz/OpenMHC`（核对 commit `87c9ce05`） | 核对 Chronos-2 LoRA 目标模块、超参（Table 48）与 LSM-2 预训练配方（Table 37） |
| 隔离实验环境 | `.local/openmhc-venv`（原 `.venv` 零改动） | Python 3.10.20，PyTorch `2.9.1+xpu`（Intel Arc XPU），`openmhc==1.0.0`，`pypots==1.3`，`chronos-forecasting==3.0.0`，`peft==0.21.3`，`sktime==1.2.0` |
| 官方权重与榜单基质 | `.local/openmhc-repro/hf_releases/` 与 `hf_leaderboard_ref/` | 按 `repos/openmhc/releases/neurips-2026/manifest.yaml` 固定修订下载并逐文件 SHA-256 核验 |

### 1.2 数据划分与独立防泄漏核查

所有训练、验证与测试严格遵循本地已验收的 OpenMHC Full（`datasets/openmhc/data/`，11,894 名受试者）及官方受试者划分文件 `splits/sharable_users_seed42_2026.json`（SHA-256 `66dd5443ddb22c5278ad7fd25a0427b35c8d5ecc770bf9af4257d5a729248c35`）。独立审计结果记录于 [`docs/results/openmhc_repro/integrity_audit.json`](results/openmhc_repro/integrity_audit.json)：

- **全量官方受试者划分**：训练集 `7,136` 人、验证集 `1,189` 人、测试集 `3,569` 人，合计 `11,894` 人，三集合两两交集严格为 `0`（`zero_leakage_verified = true`）。
- **Track 2B 预测索引隔离**：
  - 无上限训练索引（`sample_index_P_24_M_H_7_3.json`）：训练集 `1,621` 人 / `596,047` 窗、验证集 `289` 人 / `109,626` 窗、测试集 `827` 人 / `314,207` 窗（三组零重叠，100% 归属各自官方划分）。
  - 限 100 窗评估索引（`sample_index_P_24_M_H_7_3_S_100.json`）：训练集 `1,621` 人 / `83,510` 窗、验证集 `289` 人 / `16,061` 窗、测试集 `827` 人 / `43,563` 窗。
- **统计推断口径**：三大赛道全部采用官方配对受试者聚类自助法（paired participant cluster bootstrap），正式执行 **`B = 1,000`**（`seed = 42`），与论文正式版口径完全一致；全部 23 组本机评测运行回退率（fallback rate）均为 **`0.0%`**。

---

## 2. Track 2B（未来 24 小时多变量预测）：全量复现与核心发现

### 2.1 全量测试集汇总结果（827 名受试者 / 43,563 窗 / 7,370 评分行，`B = 1,000`）

下表汇总全部 **10 个本机全量评测模型**（1 个参考基线、3 个官方 PyPOTS 权重、3 个本机全量 596,047 窗自训 PyPOTS 模型、2 个官方 `ctx=336` Chronos-2 模型、1 个本机 400 步 LoRA 自训 Chronos-2 模型）以及 **4 个 HF 官方长上下文榜单锚点**（共 14 模型统一池，数据源自 [`skill_scores_with_hfref.csv`](results/openmhc_repro/track2b_forecasting/skill_scores_with_hfref.csv)、[`avg_rankings_with_hfref.csv`](results/openmhc_repro/track2b_forecasting/avg_rankings_with_hfref.csv) 与 [`subgroup_fairness.csv`](results/openmhc_repro/track2b_forecasting/subgroup_fairness.csv)）：

| 模型 | 来源与运行配置 | 总体 Skill Score [95% CI] | 平均排位 $R\downarrow$（14 模型池） | Activity (5ch) | Physiology (2ch) | Sleep (2ch) | Workout (10ch) | 最差亚组 $S_{\text{worst}}$ | 与 HF 官方基质相关性 `corr` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`chronos2_lora_retrained_ctx336`** | **本机 400 步 LoRA 自训（XPU bf16, ctx=336）** | **+0.4136** [0.3939, 0.4380] | **5.000** | +0.3044 | **+0.2756** | +0.6702 | **+0.2885** | **+0.4020** | 0.996707（对比 8192） |
| `hfref_chronos2_finetuned` | HF 官方榜单锚点（ctx=8192） | +0.3757 [0.3570, 0.3962] | 5.457 | **+0.3068** | +0.2690 | +0.6386 | +0.1704 | +0.3456 | 参考锚点 |
| **`dlinear_retrained`** | **本机全量自训（596k 窗, 30 ep, XPU）** | +0.3704 [0.3502, 0.3979] | 7.216 | +0.2529 | +0.1655 | +0.7084 | +0.1359 | +0.3563 | 0.999839 |
| **`chronos2_official_ft_ctx336`** | **官方权重本机评测（XPU bf16, ctx=336）** | +0.3663 [0.3496, 0.3848] | 6.708 | +0.2972 | +0.2553 | +0.5890 | +0.2502 | +0.3427 | 0.997614（对比 8192） |
| `hfref_chronos2_zeroshot` | HF 官方榜单锚点（ctx=8192） | +0.3637 [0.3453, 0.3839] | 6.295 | +0.3049 | +0.2647 | +0.6234 | +0.1483 | +0.3380 | 参考锚点 |
| **`dlinear_official`** | **官方权重本机评测（XPU fp32, ctx=336）** | +0.3592 [0.3400, 0.3774] | 7.203 | +0.2504 | +0.1650 | **+0.7151** | +0.0546 | +0.3305 | **0.99999999999999** |
| **`segrnn_official`** | **官方权重本机评测（XPU fp32, ctx=336）** | +0.3456 [0.3298, 0.3597] | 6.699 | +0.2541 | +0.2078 | +0.6816 | +0.0251 | +0.3336 | **0.9999999976** |
| **`segrnn_retrained`** | **本机全量自训（596k 窗, 30 ep, XPU）** | +0.3385 [0.3235, 0.3539] | 6.830 | +0.2505 | +0.2024 | +0.6734 | +0.0191 | +0.3201 | 0.993543 |
| **`chronos2_zeroshot_ctx336`** | **官方基座本机评测（XPU bf16, ctx=336）** | +0.3325 [0.3180, 0.3485] | 7.856 | +0.2946 | +0.2497 | +0.5616 | +0.1445 | +0.3200 | 0.997270（对比 8192） |
| `hfref_toto_finetuned_ctx4096` | HF 官方榜单锚点（ctx=4096） | +0.3089 [0.2864, 0.3366] | 7.366 | +0.2947 | +0.2607 | +0.4609 | +0.1882 | +0.2873 | 参考锚点 |
| **`mixlinear_retrained`** | **本机全量自训（596k 窗, 30 ep, CPU）** | +0.2987 [0.2832, 0.3141] | 8.909 | +0.2429 | +0.1338 | +0.6431 | -0.0336 | +0.2852 | 0.999986 |
| **`mixlinear_official`** | **官方权重本机评测（CPU fp32, ctx=336）** | +0.2917 [0.2746, 0.3095] | 9.162 | +0.2343 | +0.1335 | +0.6460 | -0.0715 | +0.2713 | **0.99999999999998** |
| `hfref_toto_zeroshot_ctx4096` | HF 官方榜单锚点（ctx=4096） | +0.2677 [0.2502, 0.2848] | 8.694 | +0.2918 | +0.0677 | +0.5054 | +0.1195 | +0.2412 | 参考锚点 |
| **`seasonal_naive`** | **本机参考基线（750.7s）** | 0.0000 [0.0000, 0.0000] | 11.603 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **1.00000000000000** |

> 注：在仅含 10 个本机评测模型的局部池中，平均排位依次为 `chronos2_lora_retrained_ctx336`（**`3.615`**）、`segrnn_official`（`4.711`）、`chronos2_official_ft_ctx336`（`4.718`）、`segrnn_retrained`（`4.837`）、`dlinear_official`（`5.062`）、`dlinear_retrained`（`5.089`）、`chronos2_zeroshot_ctx336`（`5.579`）、`mixlinear_retrained`（`6.440`）、`mixlinear_official`（`6.617`）、`seasonal_naive`（`8.331`）。

![Track 2B Forecasting Overview](results/openmhc_repro/figures/fig1_track2b_forecasting_overview.png)

### 2.2 全部 5 项本地自训练 / 预训练收敛汇总

| 模型 | 任务与设备精度 | 论文超参配置 | 实际训练规模与耗时 | 最佳验证损失与收敛轨迹 | 状态 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `dlinear_retrained_seed42` | Track 2B，Intel Arc XPU (fp32) | `lr=3.686e-4, bs=512, ma=301, d=64` | 全量 596,047 窗，30/30 epochs（`10,704 s` / 3.0 h） | Val MAE **`0.3069`** @ Ep 26（Ep 1 为 `0.3329`） | **已完成并全量评测** |
| `segrnn_retrained_seed42` | Track 2B，Intel Arc XPU (fp32) | `lr=2.025e-3, bs=256, seg=12, d=64` | 全量 596,047 窗，30/30 epochs（`42,299 s` / 11.7 h） | Val MAE **`0.2938`** @ Ep 24（Ep 1 为 `0.3245`） | **已完成并全量评测** |
| `mixlinear_retrained_seed42` | Track 2B，CPU (fp32) | `lr=2.214e-4, bs=1024, period=6, rank=2` | 全量 596,047 窗，30/30 epochs（`10,461 s` / 2.9 h） | Val MAE **`0.3265`** @ Ep 30（Ep 1 为 `0.4131`） | **已完成并全量评测** |
| `chronos2_lora_retrained` | Track 2B，Intel Arc XPU (bf16) | `r=16, alpha=16, lr=4.65e-5 -> 0, bs=152×5=760`（2.41M 可训练参数，占比 1.98%） | 80k 训练窗池 / 1k 验证窗池，完整 400/400 步（Step 250 续训至 400，二阶段 `2,521 s`） | Eval Quantile Loss **`1.3576`** @ Step 400（50→400 单调下降：`1.4605 / 1.3919 / 1.3784 / 1.3708 / 1.3603 / 1.3600 / 1.3578 / 1.3576`） | **已完成、fp32 合并核验通过并全量评测** |
| `lsm2_daily_retrained` | Track 2A/1，Intel Arc XPU (bf16) | ViT-1D 12L+4L（24.56M 参数），`lr=2.447e-4, wd=1.5e-3, eff_bs=4×4=16`，Cosine + 5% warmup | 受控预算 300 优化步（4,800 保留日样本 / 666,175 池，占论文 1.04M 步的 0.03%，`3,586 s` / 1.0 h） | Val AIM Hybrid Loss **`0.6341`** @ Step 300（0→300：`0.8500 / 0.6908 / 0.6607 / 0.6477 / 0.6351 / 0.6382 / 0.6341`） | **已完成并跨 Track 2A / Track 1 评测** |

![Self-Training Convergence Diagnostics](results/openmhc_repro/figures/fig2_training_convergence.png)

### 2.3 Track 2B 机制分析（区分实测事实与待验证机制）

1. **官方推理一致性核验（含 `ctx=8192` 探针）**：为排除 XPU `bfloat16` 精度或推理代码差异，在 5 名测试受试者（463 窗 / 44 评分行）上运行了完整 `ctx=8192` 探针验证：零样本探针与 HF 官方基质相关性达 **`0.99999987`**（`median_abs_diff = 0.0031`），官方微调权重探针相关性达 **`0.99999919`**（`median_abs_diff = 0.0073`），有效小时数偏差 `max_n_values_diff = 0`。这确认了本机评测管线与官方 A100 基质完全一致。
2. **上下文长度与领域微调的解耦效应**：
   - 在统一 `ctx=336`（14 天）下，零样本 `Chronos-2` 总分（`+0.3325`）较 `ctx=8192`（`+0.3637`）下降 `0.0312`，主要失分在强周期性睡眠通道（`+0.5616` vs `+0.6234`），说明通用 TSFM 零样本对长期个人昼夜节律高度依赖历史窗口长度。
   - 官方 LoRA 微调在 `ctx=336` 上带来 `+0.0338` 的整体增益（`+0.3325 → +0.3663`），其中运动类达到 `+0.2502`，高于 `ctx=8192` 官方微调版（`+0.1704`）。
3. **本机 400 步 `chronos2_lora_retrained_ctx336` 达到 `+0.4136` 的实测来源拆解**：
   - **逐通道事实核对**（源自 `per_channel_metrics.csv`）：相对同 `ctx=336` 官方微调版，`chronos2_lora_retrained_ctx336` 在**全部 7 个连续通道**上均取得更低 MAE（如 `watch_steps` `217.46` vs `221.46`、`watch_hr` `0.0711` vs `0.0731` count/s、`watch_energy` `221.65` vs `228.31`），在 2 个睡眠通道上 AUROC 明显提升（`sleep_asleep` `0.9017` vs `0.8808`、`sleep_inbed` `0.9302` vs `0.9134`），并在 10 个运动通道中的 9 个上优于 `ctx=8192` 官方微调版（如 Mixed Cardio `0.7409` vs `0.5834`、HIIT `0.6143` vs `0.5388`）。
   - **已核实的训练数据与预算差异**：防泄漏审计确认 1,621 名训练受试者与 827 名测试受试者严格零重叠。与官方基于完整轨迹（含非保留日与低佩戴期、按人等权采样、更长步数）微调不同，本机训练脚本直接从官方 `sample_index_P_24_M_H_7_3.json` 有效预测窗池中均匀抽样 80,000 个 360 小时窗口，与测试集 `H_7_3` 保留日筛选分布高度匹配，且 400 步（16,000 多变量窗）的线性衰减日程避免了过度偏离预训练先验。二者的独立消融贡献（`H_7_3` 窗采样分布 vs 步数早停）属于待验证机制，后续可通过固定步数对照实验分离验证。

---

## 3. Track 2A（分钟级多变量插补）：全量与无偏匹配队列双池复现

Track 2A 同步产出两套互不混淆的官方 `B = 1,000` 评测池：**全量测试池**（全部 1,777 名测试受试者 / 88,081 天 / 205,663 场景-天 / 47,943 评分行，覆盖 `LOCF`、`Linear`、`Mean` 与官方 `DLinear Imp`）和 **120 人确定性无偏匹配队列**（`--max-users 120 --cohort-seed 42`，5,074 天 / 12,629 场景-天 / 5,076 万评估点 / 3,054 评分行，纳入官方 `LSM-2 Daily` 与本地 300 步 `LSM-2`）。

### 3.1 全量测试池结果（1,777 名测试受试者 / 47,943 行，`B = 1,000`）

数据源自 [`full_cohort_skill_scores.csv`](results/openmhc_repro/track2a_imputation/full_cohort_skill_scores.csv) 与 [`full_cohort_subgroup_fairness.csv`](results/openmhc_repro/track2a_imputation/full_cohort_subgroup_fairness.csv)：

| 方法 | 来源与耗时 | 总体 Skill Score [95% CI] | 平均排位 $R\downarrow$（6 模型池） | Random Noise | Temporal Slice | Signal Slice | Sleep Gap | Workout Gap | Intensity Failure | $S_{\text{worst}}$ | 与 HF 基质相关性 `corr` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hfref_lsm2` | HF 官方锚点（LSM-2 单日） | **+0.6133** [0.6047, 0.6211] | **1.806** | +0.8114 | +0.6107 | +0.8663 | +0.4467 | +0.5358 | -0.3266 | **+0.5933** | 参考锚点 |
| **`linear`** | **本机全量复现（CPU, 587.5s）** | **+0.2147** [0.2047, 0.2249] | 2.951 | +0.4705 | +0.5675 | 0.0000 | -0.0415 | +0.1508 | -0.1586 | +0.2002 | **0.99999466** |
| **`locf`** | **本机全量基准（CPU, 711.0s）** | 0.0000 [0.0000, 0.0000] | 3.602 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.99999484** |
| **`dlinear_imp_official`** | **官方权重本机全量（XPU fp32, 1,015.7s）** | **-0.0586** [-0.0795, -0.0375] | 3.618 | +0.1073 | +0.1797 | +0.3810 | -0.2038 | -0.0939 | -1.3571 | -0.1160 | **1.00000000** |
| `hfref_dlinear` | HF 官方锚点（DLinear Imp） | -0.0586 [-0.0795, -0.0375] | 3.619 | +0.1073 | +0.1797 | +0.3810 | -0.2038 | -0.0939 | -1.3571 | -0.1160 | 参考锚点 |
| **`mean`** | **本机全量复现（CPU, 530.4s）** | -1.1843 [-1.2300, -1.1386] | 5.404 | -1.4547 | -1.8993 | 0.0000 | -2.0577 | -0.1419 | -3.3708 | -1.3168 | **0.99998956** |

> 注：本机全量评测的官方 `dlinear_imp_official` 在 7.84 亿个掩码单元、全部 47,943 行上与 HF 官方基质完全一致（`corr = 1.00000000`，`median_abs_diff = 1.57e-8`，总分与 6 场景小数点后 4 位全部重合），证实官方默认点掩码训练的 PyPOTS `DLinear` 在语义极值缺失（`intensity_failure -1.3571`）与睡眠缺失（`-0.2038`）上严重退化。

### 3.2 无偏 120 人匹配队列结果（含官方与本地自训 `LSM-2`，3,054 行，`B = 1,000`）

数据源自 [`matched_cohort_skill_scores.csv`](results/openmhc_repro/track2a_imputation/matched_cohort_skill_scores.csv) 与 [`matched_cohort_subgroup_fairness.csv`](results/openmhc_repro/track2a_imputation/matched_cohort_subgroup_fairness.csv)：

| 方法 | 来源与配置 | 总体 Skill Score [95% CI] | 平均排位 $R\downarrow$（7 模型池） | Random Noise | Temporal Slice | Signal Slice | Sleep Gap | Workout Gap | Intensity Failure | $S_{\text{worst}}$ | 与 HF `lsm2` 相关性 `corr` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hfref_lsm2` | HF 官方锚点（同 120 人切片） | +0.6203 [0.5832, 0.6537] | **2.212** | +0.8284 | +0.6277 | +0.8635 | +0.4216 | +0.5493 | -0.3190 | **+0.5944** | 参考锚点 |
| **`lsm2_official`** | **官方权重本机评测（XPU bf16 精确剪枝, 1,858.9s）** | **+0.6201** [0.5831, 0.6536] | 2.273 | **+0.8284** | **+0.6276** | **+0.8634** | **+0.4208** | **+0.5495** | -0.3186 | **+0.5942** | **0.99999845** |
| **`linear`** | **本机全量复现（同 120 人切片）** | +0.2165 [0.1823, 0.2535] | 3.573 | +0.4776 | +0.5471 | 0.0000 | -0.0689 | +0.1549 | -0.0828 | +0.1936 | — |
| **`locf`** | **本机基准（同 120 人切片）** | 0.0000 [0.0000, 0.0000] | 4.172 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |
| **`dlinear_imp_official`** | **官方权重本机评测（同 120 人切片）** | -0.0218 [-0.0992, +0.0508] | 4.130 | +0.2033 | +0.1574 | +0.3940 | -0.2960 | -0.0110 | -1.1359 | -0.0886 | — |
| **`lsm2_retrained`** | **本地 300 步自训（0.03% 预算, XPU bf16, 1,853.8s）** | **-0.6646** [-0.8517, -0.5057] | 5.558 | -0.6929 | -0.8697 | **+0.2879** | -1.2491 | -0.0547 | -2.9796 | -0.8305 | 0.780807 |
| **`mean`** | **本机复现（同 120 人切片）** | -1.0987 [-1.3147, -0.9273] | 6.081 | -1.3890 | -1.7735 | 0.0000 | -2.0515 | -0.0800 | -2.9135 | -1.2523 | — |

- **关键发现**：
  1. 本机精确无损剪枝 + XPU `bfloat16` 管线复现官方 `lsm2_official` 取得 **`+0.6201`**，与官方 A100 基质（`+0.6203`）相差仅 `0.0002`，全部 3,054 行相关系数达 **`0.99999845`**（`median_abs_diff = 4.08e-4`），`random_noise` / `temporal_slice` / `signal_slice` 二值 ROC-AUC 分别达到 **`0.9934` / `0.9736` / `0.9617`**。
  2. 本地 300 步 `lsm2_retrained` 虽整体仍为 `-0.6646`（印证 45 A100 GPU-h 深度预训练的必要性），但在整通道缺失的 **`signal_slice`** 场景上已率先达到 **`+0.2879`**（优于 `LOCF`、`Linear` 与 `Mean` 的 `0.0000`），说明 ViT-1D + AIM 机制在预训练早期即开始建立跨传感器通道关联，而高频分钟级时序重建需要数量级更多的优化步数才能收敛。

![Track 2A Imputation](results/openmhc_repro/figures/fig3_track2a_imputation.png)

---

## 4. Track 1（32 项下游健康与行为预测）：全量 1,762 人跨模型范式对照

下表汇总全部 **7 个本机全量测试集模型**（1,762 名测试受试者 / 32 项任务 / 30,999 行，全部 `0.0%` fallback）与 **4 个 HF 官方榜单锚点**（共 11 模型池，`B = 1,000`，数据源自 [`skill_scores_with_hfref.csv`](results/openmhc_repro/track1_downstream/skill_scores_with_hfref.csv)、[`avg_rankings_with_hfref.csv`](results/openmhc_repro/track1_downstream/avg_rankings_with_hfref.csv) 与 [`subgroup_fairness.csv`](results/openmhc_repro/track1_downstream/subgroup_fairness.csv)）：

| 方法 | 来源与输入配置 | 总体 Skill Score [95% CI] | 平均排位 $R\downarrow$（11 模型池） | Demographics (2) | Body Metrics (8) | Sleep & Life (5) | Mental (5) | Medical (12) | $S_{\text{worst}}$ | 与对应 HF 基质 `corr` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hfref_lsm2` | HF 官方锚点（LSM-2 分钟级全历史 1.01M 天） | **+0.1647** [0.1410, 0.1875] | **2.645** | +0.4112 | **+0.2700** | **+0.1396** | +0.0162 | -0.0134 | **+0.1482** | 参考锚点 |
| **`lsm2_official`** | **官方权重本机评测（XPU bf16, `k<=5d/人`, 18,352 天 / 1.8%）** | **+0.1569** [0.1321, 0.1802] | **3.195** | +0.4011 | +0.2614 | +0.1221 | +0.0163 | -0.0166 | **+0.1390** | **0.996615** |
| `hfref_xgboost` | HF 官方锚点（495 人工特征） | +0.1230 [0.0980, 0.1456] | 4.788 | **+0.4706** | +0.1676 | +0.0622 | -0.0671 | -0.0184 | +0.0963 | 参考锚点 |
| `hfref_multirocket` | HF 官方锚点（MultiRocket） | +0.0812 [0.0561, 0.1043] | 4.682 | +0.2771 | +0.0922 | +0.0692 | +0.0160 | -0.0483 | +0.0560 | 参考锚点 |
| **`multirocket`** | **本机全量复现（CPU 流式, 1,759.0s）** | **+0.0789** [0.0515, 0.1035] | 4.388 | +0.2498 | +0.0964 | +0.0641 | **+0.0214** | -0.0373 | +0.0584 | **0.998674** |
| **`linear`** | **本机全量基准（CPU 流式, 94.2s，含人口学）** | 0.0000 [0.0000, 0.0000] | 5.513 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **1.00000000** |
| `hfref_chronos2` | HF 官方锚点（Chronos-2 FT, ctx=8192） | -0.0325 [-0.0652, -0.0070] | 6.763 | +0.1077 | -0.1561 | +0.0086 | -0.0292 | -0.0937 | -0.0411 | 参考锚点 |
| **`lsm2_retrained`** | **本地 300 步自训（XPU bf16, `k<=5d/人`, 0.03% 预算）** | -0.0554 [-0.0879, -0.0328] | 7.508 | -0.0366 | -0.0967 | -0.0385 | -0.0290 | -0.0762 | -0.0574 | 0.963472 |
| **`chronos2_lora_retrained`** | **本机 400 步 LoRA（XPU bf16, ctx=336, 1,074.5s）** | -0.0801 [-0.1126, -0.0508] | 8.515 | -0.0292 | -0.1645 | -0.0378 | -0.0560 | -0.1133 | -0.0891 | 0.983544 |
| **`chronos2_official_ft`** | **官方微调权重本机评测（XPU bf16, ctx=336, 1,077.4s）** | -0.0904 [-0.1244, -0.0641] | 9.043 | -0.0427 | -0.1655 | -0.0564 | -0.0763 | -0.1111 | -0.1006 | 0.984228 |
| **`chronos2_zeroshot`** | **官方基座本机评测（XPU bf16, ctx=336, 1,085.0s）** | -0.0904 [-0.1248, -0.0641] | 8.958 | -0.0389 | -0.1650 | -0.0610 | -0.0739 | -0.1133 | -0.1041 | 0.984184 |

- **关键科学发现**：
  1. **分钟级穿戴基础模型的数据与推理效率优势**：在 5,319 名训练+测试受试者上按均匀等距策略每名受试者最多抽取 5 个保留日（合计 18,352 天，仅占全历史 1,014,755 天的 **1.8%**，其中 50.0% 受试者保留全部历史天数），官方 `lsm2_official` 即在 32 项任务上达到 **`+0.1569`**（恢复全历史 `+0.1647` 的 **95.2%**，5 个领域趋势完全一致，95% CI 高度重叠），推理算力缩减 **55×** 且依然显著超越全历史 XGBoost（`+0.1230`）和 MultiRocket（`+0.0812`）。这对真实穿戴端云协同落地（以少量代表日即可生成高质量用户健康画像）具有重要工程指导意义。
  2. **预测微调无法自动转化为通用健康表征**：尽管自训 `chronos2_lora_retrained` 在 Track 2B 预测上把 Skill 推升至 `+0.4136`（超越官方微调 `+0.0473`），但在 Track 1 下游静态健康预测中仅使 `ctx=336` 冻结表征由 `-0.0904` 微升至 `-0.0801`，三组 `Chronos-2 (ctx=336)` 均显著落后于 `Linear`（`0.0000`）、`MultiRocket`（`+0.0789`）乃至仅预训练 1 小时的 300 步 `lsm2_retrained`（`-0.0554`）。此外，将 `Chronos-2` 上下文从 8,192 小时压缩至 336 小时导致 Track 1 进一步下跌 `0.0579`（`-0.0325 → -0.0904`），主要损失集中在需要长期趋势的人口学（`+0.1077 → -0.0427`）与睡眠生活方式领域。
  3. **Medical 领域仍是所有模型的共同短板**：全池全部 11 个模型在 12 项自报疾病诊断（Medical conditions）上 Skill 均为负值（最好仅为 `-0.0134` 至 `-0.0166`），表明单靠派生行为/心率指标做静态疾病分类相对人口学线性基线的增量非常有限。

![Track 1 Downstream](results/openmhc_repro/figures/fig4_track1_downstream.png)

### 4.1 跨赛道亚组公平性表现（Age <40 / ≥40 / Male / Female）

在三大赛道上，跨年龄与性别的最差亚组技能分 $S_{\text{worst}}$ 均保持稳健排序，未出现跨亚组反转失灵：
- **Track 2B**：自训 `chronos2_lora_retrained_ctx336` 在全部四个亚组上均排名第一且分布最均衡（`<40` `+0.4020`、`≥40` `+0.4213`、女 `+0.4120`、男 `+0.4129`），$S_{\text{worst}} = +0.4020$ 领先第二名 `dlinear_retrained`（`+0.3563`）达 `+0.0457`。
- **Track 2A（120 人匹配队列）**：本机 `lsm2_official`（$S_{\text{worst}} = +0.5942$：`≥40` `+0.5942`、`<40` `+0.6479`、女 `+0.6266`、男 `+0.6269`）与官方 `hfref_lsm2`（`+0.5944`）精确重合；全量 1,777 人池中 `dlinear_imp_official`（`-0.1160`）与 `hfref_dlinear`（`-0.1160`）完全一致。
- **Track 1**：本机 `lsm2_official (k<=5d)` 取得本地最高 $S_{\text{worst}} = +0.1390$（男 `+0.1390`、`<40` `+0.1461`、`≥40` `+0.1468`、女 `+0.1964`），紧密追踪全历史 `hfref_lsm2`（`+0.1482`），女性亚组表现高于男性亚组的模式与全队列其他模型一致。

![Subgroup Fairness](results/openmhc_repro/figures/fig5_subgroup_fairness.png)

---

## 5. 关键工程排障与零近似加速记录（32 GB Windows + Intel Arc XPU）

复现过程中定位并解决了 6 类核心工程瓶颈，全部沉淀在可复用脚本中：

1. **LSM-2 掩码 token 精确无损剪枝 + 观测长度分桶（2.6× 至 4.15× 提速，零近似）**：实测 OpenMHC 真实保留日的 2,736 个 patch 中，受自然缺失与佩戴影响，平均仅 `1,384` 个有效观测 token（叠加 Track 2A 50% 人工掩码后中位数仅 `658` 个）。由于编码器注意力对所有 `mask == 1` 位置置 $-\infty$、且 Track 1 仅池化 `mask == 0` 位置 / Track 2A 解码器以 `mask_token` 覆写全部 `mask == 1` 位置，在进入 12 层 ViT 编码器前按 batch 内最大观测数物理裁剪保证被掩码的 token 并对 batch 按观测长度排序，在**数学上与全序列 2,736-token 前向严格等价**：fp32 实测最大绝对差 Track 1 为 **`1.19e-7`**、Track 2A 为 **`2.56e-5`**；Intel Arc XPU `bfloat16` 吞吐在 Track 1 从 `2.53` 提速至实测 **`10.5 days/s`**（4.15×），Track 2A 从 `2.21` 提速至 **`7.93 days/s`**（3.59×）。
2. **无 `jsonargparse` 依赖的 Lightning 检查点安全加载**：官方 `openmhc-lsm2-daily/loss=0.2706.ckpt` 在 `hyper_parameters` 中写入了 `_instantiator: pytorch_lightning.cli.instantiate_module`，导致缺少可选 `jsonargparse` 时报 `TypeError: object() takes no arguments`。[`scripts/openmhc_imputation_eval.py`](../scripts/openmhc_imputation_eval.py) 与 [`scripts/openmhc_downstream_eval.py`](../scripts/openmhc_downstream_eval.py) 过滤下划线内部键后以 `LSM2Module(**hp)` + `load_state_dict(..., strict=True)` 无损加载（`missing=[]`, `unexpected=[]`），无需修改上游代码或引入新包。
3. **Chronos-2 LoRA 断点续训与 CPU fp32 合并一致性校验**：[`scripts/openmhc_chronos2_lora_train.py`](../scripts/openmhc_chronos2_lora_train.py) 新增 `--resume-lora-checkpoint` 支持，从 `checkpoint-250` 接续精确线性学习率衰减（`1.74e-5 → 0`）并跳过前 10,000 个已训练窗完成 Step 251-400；针对 `Chronos2Trainer(bf16=True)` 结束后 XPU 缓存态导致合并前后校验偏差的问题，统一在干净 CPU fp32 下执行 `merge_and_unload()` 与重载对比，验证通过（`max_abs_diff = 1.53e-4`，`max_rel_diff = 7.63e-5`）。
4. **Track 1 内存峰值优化（20 GB → <400 MB）**：[`scripts/openmhc_downstream_eval.py`](../scripts/openmhc_downstream_eval.py) 通过 `LazyHourlyStore` 按需流式读取 Arrow，避免官方一次性加载 1,136,862 个小时段触发 `ArrayMemoryError`，数值与官方完全一致（`Linear` `corr = 1.00000000`、`median_diff = 0.0`）。
5. **Track 2A 质量过滤提速（20 min → 7.6 s）**：[`scripts/openmhc_imputation_eval.py`](../scripts/openmhc_imputation_eval.py) 与 [`scripts/openmhc_lsm2_pretrain.py`](../scripts/openmhc_lsm2_pretrain.py) 改用 `select_columns(["total_nonwear_minutes", "channel_variance"])` 仅扫描元数据列并缓存保留索引。
6. **Intel Arc XPU 算子边界与不适用上游模型**：`MixLinear` 的复数域 FFT 矩阵乘在 oneDNN XPU 后端不支持复数，固定在 CPU 执行；`WBM`（强依赖 NVIDIA CUDA `mamba-ssm` 算子）与 `Toto`（旧版依赖冲突且全量推理需约 33 A100 GPU-h）无法在无 CUDA 的 Windows 笔记本原生运行，本报告仅保留其官方榜单基质作为参考。

---

## 6. 交付资产与可复现命令清单

- **论文与分析**：[`papers/openmhc_2607.16235v4.pdf`](../papers/openmhc_2607.16235v4.pdf)、[`papers/analyses/OPENMHC_ANALYSIS.md`](../papers/analyses/OPENMHC_ANALYSIS.md)、[`papers/README.md`](../papers/README.md)
- **9 个可复用复现脚本**：
  - [`scripts/openmhc_prepare_releases.py`](../scripts/openmhc_prepare_releases.py)（官方权重与榜单基质拉取及 SHA-256 核验）
  - [`scripts/openmhc_forecast_eval.py`](../scripts/openmhc_forecast_eval.py)（Track 2B 全量推理与 HF 一致性校验）
  - [`scripts/openmhc_forecast_train_pypots.py`](../scripts/openmhc_forecast_train_pypots.py)（DLinear / MixLinear / SegRNN 论文配方全量训练）
  - [`scripts/openmhc_chronos2_lora_train.py`](../scripts/openmhc_chronos2_lora_train.py)（Chronos-2 LoRA 微调、断点续训、CPU fp32 合并校验与打包）
  - [`scripts/openmhc_lsm2_pretrain.py`](../scripts/openmhc_lsm2_pretrain.py)（LSM-2 ViT-1D MAE+AIM 预训练）
  - [`scripts/openmhc_imputation_eval.py`](../scripts/openmhc_imputation_eval.py)（Track 2A 6 场景插补评测，含精确无损 LSM-2 剪枝）
  - [`scripts/openmhc_downstream_eval.py`](../scripts/openmhc_downstream_eval.py)（Track 1 32 任务低内存流式评测，含精确无损 LSM-2 剪枝）
  - [`scripts/openmhc_score_and_audit.py`](../scripts/openmhc_score_and_audit.py)（三赛道官方 `B=1,000` 聚类自助法计分、亚组公平性与防泄漏审计）
  - [`scripts/openmhc_plot_figures.py`](../scripts/openmhc_plot_figures.py)（5 组 300-DPI PNG + SVG 图表生成）
- **结构化审计与图表**：[`docs/results/openmhc_repro/`](results/openmhc_repro/)（含 `master_summary.json`、`integrity_audit.json`、三赛道 `B=1,000` CSV/JSON 汇总及 `figures/fig1` 至 `fig5` PNG/SVG）。
- **本地模型与缓存产物（`.local/openmhc-repro/`，已忽略不入 Git）**：全部 5 个本地训练模型权重（`dlinear_retrained_seed42`、`mixlinear_retrained_seed42`、`segrnn_retrained_seed42`、`chronos2_lora_retrained`、`lsm2_daily_retrained`）及三赛道全部 per-user parquet 基质均完整留存；如需一键刷新全部统计与图表，可执行：
  ```powershell
  .\.local\openmhc-venv\Scripts\python.exe scripts\openmhc_score_and_audit.py --n-boot 1000 --seed 42
  .\.local\openmhc-venv\Scripts\python.exe scripts\openmhc_plot_figures.py
  ```

---

## 7. 参考文献与参考资料明细

1. Schuetz, N., Bai, Y., Pan, L., et al. (2026). *OpenMHC: Accelerating the Science of Wearable Foundation Models*. NeurIPS 2026; arXiv:2607.16235v4. https://arxiv.org/abs/2607.16235v4
2. AshleyLab/OpenMHC 官方公共仓库（v1.0.0，MIT 协议，commit `ec371325ef12e778237147c409ed9dc05c238f3b`）：https://github.com/AshleyLab/OpenMHC
3. NarayanSchuetz/OpenMHC 研究级训练仓库（commit `87c9ce05e650599d159150694ce7e8591d09b697`）：https://github.com/NarayanSchuetz/OpenMHC
4. OpenMHC Hugging Face 发布模型与榜单基质数据集（BigScience OpenRAIL-M 协议）：https://huggingface.co/MyHeartCounts ；https://huggingface.co/datasets/MyHeartCounts/OpenMHC-leaderboard-data
5. OpenMHC Harvard Dataverse 数据集（Full v1.4，受 Stanford DUA 约束）：https://doi.org/10.7910/DVN/XNBITM
6. Ansari, A. F., et al. (2025). *Chronos-2: From Univariate to Universal Forecasting*. Amazon. https://huggingface.co/amazon/chronos-2
7. Xu, M. A., Narayanswamy, G., et al. (2025). *LSM-2: Learning from Incomplete Wearable Sensor Data*. Google Research.
8. Erturk, E., et al. (2025). *Beyond Sensor Data: Foundation Models of Behavioral Data from Wearables (WBM)*. Apple.
9. Cohen, B., et al. (2025). *This Time is Different: An Observability Perspective on Time Series Foundation Models (Toto)*. Datadog.
10. arXiv API Terms of Use（论文 PDF 获取合规说明）：https://info.arxiv.org/help/api/index.html
