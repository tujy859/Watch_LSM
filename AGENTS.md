# Watch_LSM 开发者与 AI Agent 协作中枢 (Agent Hub & Context Anchor)

> **致接手本项目的 AI Agent**：
> 本文件是本项目的**唯一真实事实源（Single Source of Truth）**与**会话级交接中枢**。
> 任何新会话、新 Agent 接入本项目时，**必须首先阅读本文件**，以获得完整的项目上下文、已就绪资产分布、当前工作推进节点及代码规范。
> **任务交接红线**：每次完成阶段性工作后，必须主动更新本文件顶部的【一、当前动态工作交接看板】！

---

## 一、当前动态工作交接看板 (Active Handover & Task State)

> **2026-12-23 OpenMHC Track 1 传统建模（XGBoost）与特征工程系统优化完成（无后台进程，21 模型池统一 `B=1,000` 审计与 4 组 300-DPI 图表验收通过）**：围绕上游 XGBoost 的 6 项实锤短板（训练僵化过拟合、序数 `XGBOrdinalWrapper` 相比 `LogRegOrdinalWrapper` 缺少类别平衡、84 维 8 通道互相关 `80.5%` 缺失与 42 维 ARIMA `67.9%` 缺失、缺失跨通道物理比值与分钟级 OLS、缺失 31 分钟非佩戴掩码与跨午夜睡眠中点截断、人口学未对齐），完成单遍 626 分片全量抽取（5,941 人 × 495 官方特征 + 281 维 V2 M1/M2/M3 特征，3 分片对齐 `max_abs_diff = 0.0`、重建非佩戴掩码 100.0% 精确匹配 `total_nonwear_minutes`）及 Stage 0-3 全部 16 组本地模型（回退率全部 **`0.0%`**，保持官方离散 `argmax` 序数口径与零测试集泄漏），详见 [OpenMHC Track 1 XGBoost 优化报告](docs/openmhc_xgb_feature_optimization.md) 与 [`docs/results/openmhc_xgb_opt/`](docs/results/openmhc_xgb_opt/)。
> - **纯穿戴（无人口学）单调递进并大幅反超全历史 LSM-2（`B=1,000`，基准 `0.0` = 含人口学 `Linear`）**：本地复现 `xgb_official_495` **`+0.1261`**（对齐 `hfref_xgboost` `+0.1230`，30,999 行 `corr = 0.9915`）→ **Stage 1 仅修训练 + 对称平衡序数（零新特征）** `xgb_tuned_495` **`+0.1568`**（追平 `lsm2_official (k<=5d)` `+0.1569`，Mental 由 `-0.0640` 扭正至 `+0.0036`）→ 剔除 126 维高缺失 ARIMA/CC `xgb_tuned_no_arima_cc` **`+0.1578`**（Medical 翻正 `+0.0087`）→ **+M1 跨通道物理耦合** `xgb_v2_m1` **`+0.2056`**（Body `+0.1834 → +0.3285`）→ **+M2 精确佩戴与生理状态** `xgb_v2_m12` **`+0.2126`** → **+M3 圆周节律与日内动力学** **`xgb_v2_full = +0.2236`** [0.2031, 0.2468]（相对 `hfref_xgboost` 净增益 `+12.69%`，最差亚组 $S_{\text{worst}} = +0.1973$，五大领域全正并高于全历史 `hfref_lsm2` `+0.1647`，32 任务中 29 项优于官方 XGBoost、25 项优于全历史 LSM-2）。
> - **穿戴基模互补融合与人口学 2×2 对称对照（遵循 `task_feature_exclusions.json`）**：无人口学下 `fusion_late_lsm2_xgb_v2` **`+0.2363`** / `fusion_feat_lsm2_xgb_v2` **`+0.2381`**（$S_{\text{worst}} = +0.2155$）；对称加入人口学后 `lsm2_official_demo` `+0.1744`（Medical `+0.0373`）、`xgb_v2_full_demo` **`+0.2367`**（Medical **`+0.0492`** [+0.0018, +0.1134]，`Diabetes` AUPRC `0.2492` vs `Linear` `0.1270`）、**`fusion_late_lsm2_xgb_v2_demo = +0.2508`** [0.2294, 0.2729]（21 模型池平均排位 `3.730`，Medical **`+0.0686`** [+0.0195, +0.1366]，95% CI 严格高于含人口学 `Linear` 基线）。
> - **资产边界**：新增 3 条可复用脚本 [`openmhc_xgb_extract.py`](scripts/openmhc_xgb_extract.py)、[`openmhc_xgb_experiments.py`](scripts/openmhc_xgb_experiments.py)、[`openmhc_xgb_plot.py`](scripts/openmhc_xgb_plot.py)；全部特征表、验证集 LSM-2 嵌入与 per-user 预测缓存保留于 `.local/openmhc-repro/xgb_opt/`（已忽略不入 Git），未改动原 `.venv`、`datasets/` 或上游 `repos/openmhc/`。

*最后更新时间：2026-12-23（Asia/Shanghai，OpenMHC Track 1 XGBoost 优化与 21 模型 `B=1,000` 审计全部完成，无后台进程）*

> **2026-12-22 OpenMHC 三赛道全部复现任务收尾（无后台训练/评测进程，按论文正式 `B=1,000` 口径完成统一审计与图表更新）**：接续 12 月 21 日暂停断点，已完成全部剩余模型训练、评测、官方 `B=1,000`（`seed=42`）受试者聚类自助法计分、零泄漏独立审计及 5 组 300-DPI 图表重绘与视觉验收，详见 [OpenMHC 三赛道完整复现报告](docs/openmhc_tsfm_reproduction.md) 与 [`docs/results/openmhc_repro/`](docs/results/openmhc_repro/)。全部 23 组本机评测运行回退率均为 **`0.0%`**，未改动原 `.venv`、`datasets/openmhc/data/`、PulseDB 数据或两机共享配置。
> - **Track 2B（827 人 / 43,563 窗，10 本地 + 4 HF 参考，14 模型池 `B=1,000`）**：`Chronos-2` LoRA 从 `checkpoint-250` 无缝续训至 Step 400（`eval_loss` 单调由 `1.4605` 降至 **`1.3576`**，CPU fp32 合并最大相对差 `7.63e-5`），全测试集评测取得 Skill **`+0.4136`** [0.3939, 0.4380]、平均排位 `5.000`、最差亚组 $S_{\text{worst}} = +0.4020$（Activity `+0.3044` / Physiology `+0.2756` / Sleep `+0.6702` / Workout `+0.2885`），高于同 `ctx=336` 零样本（`+0.3325`）、官方微调（`+0.3663`）与 `ctx=8192` 官方锚点（`+0.3757`），并与此前全量自训 `DLinear`（`+0.3704`）、`SegRNN`（`+0.3385`）、`MixLinear`（`+0.2987`）一并归档。
> - **Track 2A（全量 1,777 人 + 无偏 120 人匹配双池，`B=1,000`）**：官方 `dlinear_imp_official` 全量 1,777 人（88,081 天 / 7.84 亿点 / 47,943 行）评测完成（Skill **`-0.0586`** [-0.0795, -0.0375]，与 HF 基质 `corr = 1.00000000`、`median_abs_diff = 1.57e-8`）；实现零近似掩码 token 剪枝 + 观测长度分桶（fp32 最大差 `2.56e-5`，提速 3.59×）并修复无 `jsonargparse` 检查点加载，在 120 人无偏匹配队列（5,074 天 / 3,054 行）上官方 `lsm2_official` 取得 **`+0.6201`**（与同队列 HF 基质 `+0.6203` 相关性 `0.99999845`），本机受控 300 步 `lsm2_retrained`（0.03% 论文步数预算，`val_loss` `0.8500 → 0.6341`）整体 `-0.6646` 但在 `signal_slice` 跨通道缺失已得 `+0.2879`。
> - **Track 1（全部 1,762 测试受试者 / 32 任务 / 30,999 行，7 本地 + 4 HF 参考，11 模型池 `B=1,000`）**：利用零近似剪枝（fp32 最大差 `1.19e-7`，实测 `10.5 days/s`），官方 `lsm2_official (k<=5d/人)` 仅用全历史 1.8% 天数（18,352 / 1,014,755 天）即达 **`+0.1569`** [0.1321, 0.1802]（恢复全历史 `+0.1647` 的 **95.2%**，`corr = 0.9966`，$S_{\text{worst}} = +0.1390$），显著优于 XGBoost（`+0.1230`）与 MultiRocket（`+0.0789`）；本机 300 步 `lsm2_retrained (k<=5d)` 为 `-0.0554`；三组 `Chronos-2 (ctx=336)` 冻结探针（`chronos2_lora_retrained` `-0.0801`、`chronos2_official_ft` `-0.0904`、`chronos2_zeroshot` `-0.0904`）均弱于含人口学 `Linear` 基线，与论文表 2 一致。
> - **边界与环境说明**：WBM（需 CUDA `mamba-ssm`）与 Toto（33 A100 GPU-h）仍不适用于本机；全部训练权重与 per-user 中间产物保留在 `.local/openmhc-repro/`（已忽略不入 Git），本轮成果已提交至 `main`。

*最后更新时间：2026-12-22（Asia/Shanghai，OpenMHC 三赛道复现与 `B=1,000` 审计全部完成，无后台进程）*

> **2026-12-22 两机共享收尾**：用户截图显示两台电脑的 WLAN 地址绑定已启用，IP、MAC 与笔记本及邻居记录一致，未测试重新租约。笔记本 OpenMHC 临时只读共享在连接数为 0 时已关闭，专用 WLAN 入站放行已撤销，原标记已归档。保留当前远程管理员限制和 Tailscale 的动态 SMB 入站拦截（未持久化）。下方临时共享保留及待关停记录已过期，无须再运行旧关停脚本。永久共享映射正常，中转目录可访问。OpenMHC 正式包文件数、总字节数和清单 SHA-256 复核通过。

> **2026-12-22 两机副本清理完成**：已按用户授权删除 OpenMHC 下载清单 66 个重复文件（70,138,119,301 字节），以及 PulseDB 笔记本下载件、工作站中转件和旧损坏备份三份（各 366,683,085 字节）。共 69 个文件，71,238,168,556 字节。下方副本保留及待清理记录已过期。OpenMHC 正式包 68 文件复读校验通过，删除后核对包文件信息及五组展开清单文件存在性。工作站 PulseDB 正式件删除前逐窗核验、删除后复读 SHA-256 均通过。笔记本证据在 `.local/openmhc-audit/cleanup-20261222/`。保留校验日志、目录、模型及检查点。未改网络和共享。

> **2026-12-21 OpenMHC 复现阶段性收尾（历史快照，已被上方 2026-12-22 完成记录替代）**：已完成 OpenMHC 论文下载与深度解析（[OPENMHC_ANALYSIS.md](papers/analyses/OPENMHC_ANALYSIS.md)、[openmhc_2607.16235v4.pdf](papers/openmhc_2607.16235v4.pdf)）、独立实验环境 `.local/openmhc-venv`（PyTorch `2.9.1+xpu` Intel Arc 可用，原 `.venv` 未改动）、全部 9 条可复用脚本以及三大赛道阶段复现与审计，详见 [OpenMHC 复现与交接报告](docs/openmhc_tsfm_reproduction.md) 及 [`docs/results/openmhc_repro/`](docs/results/openmhc_repro/)。
> - **已完成全量测试集复现（均 0.0% fallback，与官方 HF 基质高度一致）**：Track 2B（827 人 / 43,563 窗）完成 `Seasonal Naive`（`corr=1.000000`）、官方发布权重 `DLinear`/`SegRNN`/`MixLinear`（`corr>=0.999999997`）、**本机全量 596,047 窗 30 epoch 从头自训** `DLinear`（Skill **`+0.3704`**, $S_{\text{worst}} +0.3563$）、`SegRNN`（`+0.3385`）、`MixLinear`（`+0.2987`），以及 `Chronos-2` `ctx=336` 零样本（`+0.3325`）与官方微调版（**`+0.3663`**，Workout `+0.2502`）及 5 人 `ctx=8192` 探针（`corr>=0.9999991`）；Track 2A（1,777 人 / 88,081 天 / 6 场景）完成 `LOCF`、`Linear`（**`+0.2147`**，对齐论文表 3 `+0.215`）、`Mean`（`-1.1843`）；Track 1（1,762 人 / 32 任务）完成低内存 `Linear`（`corr=1.000000`）与 `MultiRocket`（**`+0.0789`**，对齐论文表 2 `+0.081`）。
> - **已暂停事项与续跑锚点（均已于 2026-12-22 续跑完成）**：`Chronos-2` LoRA 本机微调（`r=16, lr=4.65e-5, bs=760`, XPU bf16）于 Step 265 暂停，`eval_loss` 单调降至 Step 250 `1.3603`，检查点完好保留于 `.local/openmhc-repro/trained_releases/chronos2_lora_retrained/trainer_work/checkpoint-250`；LSM-2 预训练、Track 2A 神经填补与 Track 1 基础模型表征评测脚本均已就绪，续跑命令见报告第 5 节。WBM（需 CUDA `mamba-ssm`）与 Toto（33 A100 GPU-h）不适用于本机。本轮未改动原 `.venv`、`datasets/openmhc/data/` 或 PulseDB 文件。

> **12月20日交接已补齐**：见 [PulseDB 数据及 OpenMHC 复现交接](docs/session_handover_2026-12-20.md)。PulseDB 单文件修复已验收，后续只按任务补差；OpenMHC 笔记本 Full 已就绪，建议下一会话先跑小时级 Seasonal Naive，再训练 DLinear。本轮未启动训练、下载、同步或清理。

> **双机传输与修复完成（12月20日 17:48，下方待登录、待修复均为历史状态）**：工作站已配置独立的永久加密 SMB 共享，笔记本已验证持久映射、Windows 凭据登记及局域网读写。仅用于文件中转，项目、环境、正式数据和训练仍各自本地管理。防火墙限定本次两机 WLAN 地址，地址或网络类型改变时需复核，未重启测试。旧 OpenMHC 临时共享仍独立保留。

> **此前唯一确认异常的 MIMIC 文件已修复**：仅传输 366,683,085 字节，工作站独立备份旧件并复读哈希后原子替换。正式文件复读 SHA-256、MD5 均与云端相同，28 字段、3,028 窗、84,784 引用、9,084 路次原始波形及 6,056 个标签均通过。笔记本记录在 `.local/pulsedb-repair-20261220/workstation-repair.json`，中转副本保留。未复扫其他文件、未补全库或启动实验。

> **PulseDB 单文件接收进度（12月20日 17:33）**：用户已授权仅修复下述 MIMIC 异常文件。笔记本已从 Google Drive 下载至本机忽略目录 `.local/pulsedb-repair-20261220/`，校验记录为 `laptop-verification.json`。大小 366,683,085 字节、复读 SHA-256 和 MD5 与云端一致，28 字段、3,028 窗共 84,784 个引用全部可读，三路原始波形长度和血压标签检查通过。工作站旧件哈希仍与排查记录一致。上次非持久映射已失效，SMB 返回 Windows 1326，需在接收机登录。未传输、备份或替换，已移除临时链接并复核共享原有 68 个文件的路径与大小。登录后重新提供临时链接，仅传这一件，验证后备份旧件再原子替换和复读。不补其余数据。

> **PulseDB 工作站实查（12月20日 17:20，优先于下方历史快照）**：00:51:35–51 有 38 份 MIMIC 文件重新创建，名单与 10月修复项完全相同。工作站复读 245 项 SHA-256 全部匹配 10月记录，其中 38 项按相对路径排序的哈希汇总也与 Google Drive 当前校验值一致。AAMI 243/243 大小和抽样通过。未找到 12月项目传输日志，无法据此判断修复方式或归因于卸载。工作站不使用 Drive 客户端。

> **仍有一份清单外波形待修复**：工作站 MIMIC 839、VitalDB 116、索引 11，966 项与云端逐路径及大小匹配。955 份波形文件头可打开，按单窗直存和多窗引用两种格式抽查通过 954 份。另 1 份 MIMIC 内部 HDF5 结构不可读且 SHA-256 不同，未列入 AAMI 测试或 245 项修复清单。文件定位与校验值留在笔记本 `.local/pulsedb-audit/tu-station-20261220.json`。如获授权，优先单独核验并替换该文件。全库另缺 4,406 份（424.92 GiB），不自动补齐。未全量逐窗验读或逐文件比对全部哈希，未核验移动硬盘。此次未修改工作站或数据。

> **PulseDB 下载与迁移复核（12月20日）**：笔记本 10月20–21日的旧同步任务共 5,374 项，复制 708、跳过 1、失败 4,665。38 个 Errno 22 文件与迁移后发现的截断文件清单完全相同，说明下载时已出错。10月21日 15:28:06 Google Drive 桌面客户端重启卸载盘符，旧脚本至 15:28:09 连报 4,627 次路径错误，15:28:18 才重新挂载。旧移动硬盘备份不能当作完整源，勿整包回灌覆盖修复版。

> **PulseDB 笔记本与云端（12月20日）**：笔记本实查正式波形 1 份，AAMI 仅测试索引 1/243。当前云盘目录的 5,372 个 MAT 路径匹配历史清单，恢复和 AAMI 清单中的文件大小均匹配，未全量复读云端内容。按需先在目标机器盘点，再从已验收副本或云盘补差，见[恢复说明](docs/DEVELOPMENT.md#pulsedb-修复与补齐)。本轮未传输或替换数据。

> **OpenMHC 下载机验收完成（12月20日 00:44）**：续解后最终日志 SUCCESS，daily_hf 626/626、minute_trajectory 1051/1051，均覆盖 11,894 人。五组展开文件 SHA-256 复读通过，无残留 .incomplete。以下未完成进度为历史记录。接收机此前仅试读清单，原下载与共享保持原状。

> **下载机复核（12月19日 22:25）**：正式分片 daily_hf 481/626、minute_trajectory 456/1051，尚在用 `--from-downloads` 读取分卷，勿移动或删除下载源。HDF5 全部参与者与首尾日抽读、两组小时级数据、元数据、Parquet 与官方划分已核验。后台在各组解压后核验 Arrow，最后复读五组 SHA-256。下一步查看下载机 `.local/openmhc-audit/final.log` 的 SUCCESS 与错误日志。已比对 Downloads 中 66 个文件（含手工合并与展开副本），候选明细仅在本机 `.local/openmhc-audit/downloads-review.json`。本次未删除。验收后按清单复查再决定清理，保留 `datasets/openmhc/full` 和 `data`，不改动现有共享。

> **双机试读通过（12月19日）**：用户要求先验证[局域网试读小清单](docs/openmhc.md#windows-局域网传输)。首次自动认证错误 86 已通过接收机 Windows 交互登录解决。接收机在桌面会话中建立临时只读映射，读取 `openmhc.json` 共 196,956 字节，SHA-256 与仓库固定值一致，67/67 条路径、大小及 MD5 清单字段一致。接收机未复制或复读实际归档。按用户要求保留非持久映射，两机继续用各自的 Git 工作区、venv 与本机数据开发，不自动同步全量、不把共享盘当开发目录。使用结束后先断开接收机映射，再按下条关闭共享。

> **下载机传输交接（12月19日）**：完成 `watch_data.py --plan`、`--install` 与独立 `--verify`。标准包 `datasets/openmhc/full` 仅含 22 个归档、45 个其他发布文件及随包清单，共 68 个文件、40,951,799,230 字节。清单 SHA-256、发布文件 MD5、精确文件集合及本机加密共享读取检查通过，原始下载保留。仅该目录临时只读共享，用户要求暂时保持开启。访问结束后在下载机用本次关停脚本撤销共享、临时防火墙规则并还原远程管理设置，重启后也要执行该脚本。本机地址、账户、关停脚本和校验日志不入 Git。展开目录独立管理，原任务曾因新建文件只写而报错，另一路已用 `ea6f51a` 修复并续解两组，复读验收未完成，不重复启动。

> **接收机环境（12月19日）**：首次准备时已从 Git 快进到 `815de7b`，文件系统为 NTFS，项目 venv 有 h5py，完整验收前还需核对 pyarrow。若后续需要全量，先按双机说明复制标准包并在接收机独立执行 `watch_data.py --verify`。接收机的数据就绪情况须在该机独立核验。

> **下载机记录（12月19日，815de7b）**：仅整理和验证 OpenMHC Full。已快进至 0f9aebb，原展开目录通过同盘改名迁入 datasets/openmhc/data，保留 NTFS 压缩。45 项元数据、官方划分 7136/1189/3569 及 7 张 Parquet 表已通过。daily_hf 与 minute_trajectory 正在断点续解，进度及复读结果见下载机 .local/openmhc-audit。下一步确认全部格式、参与者和 SHA-256 验证结果后评估重复项，保留原始下载。参见 [双机说明](docs/openmhc.md)。开发机以小样本为主，另一台存全量，OpenMHC 两机都保留全量。其他数据按需恢复，不自动补齐 PulseDB。

> **研究暂停指令（11月6日收尾）**：用户认为当前方向跑偏，要求先收尾。**停止继续扩展研究、实验与诊断，不自动执行此前建议或恢复任何队列；后续方向等待用户重新确定。** 已完成[收尾记录](docs/session_closeout_2026-11-06.md)，只读进程核查未发现Python/Pythonw或WSL运行进程；无须终止任务。历史结果、代码、数据及本机产物保留。下方旧授权和待办均为历史上下文，不构成当前继续执行的授权。

> **长期目标（当前工作已暂停）**：用户明确先建立面向手表PPG的基础模型评测体系，再开展训练；项目为科学严谨、工程轻量的PoC。任务覆盖信号处理、HR/逐搏/PRV与健康表征；“基模更强”为待检验假设。具体实验顺序建议见[评测PoC讨论稿](docs/ppg_evaluation_poc_plan.md)，不把生产级架构或全套PPG-Bench跑完作为首个结论的前置条件。

> **历史执行授权（11月5日，现已收尾）**：四步正式评测已实施，先补六模型、统一预测器与随机初始化对照，再推进腕部健康与临床辅助、逐搏/伪影/去噪。ECSMP SDS为腕部健康信息增量主任务，PPG-BP袖带血压连续数值预测为补充（不是连续ABP波形）；不开展基模预训练或编码器微调，不恢复历史全套队列。用户质疑单路PPG血氧任务后，经原理及本机标签分布复核，SpO2移出本轮正式范围与综合性能图，旧复现/pilot保留。说明标签用量时直接写训练/验证人数。

> **下一会话先读**：[11月6日收尾记录](docs/session_closeout_2026-11-06.md)，以下仅供历史查阅：[11月6日SDS与去噪原因分析](docs/ppg_advantage_limitations_and_next_steps.md)，再读[正式扩展结果与综合图](docs/ppg_formal_expansion_results.md)。四步正式扩展运行完成，但去噪参考构造存在新确认缺陷，EMBC及依赖其训练头的EPFL两面板仅作历史结果，不能继续作为有效去噪排名。新诊断共享于`docs/results/ppg_analysis_20261106/`；旧95份证据在`docs/results/ppg_formal_expansion/`，原输入/特征/权重/预测留`.local/ppg-formal-expansion/`，均未覆盖。11月6日用户请求分析与下一步建议，不自动启动建议的重评；不预训练/微调，不恢复历史队列。历史两阶段与小样本协议不混用；原PPG-Bench/PulseDB历史工作线另见[10月31日交接](docs/session_handover_2026-10-31.md)，不照搬旧PID。

> **最新实施状态优先于历史记录**：本机已连接 `origin`，PR #1已合并，合并提交为 `30aef2c`；本地当前分支为 `main`，跟踪 `origin/main`。用户明确指定后续默认直接在 **main** 修改、提交和推送，不自动创建工作分支、worktree或PR。每台设备使用独立 **venv**，不要按Conda环境迁移设计。PulseDB的38份修复及207份补齐已全部完成；11:42复核245/245通过，完整AAMI清单243/243通过文件大小及HDF5首尾抽样验证。11月5日正式扩展已完成官方Train/CalFree患者隔离的100训练/20验证/42测试MIMIC患者、8100段映射与评测；完整AAMI及VitalDB覆盖仍未完成。最新本机结果用 `scripts/data_status.py` 查看（`.local/` 不提交Git）。项目级操作说明见 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)。

> 下方任何历史数据“已就绪”项仅描述当时核查的设备，不保证其他设备完整。日期化的迁移审计报告及机器可读错误清单属于原设备记录，不随 Git 分发；共享恢复范围以 `data_manifests/` 为准。

### 1. 当前已完成工作节点 (What Has Been Done)
- [x] **11月6日按用户要求收尾**：新增`docs/session_closeout_2026-11-06.md`，将停止推进与等待重新定向置于旧授权之上。当前未发现评测/训练Python进程；未启动任何新实验、修复、下载或预训练，未删除/改动数据与结果。去噪缺陷仍未修复，SDS原维Ridge/232秒等仍为未执行建议，不能自动续跑。研究提交`a6ce676`的GitHub run42152361354已核实success；本轮仅文档与交接更新。
- [x] **11月6日SDS/去噪原因分析完成，无新拟合**：新增`docs/ppg_advantage_limitations_and_next_steps.md`及聚合只读证据。SDS60人每折36/12/12，训练中位分MAE6.9375近传统6.9166；Any预测SD1.283对标签8.385，345份MLP最佳验证轮中位3。PCA8保留方差Any78.4%、P-P67.2%、随机约94%，不能由方差直接推出标签信息丢失。已有metadata可支持232秒中性段，尚未抽取/评测；当前120秒仅15个8秒表征均值。Apple2024核实60秒原始四光路记录（预训练另有裁剪增强）、多日片段均值+Ridge，病史分类不等于SDS，且其表征对基线不是本仓嵌套融合增量。建议先修去噪、隔离SDS压缩/时长影响；未执行新实验。
- [x] **11月6日去噪参考缺陷及解释修订**：去噪专用`prepare()`先重采样含巨大DC的原始8秒窗再去均值，默认零延拓产生边界瞬变；168窗独立DC线性恒等式核验最大误差1.44e-11，旧/先去DC参考全窗差能量占比均值61.54%（不能当中央区失真比例）。全窗RMS中位86.51对47.03，影响噪声尺度，且带通传播至中央评分区。CNN残差读未带通波形，基模残差仅读带通标准化特征，目标却保留低频；幅度收缩已从旧预测核实。旧去噪结果/图数值保留，报告顶部标记两面板待修正重评；不再据此断言基模去噪弱于CNN。没有改正式代码/数据/权重或重训；该缺陷审查限定合成去噪流程。
- [x] **11月6日正式提交CI状态补核**：`06af330`对应run42057429510为success；此前50b3561的run42056743304亦通过。11月5日旧run42027216305仍属已修复历史失败，不是当前失败。
- [x] **11月5日四步正式扩展完成**：新增`docs/ppg_formal_expansion_results.md`及20面板原始量纲综合PNG/SVG、预测器敏感性图、健康信息增量图。HR 1953份读出结果（含372旧原维线性复用）、分类765份、SDS/PPG-BP2205份、辅助年龄705份、临床606份、伪影105份、合成去噪84头；逐搏1890评分记录输出/1680唯一预测文件、91新增神经拟合，计数口径不同不相加冒充独立实验。241项本机测试通过，所有数据和结果独立审计见共享目录。保持全部编码器冻结，无预训练/微调/新依赖/云费用；历史队列未恢复。
- [x] **11月5日正式结果与科学边界**：统一16维MLP下Any在Wild的2训练+1验证比CNN低2.64bpm，Holm p=.00146；六个同数据集场景均优于随机Any，迁移未通过校正。WESAD Any/MOMENT相对传统特征平衡准确率+.055/+.067；BUT Any AUROC .872对传统.851差CI跨0，ECSMP刺激近机会水平。ECSMP60人SDS主要对照MAE6.9166，PaPaGei-P融合6.8419但差CI跨0；PPG-BP六模型未显示SBP稳定增量，DBP融合反而更差。年龄严格移除年龄协变量，传统10.05岁/Pulse融合9.88岁，未确认增量。PulseDB固定MIMIC子集非AAMI，BIDMC按46真实患者重新评测，强均值对照有竞争力，不能推广到腕部疾病/临床测量。
- [x] **11月5日逐点与去噪正式扩展**：EMBC21三种子Any/P-S/P-P/random/CNN/传统F1±50ms为.97885/.96903/.96622/.96780/.97613/.96618；60sRMSSD20.52/28.53/30.34/31.40/45.08/38.32ms。仅7人、8主比较Holm全部>=.125，保留探索性方向而不称确证。92962标量独立复算最大4.55e-13、CPU事件一致。SEGADE全部4305条逐点匹配原DaLiA，中央6秒评分共7.175h（原标注20%）；Any/P-S/P-P伪影F1 .862/.853/.850均优于手工.822，Any优于随机.849，校正通过；CNN均值.869更高。合成去噪84头及257040条EPFL外部预测完成，EMBC NRMSE Any1.016/P-S.979/random.943/CNN.812/filter1.279，EPFL滤波.239最好；不支持预训练去噪普遍优势，EPFL仅1原始人。
- [x] **11月5日CI旧失败已修复**：用户链接run42027216305对应旧7cb3948，CPU单元测试导入可选ppg_bench失败。5b9faf4已隔离小预测器CPU检查与评测专用依赖；run42035847292的Windows/Linux、Python3.10/3.12四组全部通过。旧run保持红色属于历史，不应误认当前代码仍失败。正式扩展新CI已于11月6日核实通过，见上方记录。
- [x] **11月5日正式产物保存与字节校验**：正式扩展以50b3561推送main；95份共享证据的暂存字节与`verification.json`全部一致，综合图20面板180点逐项匹配源表。所有新Python源文件除分类汇总器外本机与Git字节相同；分类汇总器原执行为CRLF且三份审计记录其SHA-256，已用精确路径属性保留该源字节，避免跨机检验误报。无算法或预测改动。模拟干净CPU环境237项检查通过、1个需要可选上游的旧集成模块按设计跳过。
- [x] **11月5日扩展方案与小样本流程完成，正式运行待确认**：六模型Any/PaPaGei-S/P/Pulse/Sigma/MOMENT及随机Any同架构，在DaLiA/Wild各6人144窗完成36份预测；训练集PCA16后17参数线性头/289参数MLP，全部预测与独立重拟合通过。PulseDB新增按需加载器，官方Train的8训练/4验证患者和CalFree另4患者，每人8段共128段；位置/患者/标签独立核验通过，Any/P/Sigma真实前向，AAMI只验读2条映射。新增BIDMC人工呼吸/SpO2、WESAD状态、ECSMP刺激、BUT小样本共25项指标独立通过；ECSMP连续120秒SDS（18/6/6人）和PPG-BP血压增量（40/10/10人）两模型24组小头通过，未取得正式收益结论。补齐111个文件179.6MB：EPFL340 noisy/1 clean、SEGADE数组、BIDMC人工呼吸与Fix；SEGADE抽24条全部唯一映射、全1920点误差0，完整4305行仍待核验，公开波形已逐段滤波/min-max。186项本机测试通过；新模型覆盖图/正式HR全模型图及通俗术语说明见`docs/ppg_expansion_plan_and_pilot.md`。既有两阶段数值未改，仅跨任务图标题改用人数。无新依赖、预训练或完整扩展；须等待用户确认。
- [x] **11月5日BIDMC患者身份纠正**：新官方Fix确认53条采集记录来自46真实患者，重复为s03386(06–09)、s11342(20–23)、s25323(38–39)。旧Any/PaPaGei-S已审计100项中92项存在患者级训练/测试交叉（25划分/种子中23种），此前53编号无交集仅为记录级检查，不能继续当严格跨患者结论。原数值/预测保留，旧报告已加纠正。新59窗小样本按原始患者分组，并对两标注CSV的一基采样点减1后归窗；人工呼吸参考独立差2.13e-14。证据`docs/results/ppg_expansion_pilot/bidmc_identity_audit.json`及`additional_tasks_independent_check.json`。旧BIDMC数值复现仍成立，不代表模型严格跨患者泛化。
- [x] **11月5日模型范围与Apple/Google论文对照复核**：新增`docs/ppg_model_scope_and_literature_analysis.md`，明确第一阶段AnyPPG/PaPaGei-S/Pulse-PPG加MOMENT、第二阶段仅AnyPPG基模案例、历史PPG-BP另含PaPaGei-P/SigmaPPG；后两者实际已评，不是因性能差或无法运行被排除。补充Pulse-PPG在Wild三人预算相对CNN减少1.84bpm[0.64,3.16]，Any两域收益更一致。Apple ICLR2024主要是人级健康信息与人口学/HR统计对照，不提供逐搏或HRV误差结论；PaPaGei-P的同人对比路线值得补入。LSM的线性/小卷积头差异说明当前Ridge结果不是能力上限；SensorFM/WBM为派生指标的长时建模，不能作为原始PPG去噪证据。调研仓参考`0cdfed1a0b552de39b30d3fcb011c6e3a2e2baf7`；建议补模型矩阵、受控任务头/随机骨干消融、一个健康信息增量任务，均为后续方案。本轮仅分析及文档更新，未启动评测、预训练、下载或恢复旧队列，未改实验结果。
- [x] **11月4日第二阶段逐搏/PRV与综合图完成**：补齐EMBC21/Biagetti腕部400Hz数据及单专家onset：7人105采集记录、21806原始/21508有效标注，正确排除人工伪影与39孤立缺样；固定7折LOSO（5train/1val/1test），AnyPPG冻结六层时序特征+26737参数头、17353参数CNN、MSPTDfast风格传统算法，14神经拟合+7传统配置、315预测全部审计通过。实际评分20725点，F1±50ms为Any .97899/CNN .97472/传统 .96618；Any−CNN差CI跨0，成功匹配间期MAE三者约16ms，传统略低但覆盖也低。60秒RMSSD误差19.13/36.07/38.32ms、SDPP9.73/23.82/21.53ms；175窗中159静息，蹲起仅1人/2窗、踏步4人/14窗；300秒仅2人4窗，不能称标准HRV人群验证。独立17073标量复算最大差5.68e-14、CPU概率差<6.3e-6且事件完全一致，149项本机测试通过。综合PNG/SVG、原始量纲分面图及复现证据在`docs/results/ppg_phase2/`；图可仅用Git内统计重绘。未开展基模预训练或编码器微调，无新依赖、旧队列未恢复。
- [x] **11月4日跨域HR下降与完整SQI完成**：相同Wild测试窗口上，Any迁移相对域内MAE增加6.53bpm[3.77,9.20]，CNN增加4.37[3.49,5.21]；Any低HR60–80贡献5.64、低ACC贡献4.04bpm，不能归因单纯剧烈运动或已证明硬件因果。完整BUT-PPG v2的3888条红通道/50人（830Good/3058Poor）已独立补齐，5折3种子60结果通过，Any/CNN/手工SQI AUROC .8723/.8340/.8528；Any−CNN CI>0，Any−手工CI跨0。手机HR可读性辅助域，不等于腕部形态质量。旧Good子集35条早期编码物理值读取及另795条RGB绿/红通道不一致问题已记录；旧数据和结果未覆盖。数据恢复清单`data_manifests/ppg_phase2_assets.json`，详细说明见第二阶段报告。
- [x] **11月4日ECG参考审计与同步限制已登记**：最终参考为`.local/ppg-phase2/reference-v3/`，DaLiA原峰重复4条、Wild7条，原列表保留、受影响PRV窗排除；31人124输出哈希通过。DaLiA人工ECG峰独立抽查F1 .99249，Wild全长自动双检测器一致性.90699；Wild300秒可用1640/2592，严格.99门槛1343窗。可靠ECG峰不代表PPG毫秒配准；仅源训练人51片段诊断出现1.75–2.45秒最优偏移，且不恒定、有周期混叠。严格ECG事件试跑`.local/ppg-phase2/beats/`保留作同步诊断，不能进入有效PPG提点排名；未使用测试标签对齐或据此调整最终人工onset协议。新主参考是PPG自身单专家起始点，PRV算法一致性不等于ECG HRV。
- [x] **11月4日第一阶段腕部HR PoC完成**：按用户授权完成DaLiA/WildPPG、传统Welch/Elgendi式峰检测、27,065参数CNN、三PPG基模及MOMENT冻结Ridge对照，未开展基模预训练或编码器微调。93组受试者split对应372次Ridge、93次CNN、93份常数对照共558结果，另4份传统输出；12:23正式独立审计627文件通过，558/558、8/8特征缓存、缺项0。全预算域内MAE：DaLiA AnyPPG7.88/CNN7.24，Wild Any11.18/CNN11.50；迁移Any17.72/CNN15.87/MOMENT16.00 bpm。Any相对CNN在3人总标签预算（含验证）有更明确收益：DaLiA差−1.94、Wild差−2.87 bpm；不支持所有基模或跨数据集普遍更强，探索性人级bootstrap未做多重比较校正。完整表/曲线/限制见`docs/ppg_hr_poc_phase1.md`，共享统计与协议见`docs/results/ppg_hr_poc/`，全部逐窗预测/权重/表征留`.local/ppg-hr-poc/`。78项本机测试通过，3项真实Ridge独立sklearn重拟合最大测试预测差5.05e-12 bpm。未改旧结果、安装依赖或恢复旧队列；现有数据足够本阶段，无新增数据下载。
- [x] **11月4日腕部样本及Wild参考纠正**：旧DaLiA三模型75项HR线性结果审计通过，Wild此前无已发布HR结果。新DaLiA64697窗补回831个跨活动窗和8个低幅窗；Wild从97554候选窗按原始官方ECG函数重算94744有效窗，修正固定上游移植漏掉100峰后阈值权重切换及RR均值取整差异。五个参考函数与当前官方源码语法树一致；相比旧参考新增1335有效窗、失去552窗、共同有效窗中3640标签改变。旧benchmark数据未覆盖，新PoC旧视图保存在`.local/ppg-hr-poc/data/WildPPG-before-reference-audit/`；以后恢复原Wild benchmark时须注明已知参考差异，不混用新旧标签。三采样率波形与时间逐行核对、4模型8组特征完成；DaLiA Any/PaPaGei-S的旧63858窗缓存经全波形身份及各45窗GPU重算后复用，839窗新增前向。Wild为自动ECG参考可用范围，ACC三分位仅为活动强度代理，不能声称真实去噪/逐搏/HRV能力。
- [x] **11月4日评测优先的PoC目标与讨论路线**：用户明确以手表PPG基模评测为当前目标，训练后置，科学严谨但保持工程轻量。已参考调研仓`229db45...`、PPG-Bench和模型原论文，形成`docs/ppg_evaluation_poc_plan.md`：建议首里程碑为DaLiA/WildPPG腕部HR、强对照、少标签与单向跨数据集迁移，再扩质量检测/逐搏PRV/去噪；冻结编码器的任务头拟合属于评测适配，非重新预训练。明确全局embedding不能代替波形/心搏输出，PRV不直接等同ECG HRV，指端临床BP不单独证明腕部能力；AnyPPG预训练含PulseDB、PaPaGei与其源队列可能重合。更新项目使命与调研入口；具体组合为讨论建议，本轮只读研究及文档更新，未启动实验、下载或调整已有队列。
- [x] **11月4日PPG噪声处理资源范围核对**：核对本仓代码、清单、本机文件与调研仓`229db45b5e1a4cb86c52e491da66dc5ea99c4b57`相关索引，详见`papers/README.md`新增专题。DaLiA/WESAD/BUT-PPG已接入下游PPG-Bench，尚无独立去噪/伪影检测/SQI评测；DaLiA和WESAD各15份受试者PKL及4采样率输出存在。BUT-PPG完整标注含Good830/Poor3058，本机Good830对PPG文件齐全、Poor0对，下载与预处理均主动过滤质量1，因此此前就绪仅指benchmark所需子集，不能直接做Good/Poor分类。TROIKA已有调研及查找脚本，未发现数据或正式接入；EPFL Synthetic、MIMIC-III-Ext-PPG及SEGADE在本轮所查旧索引中未检出，现已登记候选。用户提供的伪影benchmark提交`b307686...`完整树只有README，不能视为可运行代码；SEGADE原仓确有代码和DaLiA/WESAD/TROIKA标注文件元数据，但未下载或验证映射。EPFL直访超时，仅确认官方搜索摘要，未复核340条版本；MIMIC-III-Ext-PPG官方说明已核对，不与现有MIMIC-PERForm/PulseDB混同。仅文档更新，无新训练、下载或队列操作。
- [x] **10月31日本会话收尾与知识沉淀**：用户要求本session先收尾并整理可复用信息，未开展新实现或新实验。新增`docs/session_handover_2026-10-31.md`，汇总PPG-Bench/PulseDB边界、既有审计证据、精度/后端/PRV协议限制、DREAMT暂缓、远程优先普通文档、main/独立venv/采集记录术语等约定，并将PulseDB拆成索引映射、按需加载与划分检查、最小预测三个可验收阶段。23:03:13北京时间按已发布结果核实主队列3979/14625（线性3745、MLP234）；ECSMP成为第5份全部7对象线性完成的数据，Dalia142/350、WESAD278/525。MLP为PaPaGei-S的PPG-BP175项与RealWorldPPG25项、AnyPPG的PPG-BP34项；FP32微调69项及原生AMP单折1项另计。小型快照`docs/results/ppg_bench_handover_2026-10-31.json`，原18:04文件不覆盖。只核查结果存在性和进程，不新增指标审计；已有评测队列保持运行，机器可读进程表在`.local/ppg-bench-repro/session-close-processes.json`。核验命令后仅关闭本会话创建的55688临时预览服务（原PID34832及启动器3208），未停止评测或删除任何数据；重启后不得沿用旧PID。
- [x] **10月31日PulseDB未完成正式评测的原因复核**：本机源码检索确认现有PulseDB工具以清单、同步、修复和只读检查为主，核心Dataset仍为wrist PPG+ACC，`watch_lsm/data/pulsedb.py`和`scripts/evaluate_aami_bp.py`均不存在。PulseDB并非未曾读取：10月29日既有覆盖报告确认AAMI清单243项文件大小及HDF5抽样通过；但1340条正式索引的片段映射、按需加载、官方训练/校准/测试隔离与预测闭环未完成，训练/校准数据覆盖亦不能由AAMI测试文件清单推定。前期38份修复/207份补齐已结束，之后开发重心转到不含PulseDB的PPG-Bench，独立实现没有继续落地。已在简表补充，不把现状归结为完全没读数据、权限限制或必须租服务器。本轮仅核查代码和既有报告，未重复扫描数据、启动PulseDB训练或改动现有队列。
- [x] **10月31日PPG-BP与PulseDB概念澄清**：核对两份原始论文与固定上游预处理，明确PPG-BP为桂林219人/657段2.1秒指尖PPG及电子血压计标签，不含连续ABP；benchmark排除231号后218人/654段。PulseDB为MIMIC-III/VitalDB的同步PPG+ECG+ABP数据，公开全集5361人/5245454个10秒片段，非本机下载覆盖数。已在`docs/ppg_bench_progress.md`补充区别；PPG-BP的1750项线性结果不能视为PulseDB已评测，后者正式片段映射及完整评测闭环仍待完成。本轮不改动数据、训练队列或评测计数。
- [x] **10月31日改用普通文档交付进度**：用户确认会话目录文件名引用仍未在远端显示，并要求改用文档等简单形式；内联可视化的端到端问题仍未解决，不再声称已修复。新增`docs/ppg_bench_progress.md`，以普通表格展示4种方法、9数据集/26任务、完成数、适配微调和已审计范围，并从完整报告链接；交付GitHub文档链接及回复内核心表格，不依赖本地路径、localhost或内联组件。沿用2026-10-31 18:04:53固定快照，不将旧计数称为实时进度。本轮只整理文档，不改动评测队列、数据、权重或依赖。
- [x] **10月31日远端查看时的可视化读取引用修正**：用户报告`Error: Invalid visualization read request`并说明可能在远程查看。只读核查本机Codex26.1027.3384.0安装包中的读取实现：支持以纯文件名在按会话ID日期划分的`visualizations/YYYY/MM/DD/<threadId>/`中定位；项目绝对路径在缺少工作区映射时会被拒绝，Windows路径在POSIX路径规则下也可能在校验阶段被拒绝。已将现有修订HTML原样复制到本会话专用目录、文件名`ppg-bench-progress-fixed.html`，两份SHA-256一致；本次内联引用使用该文件名，不继续重发项目绝对路径。从安装包提取原读取方法及边界校验逻辑，在隔离测试宿主中验证文件名读取成功、36单元格完整，并复现上述两类绝对路径拒绝；证据`.local/visualizations/read-request-verification.json`明确记录IO宿主为测试替身、尚未验证远端端到端展示。远程查看是可能触发条件，不能断言已确认用户实际执行宿主或前端请求路由。此前localhost预览仅适用于执行电脑，不作为远程入口；未修改应用本体、权限、评测代码或实验结果。
- [x] **10月31日进度可视化显示修正**：用户截图显示聊天中的嵌入区整块空白，本地独立预览可显示，不能仅凭截图确认宿主加载失败的具体原因。已将矩阵、默认数量、模型明细和时间改为直接写入首屏内容，脚本仅增强点击与选择恢复；初始化兼容立即执行/文档加载，忽略无效保存状态。完成状态改为中文“完成”，避免320px下100%断行。修订片段位于`.local/visualizations/ppg-bench-progress-fixed.html`，并同步修订此前线程可视化文件；新引用使用项目内ASCII路径。736px/320px无横向溢出、36单元格选择/数量/单选状态、异常保存状态和移除交互脚本后的完整首屏均已验证，证据`.local/visualizations/verification.json`及预览PNG。另准备仅监听127.0.0.1的独立预览`http://127.0.0.1:55688/`，不是公开部署，重启后需重新启动。保持2026-10-31 18:04:53进度快照，不将本轮显示修复当作新评测进度，也未改动活动worker、数据、权重或环境。
- [x] **10月31日18:04任务与方法进度快照**：按声明的run.json及最终发布结果逐任务/模型/方法/种子/折去重统计，主队列3569/14625项：线性3412/4550、MLP157/2975，RF及默认cuDNN/AMP微调均0。PPG-BP1750/1750、BIDMC350/350、BUT-PPG700/700、RealWorldPPG175/175线性完成；Dalia132/350、ECSMP305/350，WESAD/WildPPG排队，DREAMT按用户意见暂缓。MLP157项均为PaPaGei-S的PPG-BP主要任务，单对象157/175；全部7对象范围157/1225。另有FP32微调48项及原生CUDA/AMP1项，不并入主队列。更新`docs/ppg_bench_reproduction.md`，明确四方法含义、9数据集17主要+9次要任务、平台差异及结果发布/指标审计区别；机器可读快照`docs/results/ppg_bench_progress_2026-10-31.json`。覆盖率24.4%不是计算用时进度；本轮只检查已发布结果及文档，不重新训练、改动活动worker或安装依赖。
- [x] **10月31日WSL重新核查**：当前用户的`wsl --version/--status/--list --verbose`均明确报告未安装；当前账号无Lxss发行版注册项，无匹配WSL/Ubuntu/Debian等Appx与包目录，`.wslconfig`和`C:/Program Files/WSL`不存在。结论限定为本机当前无可用WSL，不推断用户历史上从未配置。未执行安装、启用系统特性或重启；证据`.local/wsl-audit-20261031.json`。
- [x] **10月31日DREAMT直连下载器已准备**：按用户指定2.2.0获取官方MIT-LCP/physionet客户端0.2.1，提交`54ebd21308c368a9d1e8cfd8a673b111cacead0e`，安装至独立`.local/physionet-venv`。默认路由实测经过EFan TUN；新增下载器忽略系统代理，将源IP及IP_UNICAST_IF绑定到WLAN物理网卡，读取实际socket确认后获得HTTPS200；重试adapter也保留绑定，禁止跨源/代理回退。不改VPN或全局路由。新增`scripts/download_dreamt_direct.py`、交互启动器`scripts/start_dreamt_download.ps1`及10项认证/网卡/路径保护测试，全部36项项目测试通过，下载venv pip check通过。
- [ ] **10月31日DREAMT文件权限未通过，用户同意暂缓**：用户已注册账号并申请数据；首次官方Basic清单请求被拒绝，第二次普通网页登录确认成功，但DREAMT2.2.0的SHA256清单仍403。不能将账号登录成功当作项目文件权限已生效；用户确认网页可登录并表示该睡眠数据集可暂缓，已在本机窗口退出等待重试。未下载任何DREAMT数据、未保存密码或Cookie，已无下载Python进程；状态`.local/dreamt-download-status.json`为`deferred_by_user`。后续仅在用户需要时再恢复授权核验，不再反复要求注册/输入密码。2.2.0修正ACC/PSG对齐，计划保存到`datasets/ppg_bench_raw/dreamt-2.2.0/`，不覆盖原2.1.0输入或混用结果。DREAMT适合后续睡眠分期/夜间多模态研究；当前血压/年龄/剧烈运动主线可先推进其余数据，完整PPG-Bench仍须标记缺睡眠任务。其他评测进程仍在运行，本轮核查正式结果3563项。
- [x] **10月31日新增BIDMC指标复现与核查**：AnyPPG和PaPaGei-S各完成呼吸率/SpO2两任务×5种子×5折，共100项线性评测；53人训练/测试组无交集、五折五种子、预测身份与有限值、窗口MAE重算全部通过。四组均值及Student-t 95% CI均与论文表1保留两位小数一致：AnyPPG为2.56±0.18 / 2.85±0.17，PaPaGei-S为2.44±0.08 / 2.54±0.06。精确数值、原始结果/预测集合哈希和运行清单哈希已保存`docs/results/ppg_bench_bidmc_linear_partial/`。正式完成数已超过2050，FP32另计；其余BIDMC对象和原生AMP完整HPO仍运行，不把本阶段当作全篇完成。
- [x] **10月31日AMP数值路径定位**：用原PaPaGei-S收缩压失败候选、seed42/fold0的417训练/105验证窗口定位到`basicblock_list.17.conv2.conv`，本机Torch2.5.1+cu124/cuDNN9.1在FP16下首先出现非有限输出。同层相同输入和权重改用原生CUDA FP16或cuDNN FP32均有限，输出最大绝对值6.16797/6.16845、两者最大差0.002214。原生AMP与FP32单候选均完成15轮；不涉及外层测试集，不等于完整HPO已完成。新增`scripts/diagnose_ppg_bench_amp.py`，证据保存在`docs/results/ppg_bench_amp_diagnostic/`。未更改上游源码、权重或安装新依赖。
- [x] **10月31日完整搜索AMP单折试跑已完成**：原生CUDA卷积、保留AMP的PaPaGei-S收缩压seed42/fold0试跑在`.local/ppg-bench-amp-native-pilot/`完成1/1外层评测，保持每次48候选、3次验证重复、15轮上限；3份数据库均48项终态，无失败或运行中候选，COMPLETE/PRUNED分别13/35、15/33、15/33。单外层汇总MAE16.5163 mmHg，不能与论文全折均值直接比较。收尾状态phase=complete、exit_code=0，已恢复并发布Windows工作目录、刷新官方CLI汇总。独立`backend-profile.json`及`execution-profile.json`保留后端、精度、候选并行数差异，不并入默认cuDNN或FP32计数；默认cuDNN/FP16问题仍未解决，其他任务/对象稳定性待验证。
- [x] **10月31日线性并行与进度**：替换旧线性协调器（24208/20624已退出），保留活动Dalia启动器12264继续计算，不重复训练；新协调器PID35804以`--parallel-datasets 2 --adopt dalia=12264`运行，BIDMC启动器38328进入第二位置。协调器支持明确接管并核验全部7对象scope，进程退出本身不作为成功证据；状态已区分queued与缺数据。BIDMC AnyPPG完整50项已完成，PaPaGei-S继续；正式结果计数已超过2030，FP32适配结果单独计数。新增6项队列/后端保护测试与原20项测试均通过，PRV跳过策略实际CLI检查通过。
- [ ] **10月31日全套计划与PRV协议澄清**：官方PRV编码器实际0参数，微调构建器拒绝无参数编码器；论文表10/11的PRV均值与置信区间一致，支持复用MLP对照的推断，但未确认逐折复用规则。此前15050是名义报告格数，不能全当独立训练；扣除PRV的17×25=425个微调报告格后，独立计算计划改为14625，425项复用/协议核验单列，不自动计完成。启动器标记`requires_prv_protocol_clarification`，不会启动不存在的PRV编码器训练。本轮增量核查用户调研仓main `bb994f2c341ff1405c32092f6e60a2617842b050`的PPG-Bench章节，数据名单已校正；benchmark仍固定`2bca102...`。DREAMT权限、Linux/cuML RF及其余全部折数仍待完成。
- [x] **10月31日完全访问与临时目录复核**：当前收到的执行配置已为danger-full-access/never，与用户所述完全访问一致；上一轮工具配置为workspace-write，界面与当时执行配置为何不一致尚无证据，不归因于用户修改设置。此前测试报错的3个系统临时目录（tmpv5qa7b8k、tmpxa0n_ylu、tmpmlc65fqt）复核均已不存在，清理时间/机制未确认。本轮在普通用户Temp新建独立测试目录，读写及自动清理均通过；不需要迁移临时目录。项目内5份中断评测归档全部保留，其中3份线性工作目录为空、MLP归档3份文件320892字节、FP32归档5份文件666284字节，合计987176字节；不与系统测试临时目录混淆，未修改原始数据、模型权重或已完成评测结果。
- [x] **10月31日进度复核与中断恢复**：实际系统只读检查确认原6个Python队列均已退出，日志最后更新于10月30日20:40左右；退出原因未确认，不能声称一直在运行或归因于权限变化。按已发布的结果文件核实为1859项正式评测（PPG-BP线性1750、RealWorldPPG线性68、Dalia线性29、PaPaGei-S MLP12），另有FP32适配微调2项，不纳入原始精度统计。发现上游status.json比最终结果目录滞后，已修改`scripts/ppg_bench_status.py`按run.json中的已发布结果计数，排除.working及未知任务，保留原摘要计数供比较；新增3项测试，全部20项测试通过。
- [x] **10月31日本机队列已恢复**：将5份未完成任务目录完整归档到`.local/ppg-bench-interrupted/2026-10-31/`，已完成结果未改动；记录`.local/ppg-bench-repro/interrupted-20261031.json`。已获准在受限环境外恢复后台进程：主线性PID4728、补充线性31804、自动线性24208、MLP28676、FP32微调6040、MLP后续队列27172（等待新MLP PID28676）。进程映射及日志见`.local/ppg-bench-repro/resume-20261031.json`和`20261031-101225-*.log`；恢复后神经搜索数据库持续更新，6份入口错误日志为空。旧PID均失效；新PID也仅对本次开机有效。DREAMT权限、Linux/cuML RF、原AMP NaN仍未解决，不能声称完整复现完成。
- [x] **10月31日操作权限澄清与统计修复保存**：上一轮为受限操作权限，系统进程检查和系统临时目录测试曾被拦截；获准在受限环境外重试后成功。这与benchmark依赖损坏是不同问题；后续优先将临时文件放项目`.local/`，不要把操作权限限制笼统称为评测环境故障。当前已恢复完全访问，状态统计修复、新增3项测试及交接更新一并按main流程保存；已检查远端无更新。本轮没有重装依赖、重新下载数据或租用服务器。
- [x] **10月30日源码与后续MLP队列已保存**：上述资源接入、核查脚本及PPG-BP汇总已以`314a782`推送main。新增`scripts/continue_ppg_bench_mlp.py`，本机PID22356等待现有MLP启动器PID31908退出后，在同一`.local/ppg-bench-neural-mlp`目录续跑8份已就绪数据、全部7对象的原始MLP协议；已完成任务按上游运行身份复用，不额外并行占用GPU。状态`continuation.json`、日志`continuation.log`及`.local/ppg-bench-repro/mlp-continuation*.log`；关机后PID失效，重启时须先查活动进程再恢复，不照抄旧PID。该队列不含DREAMT/RF，也不代表原始AMP微调已解决。
- [x] **10月30日20:30资源补齐与结果核查**：BUT-PPG的830对有效质量采集记录文件已补齐并按50名受试者完成预处理；ECSMP最终60人、WildPPG16人也均完成预处理。除DREAMT外的8份数据、50/64/100/125 Hz共32份输出全部就绪。新增`scripts/audit_ppg_bench_ppgbp.py`核查1750项完整线性结果的5折5种子、218人覆盖、受试者无交集、测试折互斥、预测身份/有限值及血压MAE重算，全部通过；70项汇总及产物集合哈希已保存到`docs/results/ppg_bench_ppgbp_linear/`。补充`docs/ppg_bench_setup.md`固定源码/独立环境/离线权重恢复说明，恢复工具现支持新增模型清单；4份新增权重/配置SHA-256复核通过。17项项目测试、benchmark环境pip check通过，上游源码未改动。实况计数已超过1840项，仍为部分评测，原始AMP/FP32分开记录。
- [x] **10月30日正式复现资源与阶段结果**：5个专用PPG模型+PRV/MOMENT共7对象均通过真实PPG的GPU前向和小批量反向/优化检查。新增模型来源及哈希见`data_manifests/ppg_bench_assets.json`。PPG-BP的7对象、10任务、5种子×5折共1750个线性外层评测完成，收缩压/舒张压的全部均值与论文表1在两位小数上一致；其余线性任务及PaPaGei-S完整折数MLP继续后台运行。Dalia、BIDMC、WESAD、WildPPG、BUT-PPG、ECSMP官方原始数据均已补齐并完成4采样率预处理。最终使用原独立`.local/ppg-bench-venv` Python3.12，已补兼容的固定MOMENT源码0.1.5/Transformers4.54.1；不再使用此前准备但未完成的Python3.11环境，项目`.venv`未改装。17项测试通过。运行及完整限制见`docs/ppg_bench_reproduction.md`，实况用`python scripts/ppg_bench_status.py`；不能将此阶段等同于全篇复现完成。
- [ ] **10月30日神经评测与外部条件**：原AMP微调首个候选在本机产生NaN，保留失败结果；FP32单候选诊断的3次验证重复通过，正式48次搜索的串行FP32队列已另行启动，精度与TPE并行调度差异单独记录，不计作原AMP设置已复现。Windows的Optuna数据库句柄导致完成目录改名失败已通过外层恢复完成文件/原CLI续跑处理，相关完整性保护测试通过。DREAMT2.1.0仍待用户登录注册并签署该项目协议；当前非管理员Windows未安装WSL，原cuML RF后端仍待Linux环境。用户偏好先用本机，确需时再评估AutoDL等租赁，尚未产生云服务器费用。
- [x] **10月30日正式复现授权与范围**：用户明确要求补齐全部必要模型和数据、复现原工作，已覆盖此前“不自动运行全套”的限制；采用开源预训练权重，完整协议包含下游MLP和全量微调，不从头预训练基础模型。Python3.11和旧MOMENT包的准备方案已被上方最终Python3.12兼容环境取代；全部模型与8份公开数据已完成补齐，当前以顶部最新状态为准。DREAMT2.1.0当前要求为注册用户签署该项目数据协议，页面未列CITI或credential要求；用户尚未提供权限。优先本机，未开通付费服务器。
- [x] **10月30日PPG-Bench首次GPU试跑通过**：按用户要求使用现有开源PaPaGei-S权重，不预训练/微调编码器，仅拟合Ridge预测头。独立`.local/ppg-bench-venv`安装固定版本官方源码（`repos/ppg-bench`，提交`2bca102b7be2c0a9816a3872314784d2ef92555b`）；项目原`.venv`未改装，两个环境pip check均通过。官方预处理完成218人/654片段；seed42/fold0训练174人522片段、测试44人132片段，受试者无交集。GPU严格加载及冻结推理成功，输入32×1×263、输出32×512且有限，权重文件运行前后哈希一致；GPU提取表征后CPU完成官方4折内部选参，alpha100。单折收缩压MAE15.2132 mmHg，常数基线16.5888 mmHg；仅为流程运行检查，不是完整论文复现或临床结论。原始结果`.local/ppg-bench-smoke/`，报告`docs/ppg_bench_smoke_2026-10-30.md`，可复用配置`watch_lsm/configs/ppg_bench_papagei_s.yaml`。调参有4条矩阵条件数警告，最终alpha100模型float64交叉诊断最大窗口预测差约0.000119 mmHg，未替换官方结果。未运行PRV/MOMENT、全折全种子或其他任务。
- [x] **10月30日PPG-Bench资源实查**：用户确认调研仓名单错误将自行修改。当前本机PPG-BP的219人标签及657份波形已读通，231号2份波形为4200点，官方代码排除该受试者后为218人/654份；RealWorldPPG两份XLSX已读通35人/2074条300点有限记录。PaPaGei-S/P、Pulse-PPG三份权重重新计算SHA-256均匹配本地清单。PPG-DaLiA为8份活动MAT（各14或15条参与者数据），WildPPG为单份16条cell结构MAT，均非官方直接加载布局，语义等价性未核验；BIDMC/WESAD ZIP再次确认无效，DREAMT/ECSMP/BUT-PPG未找到。项目及默认缓存未发现AnyPPG/SigmaPPG/MOMENT-1-small权重；现有venv未安装ppg-bench/Optuna等依赖。硬件GTX1660SUPER 6GiB、内存约31.8GiB；完整RF需另外解决RAPIDS的Linux/WSL2环境。结论为资源足以推进部分任务接入，但完整论文复现尚未就绪。明细`docs/ppg_bench_integration_notes.md`、本机报告`.local/ppg-bench-resource-audit.json`；本轮未安装、改数据、运行benchmark或验证官方指标。
- [x] **10月30日PPG-Bench核查**：从用户调研仓进一步阅读arXiv:2610.13435v1及官方 `mannas-ai/ppg-bench`（master提交 `2bca102b7be2c0a9816a3872314784d2ef92555b`）README和部分实现，新增 `docs/ppg_bench_integration_notes.md` 并从调研入口链接。确认17个主要+9个次要任务，68组结论仅对应17乘4；调研条目的9份数据集名单与原文/代码不一致，已在本地记录但未修改外部仓。官方含PaPaGei/PulsePPG适配器、受试者分组评测与简单对照；闭集身份识别按采集记录隔离是例外。当前标准接口为单通道PPG，Watch-LSM需明确单模态/缺失ACC方案或独立多模态扩展；套件没有PulseDB任务，不能替代官方AAMI工作。建议先做PPG-BP单任务线性运行检查再扩展。本轮未安装、下载数据、执行benchmark或验证适配成功。
- [x] **10月30日调研知识入口与术语约定**：用户指定生理信号 recording 统一称“采集记录”，已加入下方行为规范并修正上一条交接措辞。核查用户维护的 `tujy859/Wearable-Physiological-Foundation-Models`，main参考提交为 `071cd9216d0eb2a262b959667ab33467b9fd1adf`；新增 `papers/README.md` 作为调研入口，连接已有综述、8份解析与外部模型/benchmark/数据集索引，并按任务映射本地实现和待验证项。根README与开工阅读规范已接入；后续选型、数据与评测设计需检查相关源更新并记录具体采用版本。本轮没有复制整仓、安装工具、自动同步或下载模型/数据，未逐项复核外部论文；PaPaGei/Pulse-PPG规模口径差异保留待核验。
- [x] **10月30日架构与辅助工具评估**：本地main已执行 `git pull --ff-only origin main`，无远端更新；检查Git跟踪的48份Python文件，其中核心包12份。当前为PPG+ACC研究原型，包含数据预处理、多采样率tokenizer、4层跨模态backbone、自监督损失及心率/步频/活动任务头；PulseDB官方片段加载器与血压评测闭环仍未实现。新增确认：两个训练入口按采集记录前3/后2划分，受试者s1同时出现在训练和验证；Dataset预处理后全部驻内存且未保留受试者/片段身份；下游YAML尚未接入训练入口，预训练部分配置项尚未消费。建议优先补数据协议、防泄漏验证、统一模型适配和实验记录，再渐进接入Ruff及轻量依赖图；重型CodeGraph暂非优先事项。本轮只做静态核查及工具官方文档核对，未安装工具、改训练代码或重跑训练/测试。
- [x] **PR #1已合并并切换main开发**：合并前最新PR提交 `a8bd7da` 的Windows/Linux、Python3.10/3.12四组CPU CI全部通过；GitHub以merge方式合入main，保留原提交历史，合并提交 `30aef2c`。本地已切换并跟踪 `origin/main`，配置 `pull.ff=only`；README及开发指南已改为同一开发者多设备直接main的流程。未删除历史工作分支。后续设备开始前先拉取，换设备前提交推送，避免覆盖另一台设备的工作。
- [x] **10月29日项目整体状态复核**：本轮迁移的代码入口、独立venv与245份数据修复补齐已完成；现有Watch-LSM为PPG+ACC自监督及心率/步频/活动下游原型，尚未具备完整PulseDB官方划分加载与血压评测闭环。核心14项测试及四组CPU CI的通过证据对应提交 `048e52f`；本轮未重复运行未改动的测试。GitHub实时确认PR #1仍为open draft、未合并，main仍为 `78650d4`；本地未提交修改仅交接文档AGENTS.md，最新数据完成状态尚未推送远端。研究优先级为核验1,340条AAMI片段映射、正式预训练基线接入、受试者隔离评测及指标重测。
- [x] **10月29日数据修复补齐完成并复核**：单worker续传于06:00:44正常结束，AAMI作业207/207通过、失败0；结合首轮修复38份，总计245/245、48,372,845,860字节（45.05 GiB）已验证。11:42后台锁已释放，本地955份波形均通过HDF5打开检查；完整AAMI清单242份患者文件及官方测试索引共243项，文件大小及HDF5首尾波形/标签抽样均通过。报告 `.local/data-status.json`、`.local/aami-file-coverage.json`。现有原始文件未全部对照云端哈希，正式索引片段偏移语义尚未核验。
- [x] **10月29日01:16 后台状态与续传复核**：首轮于00:24结束，最终181/245份通过（修复38/38、补齐143/207），剩余64份均为 DriveFS `Errno 22` 读取失败，未新增通过文件。本地891份波形重新执行 HDF5 打开检查全部通过。已保存首轮日志到 `.local/data-transfer-first-pass*.log`，并以单worker重新启动AAMI后台任务（PID604），锁已持有，正在本地复核并跳过已验证文件后重试失败项；降低并发能否改善云盘读取仍待观察。
- [x] **21:48 本机数据进度复核**：38/38 份损坏文件已修复并验证；AAMI 缺失文件已补齐143/207份。总计181/245份通过校验，已验证约20.66 GiB/计划45.05 GiB；剩余64份中2份传输中、40份待处理、22份本轮重试耗尽（DriveFS 读取报 `Errno 22`）。后台锁仍持有且日志持续增长。本地891份波形 MAT 全部通过 HDF5 打开检查；该扫描不等于全部原有文件已对照云端哈希。
- [x] **Windows/Python 3.12 独立 CPU/GPU venv 实测通过**：CPU 构建及 CUDA 12.4 构建分别安装验证；当前 `.venv` 为 PyTorch `2.5.1+cu124`。`pip check`、14 项测试、4 份模型精确哈希、checkpoint 严格加载与 CPU/GPU 合成前后向均通过。真实 wrist 634/435 窗口完成 CPU、GPU 各一轮预训练及 CPU 一轮下游训练。结果仅用于 smoke check。公共锁已排除本机 wheel 地址和 Torch；更新用 `scripts/lock_environment.py`。构建清单明确 pin 到 `+cpu`/`+cu124`，避免 pip 将另一构建误判为已满足。
- [x] **远端修复与多平台检查已就绪**：修复经 [PR #1](https://github.com/tujy859/Watch_LSM/pull/1) 合并至main；合并前最新提交的Windows/Linux、Python3.10/3.12四组CPU CI均通过。其他设备直接使用main。
- [x] **新设备完整 AAMI 文件清单已建立**：`pulsedb_recovery.json` 明确为本次迁移差集，不能代表空白设备的完整数据集；新设备使用 `pulsedb_aami.json` 的242份患者文件 + 官方测试索引（共243项）。测试防止把缺失差集误作完整定义；正式片段索引语义仍待加载器核验。
- [x] **数据修复后台作业已完成**：使用venv的Windows后台任务按明确清单处理，日志 `.local/data-transfer.log`、`.local/data-transfer.err.log`，状态 `scripts/data_status.py`。245份修复补齐全部通过，后台正常结束。
- [x] **恢复源码版本控制**：已在保留全部工作文件的前提下抓取原远端历史并重建本地索引，分支 `codex/multi-device-repair` 基于原 `main`。尚未合并任何远端分支。
- [x] **venv 与 CPU/GPU 入口已实现**：新增 `pyproject.toml`、CPU/CUDA 12.4 构建清单、安装/锁定/诊断脚本、统一路径与设备选择，以及 Windows/Linux CPU CI；安装结束必须通过实际反向步骤才能标记环境就绪。
- [x] **数据修复工具与故障保护已实现**：`scripts/sync_pulsedb.py` 支持明确profile、断点前缀校验、流式SHA-256、本地复读、HDF5首尾抽查、原子替换与进程锁；恢复/失败保护测试已通过。245份实际修复补齐作业已完成并复核。
- [x] **迁移代码问题已修复**：训练入口采用项目根目录/本机配置，支持显式设备、worker 与 CPU batch 默认值；预训练实际读取 YAML，微调缺失 checkpoint 时需显式 `--from_scratch`；清理旧硬编码路径与危险的默认全库同步入口。
- [x] **多设备与云端源评估完成**：确认现有远端为 `tujy859/Watch_LSM`（main）。远端 86 份文件本机均存在，除 `.gitignore` 外内容一致或仅换行不同；11 份此前已有的本地同步/下载脚本与 AGENTS.md 未同步至远端。多设备方案见 [`docs/multi_device_and_data_plan_2026-10-28.md`](docs/multi_device_and_data_plan_2026-10-28.md)。本次未修改远端或建立新 Git 历史。
- [x] **Google Drive 源已确认可访问**：连接器和经授权的 G 盘只读访问均正常；先前沙箱内无法访问盘符不代表未挂载。全量元数据扫描确认 5,361 份患者 MAT + 11 份索引，约 602.74 GiB；本机缺失 4,613 份患者文件，38 份损坏文件均存在云端更完整副本。清单位于 `docs/source_assessment_2026-10-28/`。
- [x] **修复与补齐容量已核算**：修复 38 份需完整重拷 12.23 GiB；按 AAMI 文件名映射补齐 207 份需新增 32.82 GiB，两者不重叠。组合传输约 45.05 GiB、净增约 40.71 GiB。仅评估，未批量传输或替换数据；正式索引片段映射仍待验证。
- [x] **云端源内容抽查通过**：对损坏清单中的 `p095776.mat` 完整读取云端 33,035,504 字节并计算 SHA-256，HDF5 首个 PPG 波形读取成功；本次耗时约 150.5 秒，包含云盘拉取等待，后续应先小批量测吞吐。其余源文件仅做元数据核对，未替换本地副本。
- [x] **2026-10-28 迁移核查完成**：逐个打开 PulseDB 748 份波形文件与 11 份索引；另抽查 3 份正常文件的实际 PPG/ECG/ABP 与血压标签，均成功读取。这里只验证打开与抽样内容，未执行全量哈希或全部波形读取。
- [x] **本机模型运行验证通过**：PaPaGei-S/P、Pulse-PPG、Watch-LSM 四份 checkpoint 均通过 `weights_only=True` CPU 反序列化；Watch-LSM checkpoint（epoch 2）严格加载成功，并在 GTX 1660 SUPER 6 GiB 上通过合成输入前向运行。本机已有 Conda `dl` 环境，PyTorch 2.5.1 / CUDA 12.4 可用，但缺少 `h5py`、`mat73`、`gdown`、`wfdb` 等项目依赖。
- [x] **迁移文档差异已记录**：VitalDB 50 份 NPZ 全部可读，合计 9,994 窗口，实际只含 PPG/ECG，没有 ABP；Pulse-PPG 权重实际位于 `models/weights/pulseppg/pulseppg/experiments/out/pulseppg/checkpoint_best.pkl`。实验 1-6 脚本与已有结果均在，但实验 4 使用随机初始化编码器，不能作为已加载 PaPaGei 权重的实验结果。
- 以下为 **2026-10-21 源设备历史交接记录**，完整性与外置备份状态应以本机复核为准：
- [x] **基模权重已就绪**：已下载并验证 PaPaGei-S/P（ICLR 2025, 5.8M/5.0M）与 Pulse-PPG（UbiComp 2025, 28.5M Transformer）。
- [x] **长程连续配对基准已就绪**：
  - `datasets/mimic_perform/`：400 例 ICU 重症患者 10 分钟连续 125 Hz PPG+ECG+Resp 波形。
  - `datasets/vitaldb_1min/`：50 例手术患者 9,994 个无缝对齐 1 分钟连续窗口（166.6 连续小时）。
- [x] **穿戴自由生活多模态已就绪**：WildPPG（216 小时野外 4 部位 PPG + IMU）、PPG-DaLiA（8 类日常动作精修版）。
- [x] **PulseDB v2.0 核心基准已就绪（137.12 GB 本地物理资产）**：
  - 波形数据：748 例 MIMIC-III 患者全部切片（126.88 GB，经 `h5py` 100% 校验结构完整无损）；
  - 官方基准索引（11/11 全量通过校验）：包含 `Train_Info.mat`（3.58 GB, 90.2 万个切片）、`PulseDB_Info.mat`（2.51 GB 全量人口学与生理指标）、`AAMI_Test_Info.mat`（国际标准临床测试集）、`CalFree_Test_Info.mat`（无校准泛化测试集）等。
- [x] **跨设备规约收敛**：确认采用**“全项目相对路径”**机制，杜绝绝对硬编码路径，确保项目整体拷贝至任何 Windows 设备均可即插即跑。
- [x] **移动硬盘极速同步脚本已就绪**：开发了 [`scripts/sync_to_external.bat`](scripts/sync_to_external.bat) 与 [`scripts/sync_to_external.py`](scripts/sync_to_external.py)，基于 Windows 原生 16 线程 `robocopy` 自动过滤 `.venv`（3.3万个碎文件）与缓存垃圾，支持增量断点续传。
- [x] **D 盘根目录镜像备份已就绪**：已全量同步至 `D:\Watch_LSM`（139.41 GB，1,925 个核心文件，0 失败），并实测通过 HDF5 路径验证，可直接作为移动硬盘中转站或独立运行。

### 2. 接棒 Agent 下一步待办事项 (Next Steps for Incoming Agent)

**当前状态：按用户要求已暂停并收尾。以下未勾选事项全部保留为历史备忘，不是活动任务队列；不得自动执行。下一次先依据用户重新确定的方向开展工作。**

- [ ] **优先处理11月6日诊断，当前仅提出方案**：待用户确定下一步后，先在独立新版协议中修复去噪DC/重采样边界，明确目标频带并加入零噪/低噪保真检查；再给CNN、随机与预训练特征一致的原波形/尺度入口。SDS先复用缓存比PCA8与原维Ridge，再独立比120秒/232秒，编码片段仍8秒；更长单次编码另验兼容性。保持冻结、无预训练，不把反复查看过的60人消融当独立健康确证，不覆盖旧结果。
- [x] **第三阶段正式运行完成**：六模型/受控预测器/随机对照及扩展任务已完成，见11月5日报告；去噪有效性因11月6日新缺陷需重评，其余结果数值保留。不恢复旧全套队列，不把试跑分数纳入正式胜负图。
- [x] **完成手表PPG评测PoC首两阶段**：HR/少标签/单向迁移、人工腕部onset/60秒PRV、手机SQI及综合图已完成；结论以两阶段报告为准，不以预设胜出为验收条件。
- [ ] **优先验证PRV收益与迁移解释**：下一研究扩展可补独立腕部人工标注、训练种子和同架构随机权重消融；跨域HR在新的开发集检验低HR覆盖和校准。DaLiA/Wild的ECG到PPG毫秒对齐未解决，不恢复旧ECG试跑作为有效提点排名。保持评测优先，不自动预训练。
- [ ] **后续去噪/健康任务按可靠标签推进**：BUT完整SQI已完成，不再重复补Poor；SEGADE到DaLiA时间轴、EPFL配对去噪、TROIKA强运动及疾病标签仍需任务化核验。PulseDB映射及预训练患者重合边界未解决，暂不把既有指端血压结果当成手表血压能力。
- [x] **完成PPG-Bench最小评测试跑**：PaPaGei-S + PPG-BP收缩压单任务/单折/单种子，GPU提取特征、CPU线性拟合已通过；见`docs/ppg_bench_smoke_2026-10-30.md`。只验证冻结开源编码器路线，不代表自研Watch-LSM或全套benchmark已复现。
- [ ] **执行已授权的PPG-Bench正式复现**：先推进已就绪8份数据、5份专用PPG模型与PRV/MOMENT对照，保留原5折5种子、内部选参和4类下游协议。优先本机；DREAMT已注册并验证网页登录，但2.2.0文件仍403，用户同意暂缓；RF需解决Linux/cuML环境，后续更大算力再评估租赁。继续检查`.local/ppg-bench-repro/`；原始数据、权重和实验产物不入Git，PulseDB官方评测独立保留，未补DREAMT前不能宣称全篇复现。
- [ ] **历史全套队列接棒（非当前优先）**：以下为10月31日历史状态，11月4日确认原队列未运行且未恢复；若以后恢复，先运行`python scripts/ppg_bench_status.py`，查看预处理、`automatic_continuation`、`mlp_continuation`与`adapted_backend_pilot`；不要重复启动仍持锁的队列。8份公开数据下载与预处理已完成，无需重复下载；截至23:03，`.local/ppg-bench-auto`的BIDMC/BUT-PPG/ECSMP完成，Dalia/WESAD部分完成，WildPPG排队。正式线性输出在`.local/ppg-bench-reproduction-py312`与`...-extra`，MLP及7对象后续队列在`.local/ppg-bench-neural-mlp`，FP32适配微调在`.local/ppg-bench-neural-fp32`。PaPaGei-S的PPG-BP/RealWorldPPG MLP均完成，全部公开数据MLP续跑已在运行。原生AMP完整搜索单折已完成，后续先验证更多任务/对象再扩展，保持后端结果隔离；新增线性结果待扩大独立指标审计。仍需其余所有折/种子/任务、PRV报告复用规则、DREAMT与Linux/cuML RF，不能声称全篇完成。
- [ ] **按调研入口推进具体选型**：后续开工先读 `papers/README.md`；涉及基模、数据集、benchmark或评测协议时，查阅用户调研仓相关最新内容，再核验原论文和官方实现，记录采用的提交与本地证据。现有历史分析无需整体复制或覆盖；持续自动同步尚未实施。
- [ ] **统一研究数据与实验契约**：先明确样本的受试者ID、记录ID、片段位置、采样率、标签来源及官方split；修复现有wrist入口s1跨训练/验证的问题，为PulseDB加入按需读取及划分交集检查。统一基模输入/embedding接口，核对配置项实际消费情况，保存每次运行的有效配置、Git版本、数据划分与权重哈希、种子及指标。辅助工具接入仅为建议，尚未实施。
- [x] **完成 AAMI 补齐及失败重试**：10月29日06:00全部完成，11:42复核修复38/38、补齐207/207通过，后台正常结束；955份波形HDF5打开检查及完整AAMI清单243项大小/首尾抽样均通过。无需再次启动下载；本机覆盖报告保存在 `.local/`。
- [ ] **扩展其他硬件与上游验证**：本机 CPU/GPU 与 Windows/Linux CPU CI 已实测；其他具体 GPU、macOS MPS 仍需按实际设备验证。上游 repos/ 历史快照还需独立版本核验，不把核心库通过视为全部基模复现完成。
- [ ] **修复历史实验解释与划分**：路径入口已处理；实验4的正式预训练权重接入、实验4/6受试者隔离划分与指标重测仍待独立研究任务，不把本轮环境恢复当成这些实验已经复现。
- [ ] **核验官方索引片段映射与有效覆盖率**：AAMI 索引1,340条记录含MIMIC674条、VitalDB666条；按 `Subj_Name` 下划线前缀映射的242份患者文件及测试索引已全部在本机通过大小与抽样验证。仍需正式核验名称和片段偏移映射，逐条确认1,340条记录可读取；文件齐全不能代替完整官方AAMI测试已复现。
- [ ] **构建标准相对路径数据加载模块**：在 `watch_lsm/data/pulsedb.py` 中编写基于 `PROJECT_ROOT` 的 PulseDB Dataset 与 DataLoader；先完成官方索引到实际片段的逐条核验，再按需读取本机已验证覆盖的患者文件，不硬编码早期748人的规模。验收步骤见本次会话交接。
- [ ] **建立 AAMI 血压基准评测脚本**：编写 `scripts/evaluate_aami_bp.py`，加载 PaPaGei 或 Pulse-PPG 预训练表征，评估在 AAMI 标准测试集上的无校准（CalFree）与单点校准（CalBased）收缩压/舒张压 MAE 与 SD。
- [ ] **多模态 PPG+ECG 跨模态重构探索**：基于 `mimic_perform` 与 `pulsedb`，探索单模态 PPG 推理虚拟 ECG / 血压的生成网络。

### 3. 避坑指南与关键技术决议 (Critical Decisions & Caveats)
- ⚠️ **文件数和总容量不能证明完整**：迁移初查发现38份截断 MAT，实际剩余错误随后台修复变化，以本机状态为准。原有可打开文件未全部对照云端哈希。BIDMC/WESAD 的 `.zip` 也不是有效 ZIP，不能当作可用数据集。
- ⚠️ **不要直接复用现有指标作为泛化结论**：实验 4 未加载官方预训练权重；实验 4/6 随机划分具有重叠的滑窗，存在数据泄露风险。已有指标只是历史探索产物。
- ⚠️ **切勿盲目全量下载 PulseDB**：PulseDB v2.0 全量 5,374 个未压缩 MAT 文件实际高达 **602.74 GB**！当前本地下载的 137.12 GB 精选集已包含上百万个样本，足够训练与评测。不要一次性全下以免撑爆磁盘。
- ⚠️ **严格使用相对路径**：代码中严禁写入类似 `r"C:\Coding\Work\Watch_LSM\..."` 的绝对路径！统一使用 `Path(__file__).resolve().parents[...]` 定位项目根目录。
- ⚠️ **防止数据泄露（Data Leakage）**：训练和评测必须严格遵循 PulseDB 官方给出的 `Train_Info.mat` 与 `AAMI_Test_Info.mat` 等索引划分，严禁以片段（Segment）为粒度随机切分训练测试集。

---

## 二、项目使命与技术路线 (Mission & Architecture)

- **当前核心定位（2026-11-04用户明确）**：建立面向**手表PPG的基础模型评测PoC**，先用公开数据、公开权重和必要的下游适配，客观检验基模相对传统方法与小型监督模型的收益；随后根据证据决定预训练、微调或其他训练工作。工程保持轻量，科学划分、对照与证据必须可靠。
- **评测范围**：
  1. **信号处理与抗伪影**：分别评价质量识别、配对波形恢复和真实运动下的任务鲁棒性。
  2. **生理参数与提点**：区分窗口HR、逐搏位置/间期和PPG PRV及其与ECG HRV的一致性；ACC辅助作为独立比较条件。
  3. **健康表征**：血压、疾病筛查和年龄等作为候选任务，明确腕部/指端来源、标签、人口学混杂和预训练暴露。年龄回归不直接等于生物年龄，公开数据上的BP回归不等于临床器械验证。
- **近期建议**：首先闭环腕部HR、跨数据集与少标签比较；质量/逐搏/PRV和去噪逐步增加。此前PulseDB与PPG-Bench资产及结果继续保留，具体实施以当轮用户目标为准。[讨论稿](docs/ppg_evaluation_poc_plan.md)

---

## 三、环境依赖与运行规约 (Environment & Conventions)

- **Python 环境**：每机独立 `.venv`，Python 3.10-3.12；不继承系统 site-packages，不复制环境目录。
  - Windows 解释器：`.venv/Scripts/python.exe`；Linux/macOS：`.venv/bin/python`。
  - `python scripts/bootstrap_env.py --backend cpu`，Windows/Linux NVIDIA 可选 `--backend cu124`。
  - 运行时 `--device auto/cpu/cuda/cuda:0/mps`；本机挂载路径、硬件偏好写入被忽略的 `watch_lsm.local.toml`。
  - 核心依赖以 `pyproject.toml` 为准；平台公共依赖锁定与 torch 构建清单分开，完整本机 freeze 保存在 `.local/`。
- **代码路径定位标准范式**：
  ```python
  from pathlib import Path

  # 统一以当前脚本/模块所在位置推算项目根目录
  PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 假设脚本在 scripts/ 下
  DATASETS_DIR = PROJECT_ROOT / "datasets"
  MODELS_DIR = PROJECT_ROOT / "models"
  ```
- **Git 版本控制红线**：
  - 用户于2026-10-29明确指定：本项目仅一位开发者在多台设备上使用，后续默认直接在 `main` 修改、提交和推送，不自动创建工作分支、worktree 或 PR；另有用户明确要求时再采用其他流程。
  - 每台设备开始前检查工作区并执行 `git pull --ff-only origin main`，切换设备前提交并推送；保留未提交修改，遇到分叉先检查并解决冲突，不强推覆盖其他设备的提交。
  - 严禁将 `datasets/`、`models/weights/` 等任何大于 10 MB 的二进制数据文件提交进 Git；
  - 所有的索引清单以极小的 JSON/CSV 保存在 `data_manifests/` 或 `docs/` 下。

---

## 四、本地已就绪资产全景大账本 (Verified Local Assets)

### 1. 预训练基模权重 (`models/weights/`)
| 模型名称 | 来源/发表 | 参数量 | 预训练数据规模 | 权重路径 |
| :--- | :--- | :---: | :---: | :--- |
| **PaPaGei-S** | ICLR 2025 (Nokia Bell Labs) | 5.8M | 400k 小时穿戴 PPG | `models/weights/papagei/papagei_s.pt` |
| **PaPaGei-P** | ICLR 2025 (Nokia Bell Labs) | 5.0M | 脉搏波形态专家 | `models/weights/papagei/papagei_p.pt` |
| **Pulse-PPG** | UbiComp 2025 (UIUC) | 28.5M | 百万级连续脉搏波 | `models/weights/pulseppg/pulseppg/experiments/out/pulseppg/checkpoint_best.pkl` |

### 2. 本地数据集大账本 (`datasets/`)
| 数据集名称 | 存放路径 | 规模与内容 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **PulseDB v2.0** | `datasets/pulsedb/` | 2026-10-29核查：955份患者波形文件通过HDF5打开检查；完整AAMI文件清单243项通过大小及首尾抽样。此前748份/137.12 GB属于补齐前历史规模；正式片段映射及训练/校准覆盖仍待核验 | 血压估计、官方AAMI数据划分评测与跨人群无校准泛化研究 |
| **MIMIC-PERForm** | `datasets/mimic_perform/` | 400 位重症监护患者，每人 **10 分钟连续未切片** 125 Hz PPG+ECG+Resp（共 268 MB） | 长程连续时序自监督、呼吸率估计、PPG 跨模态生成 ECG |
| **VitalDB 1-min** | `datasets/vitaldb_1min/` | 50 例手术患者，**9,994 个 1 分钟窗口**（166.6 小时 PPG+ECG，没有 ABP；连续块经筛选，不能假定整例无间断） | 长窗口表征与 PPG/ECG 配对研究 |
| **WildPPG** | `datasets/wildppg/` | 216 小时自由生活非受限多部位 PPG + 3D IMU（602 MB） | 穿戴真实运动抗噪、多身体部位（腕/胸/头/踝）域适应 |
| **PPG-DaLiA** | `datasets/ppg_dalia/` | 8 类本地活动文件（坐/走/桌上足球/骑行/楼梯/办公/驾车/进餐）手腕 PPG+ECG+ACC（367 MB） | 运动状态分类、运动伪影消除 |
| **PPG-BP** | `datasets/ppg_bp/` | 219 例患者，含收缩压/舒张压、高血压、糖尿病、脑梗死等 10 项临床疾病标签 | 临床慢病分类与下游少样本微调 |

---

## 五、Agent 交互与协作行为规范 (Rules for Agents)

1. **接盘第一步**：每次接到任务，通读本文件，明确当前处于哪一个工作节点；开始或恢复开发时同时阅读 [调研与工程选型入口](papers/README.md)。用户维护的 [Wearable-Physiological-Foundation-Models](https://github.com/tujy859/Wearable-Physiological-Foundation-Models) 是长期领域参考源；涉及模型选型、数据集、benchmark与评测协议时按入口查阅相关最新资料，采用前核对原论文/官方实现并记录参考提交。访问失败时明确所用旧版本及限制，不把调研收录等同于本地实现完成；
2. **代码编写规范**：
   - 保持文档与注释完整；
   - **表达约定（11月5日用户要求）**：面向用户直接写训练/验证人数、观测时长与评测场景；不用未经解释的“全预算”等自定义简称。首次出现任务头、冻结、PRV等术语时给出简明解释；“全预算”历史字段只指留出测试人后全部可用训练/验证标签，不包含测试标签。
   - **术语约定**：生理信号的 recording / record 统一称“采集记录”，record list 称“采集记录列表”，不称“录音”；受试者、采集记录与切片窗口是不同层级，描述划分时须明确层级；
   - 永远使用相对路径；
   - 输出数值与时间范围时，严禁使用单半角波浪号（使用 `-` 或 `～`），转义文本中的美元符号（`\$`）；
3. **交接最后一步**：在向用户交付成果或会话结束前，**必须自动更新本文件【一、当前动态工作交接看板】中的状态与下一步待办**，为下一位 Agent 铺平道路。
