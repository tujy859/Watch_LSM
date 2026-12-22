# Watch_LSM 交接：PulseDB 数据和 OpenMHC 论文复现

更新日期：2026-12-20（北京时间）。本轮补齐交接，只读核对资料，未启动训练、下载、传输或清理。

## 接手先看

- **PulseDB**：工作站上此前发现的那一份坏文件已修好。完整库仍有缺口；用到哪个任务，就按那个任务的官方清单补差。
- **OpenMHC**：笔记本上的 Full 发布包和展开数据已验收。首轮建议在笔记本直接使用现有数据跑小时级预测的小样本基线，核对计分后再训练 DLinear。工作站的 OpenMHC 全量状态没有在本轮验证。

## 1. PulseDB：按任务补齐，不回灌整个旧盘

- Tu-Station 的单文件修复日志记录了替换前备份、替换后 SHA-256/MD5 一致、HDF5 逐引用可读；修复文件的 28 字段、3,028 窗和 84,784 个引用已通过。此次仅查阅原验收，未重新审计全库。
- 工作站原盘点：MIMIC 839 份、VitalDB 116 份、索引 11 份，均与云端路径和大小匹配；另缺 4,406 份（约 424.92 GiB），无需起手补齐。AAMI 243 项已对过大小并做波形抽样；还需把官方测试索引的 1,340 条记录逐条映射到受试者文件和片段位置。文件齐全和评测可复现是两道验收。笔记本不要套用工作站的覆盖率。
- **下次开工顺序**：先定目标机器与 AAMI/其他子集 → 读取 [DEVELOPMENT.md](DEVELOPMENT.md#pulsedb-修复与补齐) 和 `data_manifests/` → 用目标机实际清单做缺失与异常列表 → 优先用已核验文件，缺的才从 Drive 或移动硬盘验后补齐。每个替换件先写暂存、验大小/哈希和 HDF5，再归位；旧盘不能整包覆盖正式数据。
- 核对 `Train_Info.mat`、`AAMI_Test_Info.mat` 等官方索引，保存成功映射/未映射原因及数据口径；按受试者隔离，CalFree 和 CalBased 分开。原始文件、哈希日志和逐条映射仅留本机忽略目录。本地证据入口：`.local/pulsedb-audit/`、`.local/pulsedb-repair-20261220/workstation-repair.json`。
- 笔记本 `Z:` 是工作站共享目录的另一个入口；两处不是备份。正式数据用本机盘，跨机仅传验收后的包或明确需要的文件。待清理副本和临时共享保持现状；删除前复验独有文件并另行确认，不在研究启动时顺手删。

## 2. OpenMHC：先复现 24 小时预测的基线，再开始训练

**现有数据（Tu-Laptop）**

| 内容 | 本机情况 |
| --- | --- |
| `datasets/openmhc/full/` | 68 文件，含发布清单；原包供留存与将来迁移 |
| `datasets/openmhc/data/` | 已展开；Full，11,894 人，数据版本 `2026-11-01T16:55:53.793587Z` |
| 官方参与者划分 | 本轮重读：训练 7,136、验证 1,189、测试 3,569，三组无交集 |
| `hourly_trajectory/` | 22 个 Arrow 分片，可作为小时级预测输入 |
| 小时级预测默认有上限索引 | 本机重算：训练 1,621 人 / 83,510 窗；验证 289 人 / 16,061 窗；测试 827 人 / 43,563 窗 |
| 论文训练窗口径 | 本机无上限索引训练同为 1,621 人、596,047 窗；正式复现使用论文的训练口径和有上限的验证/测试口径，先检查训练入口实际用哪个索引 |
| 本机依赖 | Watch_LSM venv：Python 3.10.20、PyTorch 2.14.0、PyArrow 25.0.1、h5py 3.16.0、datasets 5.0.1；笔记本显示 Intel Arc，未验证加速后端 |

原验收日志 `.local/openmhc-audit/final.log` 为 SUCCESS；626 个 `daily_hf` 和 1,051 个正式 `minute_trajectory` 分片都覆盖 11,894 人，另有 4 个分钟缓存 Arrow，不算正式分片。两台机器分别验收，参见 [OpenMHC 双机说明](openmhc.md)。正式包和展开目录都保留。

**首轮执行顺序（建议，下个实验会话才执行）**

1. **固定版本与输入。** 读[论文 v4 的 Track 2B / Appendix G](https://arxiv.org/html/2607.16235v4)、[官方预测 README](https://github.com/AshleyLab/OpenMHC/blob/main/src/forecasting_evaluation/README.md)、[官方数据配置](https://github.com/AshleyLab/OpenMHC/blob/main/configs/forecasting/data/default.yaml)。论文称 Track 2B，当前代码 README 标为 Track 3，按 24 小时预测任务核对。固定上游 Git 提交、数据版本和使用的索引；另建实验环境，不升级 Watch_LSM 现有 venv。将 `MHC_DATA_DIR` 指向本机已展开的 `data`，无需再次下载。产物放 `.local/openmhc-repro/`，不用共享盘直接训练。
2. **先跑一个免训练基线。** 在官方固定验证划分取小批窗口做冒烟，用 Seasonal Naive（前一天同一小时），先核对心率/手表步数的预测形状、单位、缺失掩码、用户和窗口数；然后再扩大到完整验证集。官方命令入口是 `mhc-forecast-eval model=seasonal_naive`，默认行为可能是整套测试；先用固定版本的 API/配置明确限制验证样本和输出目录，别直接运行默认整套。
3. **再训练一个 DLinear。** 先用官方训练人群小批窗口、单种子，检查训练损失有限、归一化仅从训练数据估计、checkpoint 能复载、与 Seasonal Naive 可在同一组验证窗口评分；然后按论文训练口径扩大。DLinear 可用 [官方评估入口](https://github.com/AshleyLab/OpenMHC/blob/main/src/forecasting_evaluation/README.md#checkpoints-and-releases)复核发布权重，加载权重跑分与自己训练是两项结果。Windows 上先做 CPU 冒烟，扩量前实测另一台机器的可用算力、磁盘空间和数据状态。首轮验收是链路正确、指标可重复，不要求 DLinear 必须超过基线。
4. **区分论文复现与简化实验。** 锁定模型与预处理后再读官方测试集。记录两模型在相同人/相同目标小时的 MAE、有效小时和 fallback 比例；对照 Appendix G 的按人计分。只做心率与步数、训练用小样本或改了评分窗口，标“局部复现”；与 Table 4 对比分数时再对齐所有通道、样本和汇总。历史缺失别压扁日历；预测输入截断在当时，论文按事后有效天筛选与上线覆盖率分开报告。
5. **如果目标是复现穿戴基模本身**，另起实验：先跑官方 WBM/LSM-2 的发布检查点和固定评测，再决定预训练。来源：[官方仓库](https://github.com/AshleyLab/OpenMHC)、[用户调研仓 OpenMHC 条目](https://github.com/tujy859/Wearable-Physiological-Foundation-Models/blob/main/docs/datasets/wearable_datasets.md#openmhc)。OpenMHC 是心率、步数、睡眠等派生数据；[PulseDB](https://github.com/pulselabteam/PulseDB) 是波形/血压任务。两个项目共用工程仓可以，数据与结论不要混用。

