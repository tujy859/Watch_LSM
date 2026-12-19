# OpenMHC Full 双机管理

两台机器都保留 OpenMHC 全量。开发机上的其他数据集按需恢复，PulseDB 仅盘点。Git 只传脚本、文档与清单。不要提交样本、参与者列表、校验日志或本机配置。

从仓库根目录使用本机独立 venv。解压工具需要 Windows NTFS，验证需要 h5py 和 pyarrow。data_manifests/openmhc_full.json 摘自随包 openmhc.json 的 67 项发布记录，另用 SHA-256 固定清单本身。

## 原始包

- 用 `python scripts/watch_data.py --plan` 核对 Downloads 内四个编号 ZIP 和分卷布局、文件大小。
- 开发机可直接执行 `python scripts/unpack_openmhc.py --from-downloads`。指定 `--groups daily_hf minute_trajectory` 只处理这两组和公共元数据。
- 如需标准化传输包，预留额外 41 GB 以上空间后用 `python scripts/watch_data.py --install` 生成 datasets/openmhc/full，保留源下载。也可以直接在另一台电脑按相同下载布局操作。
- 将标准包独立传到另一台机器的相同相对路径后执行 `python scripts/watch_data.py --verify`，再执行 `python scripts/unpack_openmhc.py`。不要普通复制展开目录。逻辑大小约 880 GB，压缩后的实际占用随盘而异。解压时剩余不足 35 GB 会停止。

## 恢复与验收

同一时间只运行一个解压进程。中断后重跑相同命令。gzip 需要从头顺序读取，状态中的 files 统计本轮归档成员，含缓存和元数据。已有文件逐字节比对，临时文件前缀一致才追加，遇到不一致先查原因。每组完成后才替换本机 SHA-256 清单。

运行 `python scripts/verify_openmhc.py --audit .local/openmhc-audit`。检查发布清单、元数据、NPZ、官方划分互斥性、HDF5 每人首尾日抽样、Arrow 批次与参与者、Parquet 表，再独立复读各组文件。SHA-256 是本机展开时生成的校验值。daily_hourly_hf 预期为 5941 人子集。全部通过后再评估重复下载，保留另一台机仍需使用的源文件。

用 `python scripts/watch_data.py --save dev.json` 生成 .local/inventory/dev.json，单独传递该汇总并在对端执行 `python scripts/watch_data.py --compare dev.json`。数量和逻辑大小相同仍需各自核验内容。
