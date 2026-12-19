# OpenMHC Full 双机管理

两台电脑可以先独立开发，需要全量时再各自保留 OpenMHC 本地副本。每台使用独立的 Git 工作区、`.venv`、`.local` 和本机配置。换机前提交并推送改动，另一台先检查 `git status`，工作区干净再执行 `git pull --ff-only origin main`。详见[多设备开发](DEVELOPMENT.md)。不要通过共享盘同步整个项目或提交样本、参与者列表、校验日志及本机配置。其他数据集按需恢复，PulseDB 仅盘点。

从仓库根目录使用本机独立 venv。解压工具需要 Windows NTFS，验证需要 h5py 和 pyarrow。data_manifests/openmhc_full.json 摘自随包 openmhc.json 的 67 项发布记录，另用 SHA-256 固定清单本身。

## 原始包

- 用 `python scripts/watch_data.py --plan` 核对 Downloads 内四个编号 ZIP 和分卷布局、文件大小。
- 开发机可直接执行 `python scripts/unpack_openmhc.py --from-downloads`。指定 `--groups daily_hf minute_trajectory` 只处理这两组和公共元数据。
- 如需标准化传输包，首次整理建议预留 43 GB 可用空间。用 `python scripts/watch_data.py --install` 生成 datasets/openmhc/full，保留源下载。脚本会检查缺失文件总大小加 1 GiB 余量。
- 将标准包独立传到另一台机器的相同相对路径后执行 `python scripts/watch_data.py --verify`，再执行 `python scripts/unpack_openmhc.py`。不要普通复制展开目录。逻辑大小约 880 GB，压缩后的实际占用随盘而异。解压时剩余不足 35 GB 会停止。

## Windows 局域网传输

Git 更新后，两机都有脚本和发布清单。原始包仍需单独传输。此次清单的 22 个归档文件和 45 个其他文件共 40,951,602,274 字节，另需随包的 openmhc.json。

1. **下载机**先检查 datasets/openmhc/full。已有标准包就执行 `python scripts/watch_data.py --verify`，还没有就按上节整理。确认目录仅含上述 68 个文件。无需等展开目录解压完毕，保留原始下载和正在执行的任务。
2. 在可信的专用网络中，仅将这个 full 目录临时共享给自己的账户，授予读取权限，保留密码保护。不要共享 Downloads、项目根目录或展开目录。将 Windows 返回的共享路径交给接收机，凭据只在 Windows 登录框输入。参见[微软的文件夹共享说明](https://support.microsoft.com/zh-cn/windows/experience/connectivity-networking/file-sharing-over-a-network-in-windows)。
3. **接收机试读**。在资源管理器打开共享，登录后在本机仓库根目录运行下列 PowerShell。输入共享根路径或映射盘根路径。只读取 196,956 字节的 `openmhc.json`，无需安装数据依赖或创建本地 `full`。

   ```powershell
   $share = Read-Host 'OpenMHC 共享根路径'
   $expected = (Get-Content -LiteralPath .\data_manifests\openmhc_full.json -Raw -Encoding UTF8 | ConvertFrom-Json).manifest_sha256
   $actual = (Get-FileHash -LiteralPath (Join-Path $share 'openmhc.json') -Algorithm SHA256 -ErrorAction Stop).Hash
   if (!$expected -or $actual -ne $expected) { throw '清单不一致，请检查共享和代码版本' }
   '清单试读通过，尚未核验归档内容'
   ```

4. **需要全量时**，首次接收可复制共享目录内容到空的 `datasets/openmhc/full`，避免多嵌套一层 `full`。若本地已有文件，先核对差异，避免覆盖。使用 [Robocopy](https://learn.microsoft.com/zh-cn/windows-server/administration/windows-commands/robocopy) 时可先用 `/L` 预览，使用 `/E /Z /XJ /R:2 /W:3` 续传同一批次，不做镜像删除。复制后在接收机执行 `python scripts/watch_data.py --verify`，通过后再在本地解压、验收。
5. 临时访问结束后，先断开接收机的本次映射，再在下载机撤销该共享和临时防火墙规则，还原传输期间改动的远程管理设置。无需全量复制也可以结束试读。

## 恢复与验收

同一时间只运行一个解压进程。中断后重跑相同命令。gzip 需要从头顺序读取，状态中的 files 统计本轮归档成员，含缓存和元数据。已有文件逐字节比对，临时文件前缀一致才追加，遇到不一致先查原因。每组完成后才替换本机 SHA-256 清单。

运行 `python scripts/verify_openmhc.py --audit .local/openmhc-audit`。检查发布清单、元数据、NPZ、官方划分互斥性、HDF5 每人首尾日抽样、Arrow 批次与参与者、Parquet 表，再独立复读各组文件。SHA-256 是本机展开时生成的校验值。daily_hourly_hf 预期为 5941 人子集。全部通过后再评估重复下载，保留另一台机仍需使用的源文件。

用 `python scripts/watch_data.py --save dev.json` 生成 .local/inventory/dev.json，单独传递该汇总并在对端执行 `python scripts/watch_data.py --compare dev.json`。数量和逻辑大小相同仍需各自核验内容。
