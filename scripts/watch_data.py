"""Watch_LSM 本地数据工具，Python 3.10+，仅依赖标准库。

在 Watch_LSM 根目录运行，或增加 --repo 指定目录。
python watch_data.py                         查看本机汇总
python watch_data.py --save A.json           保存汇总，不含受试者名、文件名或本机路径
python watch_data.py --compare A.json        在另一台机器上对比数量与字节数
python watch_data.py --plan                  检查本次下载的来源和大小
python watch_data.py --install               复制为标准分卷包，逐项复核 MD5，保留源文件
python watch_data.py --verify                核验已整理的标准分卷包，可在接收端运行
--save 写入本机 .local/，--compare 可指定复制过来的汇总文件路径。
不执行 Git 同步、云端操作或解压。文件数量与大小相同不能证明内容一致。
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

MANIFEST = "20f92f15bb7175a2ebb627bfc34f03de525395a562116be97bedb65807656839"
TARGET = "datasets/openmhc/full"
BLOCK = 4 * 1024 * 1024


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo).decode("utf-8").strip()


def guard(repo, relative):
    root = Path(git(repo, "rev-parse", "--show-toplevel")).resolve()
    check(root == repo, "请指定仓库根目录")
    target = repo / relative
    check(target.resolve() == target, "目标经过链接或挂载，暂停写入")
    check(not git(repo, "ls-files", "--", relative), "目标中已有 Git 跟踪的文件")
    git(repo, "check-ignore", "-q", "--", relative + "/.ignore-test")
    return target


def summary(repo):
    base = repo / "datasets"
    check(base.is_dir(), "没有找到 datasets 目录")
    out = {}
    for group in sorted(base.iterdir()):
        if not group.is_dir() or group.name.startswith("."):
            continue
        n = size = 0
        for f in group.rglob("*"):
            if ".git" not in f.parts and f.is_file():
                n += 1
                size += f.stat().st_size
        out[group.name] = [n, size]
    aami = repo / "data_manifests/pulsedb_aami.json"
    if aami.is_file():
        rows = json.loads(aami.read_bytes())["files"]
        valid = []
        for row in rows:
            f = base / "pulsedb" / row["path"]
            if f.is_file() and f.stat().st_size == row["bytes"]:
                valid.append(row["bytes"])
        out["pulsedb (AAMI subset, expected %d)" % len(rows)] = [len(valid), sum(valid)]
    return out


def manifest(raw):
    check(
        hashlib.sha256(raw).hexdigest() == MANIFEST,
        "清单与已核验的 OpenMHC 下载批次不同",
    )
    expected = {
        r["@id"]: (int(r["contentSize"]), r["md5"])
        for r in json.loads(raw)["distribution"]
    }
    check(len(expected) == 67, "清单条目数异常")
    expected["openmhc.json"] = len(raw), hashlib.md5(raw).hexdigest()
    return expected


def sources(downloads):
    zips = [downloads / ("dataverse_files (%d).zip" % i) for i in range(1, 5)]
    with zipfile.ZipFile(zips[1]) as z:
        expected = manifest(z.read("openmhc.json"))
    found = {}
    for p in zips:
        with zipfile.ZipFile(p) as z:
            for i in z.infolist():
                k = i.filename
                if k in expected and i.file_size == expected[k][0]:
                    found.setdefault(k, (p, k))
    for k, (size, _) in expected.items():
        if k.startswith("archives/") or k == "README.md":
            p = downloads / Path(k).name
            if not p.is_file() and k.endswith("minute_trajectory_full.tar.gz.part-03"):
                p = downloads / "minute_trajectory_full.tar.gz (1).part-03"
            if p.is_file() and p.stat().st_size == size:
                found[k] = (p, None)
    missing = sorted(expected.keys() - found.keys())
    check(not missing, "缺少文件或大小不符 " + ", ".join(missing))
    return expected, found


def digest(stream, output=None):
    md = hashlib.md5()
    while chunk := stream.read(BLOCK):
        md.update(chunk)
        if output is not None:
            output.write(chunk)
    return md.hexdigest()


def verify(path, size, md):
    check(path.is_file() and path.stat().st_size == size, "大小不符 " + str(path))
    with path.open("rb") as f:
        check(digest(f) == md, "MD5 不符 " + str(path))


def install(repo, expected, found):
    root = guard(repo, TARGET)
    needed = sum(size for k, (size, _) in expected.items() if not (root / k).exists())
    check(shutil.disk_usage(repo).free >= needed + 1024**3, "可用空间不足")
    for i, (k, (size, md)) in enumerate(expected.items(), 1):
        dest = root / k
        check(dest.resolve() == dest and dest.is_relative_to(root), "目标路径异常")
        print(f"[{i}/{len(expected)}] {k}", flush=True)
        if dest.exists():
            verify(dest, size, md)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        p, item = found[k]
        temp = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=dest.parent, delete=False, suffix=".part"
            ) as w:
                temp = Path(w.name)
                if item is None:
                    with p.open("rb") as src:
                        h = digest(src, w)
                else:
                    with zipfile.ZipFile(p) as z, z.open(item) as src:
                        h = digest(src, w)
            check(h == md, "源文件校验失败 " + k)
            verify(temp, size, md)
            if os.name == "nt":
                temp.rename(dest)  # Windows 同目录改名，拒绝覆盖已有文件
            else:
                os.link(temp, dest)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    guard(repo, TARGET)
    print("已整理并复核，原始下载保留。分卷尚未解压。", root)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    ap.add_argument("--save", metavar="NAME.json")
    ap.add_argument("--compare", type=Path)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--install", action="store_true")
    modes.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    repo = args.repo.resolve()
    check(
        (repo / "data_manifests/pulsedb_aami.json").is_file(),
        "请在 Watch_LSM 仓库根目录运行或指定 --repo",
    )
    if args.verify:
        root = guard(repo, TARGET)
        expected = manifest((root / "openmhc.json").read_bytes())
        for i, (k, (size, md)) in enumerate(expected.items(), 1):
            print(f"[{i}/{len(expected)}] {k}", flush=True)
            verify(root / k, size, md)
        print("清单及 67 项文件校验通过")
        return
    if args.plan or args.install:
        expected, found = sources(args.downloads)
        print(
            "67 个清单文件及清单本身，按文件名和大小核对通过，共 %d 字节"
            % sum(s for s, md in expected.values())
        )
        if args.install:
            install(repo, expected, found)
        elif not (args.save or args.compare):
            return
    local = summary(repo)
    other = json.loads(args.compare.read_bytes()) if args.compare else {}
    print("数据目录 | 本机文件数 / GB" + (" | 对方文件数 / GB" if args.compare else ""))
    for k in sorted(local.keys() | other.keys()):

        def show(d):
            return "%d / %.4f" % (d[k][0], d[k][1] / 1e9) if k in d else "-"

        print(k, "|", show(local), "| " + show(other) if args.compare else "")
    if args.save:
        name = args.save
        check(
            Path(name).name == name and name.endswith(".json") and ":" not in name,
            "请给出简单的 JSON 文件名",
        )
        folder = guard(repo, ".local/inventory")
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / name).open("x", encoding="utf-8") as f:
            json.dump(local, f, indent=2, ensure_ascii=False)
        print(folder / name)


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        subprocess.CalledProcessError,
        zipfile.BadZipFile,
    ) as exc:
        raise SystemExit("停止操作，未删除原始下载。" + str(exc))
