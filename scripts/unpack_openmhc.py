from pathlib import Path
import os
import sys
import io
import gzip
import tarfile
import zipfile
import json
import shutil
import hashlib
import time
import subprocess
import concurrent.futures
import argparse
import watch_data as w

cli = argparse.ArgumentParser(
    description="Windows NTFS 环境下解压已核验的 OpenMHC 原始分卷包，保留压缩包。"
)
cli.add_argument("--repo", type=Path, default=Path.cwd())
cli.add_argument(
    "--from-downloads",
    action="store_true",
    help="直接读取本次 Downloads 的原始下载布局",
)
cli.add_argument(
    "--groups",
    nargs="+",
    choices=[
        "daily_hf",
        "daily_hourly_hf",
        "minute_trajectory",
        "hourly_trajectory",
        "hdf5",
    ],
)
args = cli.parse_args()
if os.name != "nt":
    cli.error("该辅助脚本用于 Windows NTFS。其他系统可按数据集 README 直接解压。")
repo = args.repo.resolve()
if not (repo / "data_manifests/pulsedb_aami.json").is_file():
    cli.error("需要 Watch_LSM 根目录")
base = w.guard(repo, "datasets/openmhc")
root = base / "data"
if args.from_downloads:
    expected, found = w.sources(Path.home() / "Downloads")
else:
    package = base / "full"
    expected = w.manifest((package / "openmhc.json").read_bytes())
    found = {k: (package / k, None) for k in expected}
for k, (n, _) in expected.items():
    if found[k][1] is None and found[k][0].stat().st_size != n:
        cli.error("文件大小错误 " + k)
base.mkdir(exist_ok=True, parents=True)
if root.exists() and root.resolve() != root:
    cli.error("目标路径经过链接")
if shutil.disk_usage(base).free < 35 * 10**9:
    cli.error("剩余空间不足 35 GB")
if not (base / ".gitignore").is_file():
    (base / ".gitignore").write_text("*\n", encoding="ascii")


def compress(folder):
    if folder.resolve() != folder or not folder.is_relative_to(root):
        raise ValueError("unsafe directory")
    folder.mkdir(exist_ok=True, parents=True)
    if not (folder.stat().st_file_attributes & 2048):
        subprocess.run(
            ["compact.exe", "/C", str(folder)], stdout=subprocess.DEVNULL, check=True
        )
    if not (folder.stat().st_file_attributes & 2048):
        raise ValueError("compression disabled")


compress(root)
log = w.guard(repo, ".local/openmhc-audit")
log.mkdir(parents=True, exist_ok=True)
groups = {
    "hourly_trajectory": ("hourly_trajectory", "hourly_trajectory"),
    "daily_hourly_hf": ("daily_hourly_hf", "processed/daily_hourly_hf"),
    "hdf5": ("hdf5_sharable", "hdf5"),
    "daily_hf": ("daily_hf", "processed/daily_hf"),
    "minute_trajectory": ("minute_trajectory", "minute_trajectory"),
}


def space():
    free = shutil.disk_usage(base).free
    if free < 35 * 10**9:
        raise ValueError("low disk space")
    return round(free / 1e9, 2)


def src(k):
    p, member = found[k]
    return zipfile.ZipFile(p).open(member) if member else p.open("rb")


def chunks(keys):
    for k in keys:
        md = hashlib.md5()
        with src(k) as f:
            while chunk := f.read(1024 * 1024):
                md.update(chunk)
                yield chunk
        if md.hexdigest() != expected[k][1]:
            raise ValueError("part checksum mismatch " + k)


class Chain(io.RawIOBase):
    def __init__(self, keys):
        self.parts = chunks(keys)
        self.buf = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, b):
        if not self.buf:
            self.buf = memoryview(next(self.parts, b""))
        size = min(len(b), len(self.buf))
        b[:size] = self.buf[:size]
        self.buf = self.buf[size:]
        return size


def put(r, dest, n, do_md5=False):
    if not dest.resolve().is_relative_to(root) or dest.resolve() != dest:
        raise ValueError("unsafe path")
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_name(dest.name + ".incomplete")
    h = hashlib.md5() if do_md5 else hashlib.sha256()
    if dest.is_file():
        if not dest.stat().st_file_attributes & 2048:
            raise ValueError("existing file not compressed")
        if dest.stat().st_size != n:
            raise ValueError("existing size mismatch")
        with dest.open("rb") as existing:
            while b := r.read(2**20):
                if existing.read(len(b)) != b:
                    raise ValueError("existing content mismatch")
                h.update(b)
    else:
        if temp.is_symlink() or temp.resolve() != temp:
            raise ValueError("unsafe temporary path")
        if temp.exists() and (temp.stat().st_nlink != 1 or temp.stat().st_size > n):
            raise ValueError("invalid partial file")
        with temp.open("r+b" if temp.exists() else "x+b") as f:
            if not (temp.stat().st_file_attributes & 2048):
                raise ValueError("uncompressed")
            while prefix := f.read(2**20):
                if r.read(len(prefix)) != prefix:
                    raise ValueError("partial prefix mismatch")
                h.update(prefix)
            f.seek(0, 2)
            while b := r.read(2**20):
                h.update(b)
                f.write(b)
                if f.tell() % (256 * 2**20) == 0:
                    space()
            if f.tell() != n:
                raise ValueError("file truncated")
            if n > 16 * 2**20:
                f.flush()
                os.fsync(f.fileno())
        temp.rename(dest)
    return h.hexdigest()


def small():
    count = size = 0
    for k, (n, md) in expected.items():
        if k.startswith("archives/"):
            continue
        with src(k) as f:
            h = put(f, root / k.removeprefix("data/"), n, True)
        if h != md:
            raise ValueError("metadata mismatch " + k)
        count += 1
        size += n
    print("metadata", count, size, flush=True)


def extract(group):
    prefix, directory = groups[group]
    dest = root / directory
    compress(dest)
    ks = sorted(k for k in expected if k.startswith("archives/" + prefix))
    start = time.time()
    last = 0
    seen = set()
    size = 0
    count = 0

    def progress(state):
        now = time.time()
        a = dict(
            group=group,
            files=count,
            bytes=size,
            freeGB=space(),
            seconds=round(now - start),
            state=state,
        )
        status = log / (group + ".status.json")
        tmp = status.with_suffix(".tmp")
        tmp.write_text(json.dumps(a))
        tmp.replace(status)
        return now

    progress("running")
    report = log / (group + ".sha256")
    pending = report.with_suffix(".pending")
    with (
        pending.open("w", encoding="utf8") as sums,
        io.BufferedReader(Chain(ks), buffer_size=1024 * 1024) as chain,
        gzip.GzipFile(fileobj=chain) as gz,
    ):
        with tarfile.open(fileobj=gz, mode="r:") as t:
            for m in t:
                if m.isdir():
                    continue
                name = m.name.removeprefix("./")
                if group != "hdf5":
                    if not name.startswith(group + "/"):
                        raise ValueError("unknown folder " + name[:30])
                    name = name[len(group) + 1 :]
                if (
                    not m.isfile()
                    or not name
                    or "/" in name
                    or "\\" in name
                    or ":" in name
                    or name in seen
                    or name in (".", "..")
                ):
                    raise ValueError("unexpected tar entry")
                seen.add(name)
                if time.time() - last >= 10:
                    last = progress("running")
                    sums.flush()
                with t.extractfile(m) as r:
                    h = put(r, dest / name, m.size)
                sums.write(h + "  " + name + "\n")
                count += 1
                size += m.size
        while gz.read(1024 * 1024):
            pass
        if chain.read(1):
            raise ValueError("trailing bytes")
    pending.replace(report)
    progress("ok")
    print("done", group, count, size, space(), flush=True)


if __name__ == "__main__":
    import msvcrt

    lock = (log / "unpack.lock").open("a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    compress(root / "processed")
    small()
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        jobs = {
            ex.submit(extract, g): g
            for g in (
                args.groups
                or [
                    "minute_trajectory",
                    "daily_hf",
                    "hdf5",
                    "daily_hourly_hf",
                    "hourly_trajectory",
                ]
            )
        }
        for j in concurrent.futures.as_completed(jobs):
            if j.exception():
                print(
                    "FAILED", jobs[j], repr(j.exception()), flush=True, file=sys.stderr
                )
    for j in jobs:
        j.result()
    w.guard(repo, "datasets/openmhc")
    print("请继续执行 verify_openmhc.py 做格式与人数核验。")
