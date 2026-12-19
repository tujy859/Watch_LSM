"""OpenMHC Full 展开目录核验。只读，输出汇总统计，不打印受试者 ID。
例如 python verify_openmhc.py --data "datasets/openmhc/data" --check all
可分开执行 hdf5（依赖 h5py）和 arrow（依赖 pyarrow），或仅执行 meta（标准库）。
"""

import argparse
import json
import hashlib
import zipfile
from pathlib import Path

FOLDERS = {
    "daily_hourly_hf": "processed/daily_hourly_hf",
    "hourly_trajectory": "hourly_trajectory",
    "daily_hf": "processed/daily_hf",
    "minute_trajectory": "minute_trajectory",
}


def require(value, msg):
    if not value:
        raise ValueError(msg)


def participants(data):
    split = json.loads((data / "splits/sharable_users_seed42_2026.json").read_bytes())
    sizes = {k: len(v) for k, v in split.items()}
    users = set().union(*split.values())
    require(
        sizes == {"train": 7136, "validation": 1189, "test": 3569}
        and len(users) == 11894,
        "split mismatch",
    )
    return users


def meta(data):
    version = json.loads((data / "dataset_version.json").read_bytes())
    require(
        version["version"] == "full" and version["n_users"] == 11894, "version mismatch"
    )
    raw = (data / "openmhc.json").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest()
        == "20f92f15bb7175a2ebb627bfc34f03de525395a562116be97bedb65807656839",
        "unexpected manifest",
    )
    items = [
        r
        for r in json.loads(raw)["distribution"]
        if not r["@id"].startswith("archives/")
    ]
    require(len(items) == 45, "metadata file count")
    for r in items:
        f = data / r["@id"].removeprefix("data/")
        h = hashlib.md5()
        with f.open("rb") as stream:
            while b := stream.read(2**20):
                h.update(b)
        require(
            h.hexdigest() == r["md5"] and f.stat().st_size == int(r["contentSize"]),
            "metadata checksum mismatch " + f.name,
        )
        if f.suffix == ".npz":
            with zipfile.ZipFile(f) as z:
                require(z.testzip() is None, "mask CRC mismatch")
    return {
        "metadata_md5": len(items),
        "n_users": len(participants(data)),
        "revision": version["dataset_revision"],
    }


def hdf5(data, users):
    import h5py

    paths = list((data / "hdf5").glob("*.h5"))
    require({p.stem for p in paths} == users, "HDF5 participant mismatch")
    days = 0
    for i, p in enumerate(paths):
        try:
            with h5py.File(p, "r") as h:
                require(len(h) > 0, "empty")
                days += len(h)
                for idx in (0, len(h) - 1):
                    key = (
                        h.id.links.get_name_by_idx(idx)
                        if hasattr(h.id.links, "get_name_by_idx")
                        else h.id.get_objname_by_idx(idx)
                    )
                    x = h[key]
                    require(x.shape == (19, 1440), "shape")
                    _ = x[0, 0], x[-1, -1]
        except Exception as exc:
            raise ValueError(
                f"HDF5 failure at item {i + 1}: {type(exc).__name__} {str(exc)[:100]}"
            ) from None
        if (i + 1) % 2000 == 0:
            print("hdf5", i + 1, flush=True)
    return {"hdf5_files": len(paths), "day_keys": days}


def read_shard(p):
    import pyarrow as pa

    count = 0
    found = set()
    with pa.memory_map(str(p), "r") as m, pa.ipc.open_stream(m) as stream:
        for b in stream:
            b.validate(full=True)
            ids = b.column("user_id")
            require(ids.null_count == 0, "missing user ID")
            found.update(ids.to_pylist())
            count += b.num_rows
            x = b.column("values")
            if len(x):
                for idx in (0, len(x) - 1):
                    a = x[idx]
                    if a.is_valid and len(a.values):
                        for row in [a.values[0], a.values[-1]]:
                            if row.is_valid and len(row.values):
                                _ = row.values[0].as_py(), row.values[-1].as_py()
    require(count > 0, "empty " + p.name)
    return count, found


def arrow(data, users, name, cache=None):
    folder = data / FOLDERS[name]
    state = json.loads((folder / "state.json").read_bytes())
    json.loads((folder / "dataset_info.json").read_bytes())
    names = [x["filename"] for x in state["_data_files"]]
    require(
        set(names) == {p.name for p in folder.glob("data-*.arrow")}
        and len(names) == len(set(names)),
        name + " shard mismatch",
    )
    extras = [p for p in folder.glob("*.arrow") if p.name not in names]
    import pyarrow as pa

    for path in extras:
        require(path.name.startswith("cache-"), "unrecognized arrow file")
        with pa.memory_map(str(path), "r") as m, pa.ipc.open_stream(m) as stream:
            for batch in stream:
                batch.validate(full=True)
    seen = set()
    n = 0
    for filename in names:
        p = folder / filename
        count, ids = cache[p] if cache is not None and p in cache else read_shard(p)
        seen.update(ids)
        n += count
    wanted = 5941 if name == "daily_hourly_hf" else 11894
    require(
        seen <= users and len(seen) == wanted,
        f"{name} users={len(seen)}, unmatched={len(seen - users)}",
    )
    if "trajectory" in name:
        require(n == wanted, name + " rows mismatch")
    return {
        "group": name,
        "shards": len(names),
        "rows": n,
        "users": len(seen),
        "cache_files": len(extras),
    }


def parquet(data):
    import pyarrow.parquet as pq

    counts = {}
    users = participants(data)
    for p in data.rglob("*.parquet"):
        with pq.ParquetFile(p) as reader:
            n = 0
            seen = set()
            for b in reader.iter_batches(batch_size=16384):
                b.validate(full=True)
                seen.update(b.column("user_id").unique().to_pylist())
                n += b.num_rows
            require(n == reader.metadata.num_rows, "Parquet row count mismatch")
            require(seen <= users and len(seen) > 0, "unknown participant in " + p.name)
            if p.name in ("labels_wide.parquet", "label_validity.parquet"):
                require(n == len(seen) == len(users), "incomplete labels")
            counts[p.name] = dict(rows=n, users=len(seen))
    require(len(counts) == 7, "Parquet file count mismatch")
    return counts


def audit(data, folder):
    # Re-read the installed files independently of the archive stream.
    import os

    require(not any(data.rglob("*.incomplete")), "unfinished extraction")
    for group, rel in dict(hdf5="hdf5", **FOLDERS).items():
        records = (folder / (group + ".sha256")).read_text("utf8").splitlines()
        files = {p.name: p for p in (data / rel).iterdir() if p.is_file()}
        require(len(files) == len(records) > 0, group + " file count mismatch")
        for i, record in enumerate(records, 1):
            digest, name = record.split("  ", 1)
            p = files.pop(name)
            if os.name == "nt":
                require(p.stat().st_file_attributes & 2048, "missing NTFS compression")
            h = hashlib.sha256()
            with p.open("rb") as f:
                while block := f.read(4 * 1024**2):
                    h.update(block)
            require(h.hexdigest() == digest, f"{group} checksum failure at {i}")
            if i % 100 == 0 and group != "hdf5":
                print(group, i, flush=True)
        print(json.dumps(dict(group=group, sha256=len(records))), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("datasets/openmhc/data"))
    cli.add_argument(
        "--check",
        choices=["all", "hdf5", "meta", "arrow", "parquet", *FOLDERS],
        default="all",
    )
    cli.add_argument(
        "--audit", type=Path, help="同时复读并核对解压时生成的 SHA-256 清单"
    )
    args = cli.parse_args()
    d = args.data
    users = participants(d)
    if args.check in ("all", "meta"):
        print(json.dumps(meta(d)), flush=True)
    if args.check in ("all", "hdf5"):
        print(json.dumps(hdf5(d, users)), flush=True)
    if args.check in ("all", "arrow", "parquet"):
        print(json.dumps(parquet(d)), flush=True)
    for group in FOLDERS:
        if args.check in ("all", "arrow", group):
            print(json.dumps(arrow(d, users, group)), flush=True)
    if args.audit:
        audit(d, args.audit)


if __name__ == "__main__":
    main()
