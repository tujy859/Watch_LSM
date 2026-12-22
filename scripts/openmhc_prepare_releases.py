"""Download and verify pinned NeurIPS 2026 OpenMHC Hugging Face releases & reference substrates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download, snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_MANIFEST = PROJECT_ROOT / "repos" / "openmhc" / "releases" / "neurips-2026" / "manifest.yaml"
REPRO_ROOT = PROJECT_ROOT / ".local" / "openmhc-repro"

WANTED_MODELS = [
    "MyHeartCounts/openmhc-dlinear-fc",
    "MyHeartCounts/openmhc-mixlinear-fc",
    "MyHeartCounts/openmhc-segrnn-fc",
    "MyHeartCounts/openmhc-chronos2-fc",
    "MyHeartCounts/openmhc-lsm2-daily",
    "MyHeartCounts/openmhc-dlinear-imp",
    "amazon/chronos-2",
]

WANTED_LEADERBOARD_FILES = [
    "demographics.parquet",
    "forecasting/seasonal_naive.parquet",
    "forecasting/dlinear.parquet",
    "forecasting/mixlinear.parquet",
    "forecasting/segrnn.parquet",
    "forecasting/chronos2_zeroshot.parquet",
    "forecasting/chronos2_finetuned.parquet",
    "forecasting/toto_zeroshot_ctx4096.parquet",
    "forecasting/toto_finetuned_ctx4096.parquet",
    "imputation/locf.parquet",
    "imputation/linear.parquet",
    "imputation/mean.parquet",
    "imputation/dlinear.parquet",
    "imputation/lsm2.parquet",
    "downstream/linear.parquet",
    "downstream/multirocket.parquet",
    "downstream/xgboost.parquet",
    "downstream/chronos2.parquet",
    "downstream/lsm2.parquet",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = yaml.safe_load(UPSTREAM_MANIFEST.read_text(encoding="utf-8"))
    models = manifest["huggingface"]["models"]
    releases_root = REPRO_ROOT / "hf_releases"
    releases_root.mkdir(parents=True, exist_ok=True)

    verified: dict[str, object] = {
        "upstream_manifest": str(UPSTREAM_MANIFEST.relative_to(PROJECT_ROOT)),
        "models": {},
        "leaderboard_ref": {},
    }

    for repo_id in WANTED_MODELS:
        entry = models[repo_id]
        rev = entry["revision"]
        short = repo_id.split("/")[-1]
        dest = releases_root / short
        print(f"Downloading {repo_id}@{rev[:12]} -> {dest} ...", flush=True)
        snapshot_download(
            repo_id=repo_id,
            revision=rev,
            allow_patterns=entry["files"],
            local_dir=str(dest),
        )
        file_meta = {}
        for rel in entry["files"]:
            fp = dest / rel
            if not fp.exists():
                raise FileNotFoundError(f"Expected file missing after download: {fp}")
            file_meta[rel] = {
                "size": fp.stat().st_size,
                "sha256": sha256_file(fp),
            }
        verified["models"][repo_id] = {
            "revision": rev,
            "local_dir": str(dest.relative_to(PROJECT_ROOT)),
            "files": file_meta,
        }
        print(f"  OK {short}: {len(file_meta)} files verified", flush=True)

    res_cfg = manifest["huggingface"]["results"]
    ref_root = REPRO_ROOT / "hf_leaderboard_ref"
    ref_root.mkdir(parents=True, exist_ok=True)
    print(f"Downloading official leaderboard reference files from {res_cfg['repo_id']}@{res_cfg['revision'][:12]} ...", flush=True)
    for rel in WANTED_LEADERBOARD_FILES:
        hf_hub_download(
            repo_id=res_cfg["repo_id"],
            repo_type="dataset",
            revision=res_cfg["revision"],
            filename=rel,
            local_dir=str(ref_root),
        )
        fp = ref_root / rel
        verified["leaderboard_ref"][rel] = {
            "size": fp.stat().st_size,
            "sha256": sha256_file(fp),
        }
    out_manifest = releases_root / "manifest_verified.json"
    out_manifest.write_text(json.dumps(verified, indent=2), encoding="utf-8")
    print(f"All downloads verified and logged to {out_manifest}", flush=True)


if __name__ == "__main__":
    main()
