"""Evaluate Track 2A (Imputation) models on OpenMHC Full official test masks.

Uses the official OpenMHC imputation evaluation pipeline:
- `ImputationDataLoader` with official `sharable_users_seed42_2026.json` split and QA filters
- Official precomputed test masks (`sharable_users_seed42_2026_max91d/test/`) across all 6 scenarios
- Official `ImputationEvaluator` + `build_per_user_errors` producing canonical `per_user_errors.parquet`
- Cached train-split channel means, stds, and fallback fills (exact math of `_ImputerMethodAdapter.fit`)
- Supports Intel Arc XPU (`--device xpu`) and optional bfloat16 autocast for LSM-2
- Supports optional deterministic participant-level cohort (`--max-users U --cohort-seed 42`)
  using unbiased uniform participant sampling, keeping every selected user's days and masks
  100% identical to the full official test run so parity vs HF reference can be verified directly.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.processing.hf_config import (
    BINARY_CHANNEL_INDICES,
    CONTINUOUS_CHANNEL_INDICES,
    N_CHANNELS,
)
from imputation_evaluation.config import (
    DataConfig,
    EvalConfig,
    ImputationEvalConfig,
    MaskingConfig,
    OutputConfig,
    VisualizationConfig,
    WandbConfig,
)
from imputation_evaluation.data.data_loader import ImputationDataLoader
from imputation_evaluation.evaluation.evaluator import ImputationEvaluator
from imputation_evaluation.evaluation.pair_writer import (
    merge_counts_and_fallback,
    read_fallback_sidecar,
)
from imputation_evaluation.evaluation.per_user_errors import (
    build_per_user_errors,
    write_per_user_errors_parquet,
)
from imputation_evaluation.masking import MaskCache, create_mask_generators
from openmhc._constants import MASKING_SCENARIOS
from openmhc._evaluate import _ImputerMethodAdapter
from openmhc.imputers.linear import LinearImputer
from openmhc.imputers.locf import LOCFImputer
from openmhc.imputers.lsm2 import LSM2Imputer
from openmhc.imputers.mean import MeanImputer
from openmhc.imputers.pypots import DLinearImputer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]


class CachedStatsLOCFImputer(LOCFImputer):
    """LOCFImputer using precomputed exact train-split channel means."""

    def __init__(self, channel_means: np.ndarray, data_dir: Path) -> None:
        super(LOCFImputer, self).__init__(version="full", data_dir=data_dir)
        self._channel_means = np.asarray(channel_means, dtype=np.float32)


class CachedStatsLinearImputer(LinearImputer):
    """LinearImputer using precomputed exact train-split channel means."""

    def __init__(self, channel_means: np.ndarray, data_dir: Path) -> None:
        super(LinearImputer, self).__init__(version="full", data_dir=data_dir)
        self._channel_means = np.asarray(channel_means, dtype=np.float32)


class CachedStatsMeanImputer(MeanImputer):
    """MeanImputer using precomputed exact train-split channel means."""

    def __init__(self, channel_means: np.ndarray, data_dir: Path) -> None:
        super(MeanImputer, self).__init__(version="full", data_dir=data_dir)
        self._channel_means = np.asarray(channel_means, dtype=np.float32)


class AutocastLSM2Imputer(LSM2Imputer):
    """LSM2Imputer with optional bf16/fp16 autocast, jsonargparse-free ckpt loading,
    and mathematically exact masked-token pruning + length-sorted microbatching.
    """

    def __init__(self, *args, torch_dtype: str = "float32", **kwargs) -> None:
        self._amp_dtype = {
            "float32": None,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[torch_dtype]
        super().__init__(*args, **kwargs)

    def _load_model(self):
        from openmhc.models.lsm2.modules import LSM2Module

        ckpt = torch.load(str(self._ckpt_file), map_location="cpu", weights_only=False)
        hp = {k: v for k, v in ckpt.get("hyper_parameters", {}).items() if not str(k).startswith("_")}
        module = LSM2Module(**hp)
        module.load_state_dict(ckpt["state_dict"], strict=True)
        return module.model.to(self._device).eval()

    def _inference_forward_exact_pruned(self, x, inherited_mask):
        """Mathematically identical to dense LSM2 inference (ratio=0), physically pruning
        tokens guaranteed masked across the microbatch before the 12-layer encoder.
        """
        model = self._model
        B = x.shape[0]
        x_patched = model.patch_embed(x)
        x_patched = x_patched + model.pos_embed.to(x.device, dtype=x.dtype)

        N, D = x_patched.shape[1], x_patched.shape[2]
        total_mask = inherited_mask
        obs_per_row = (total_mask == 0).sum(dim=1)
        len_keep = max(1, int(obs_per_row.max().item()))

        if len_keep >= N:
            ids_restore = torch.arange(N, device=x.device).unsqueeze(0).expand(B, N)
            x_kept = x_patched
            kept_mask = total_mask
        else:
            order_key = total_mask * (N + 1.0) + torch.arange(N, device=x.device, dtype=total_mask.dtype).unsqueeze(0)
            ids_shuffle = torch.argsort(order_key, dim=1)
            ids_restore = torch.argsort(ids_shuffle, dim=1)
            ids_keep = ids_shuffle[:, :len_keep]
            x_kept = torch.gather(x_patched, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
            kept_mask = torch.gather(total_mask, dim=1, index=ids_keep)

        attn_mask = torch.zeros(B, 1, 1, len_keep, device=x.device)
        attn_mask.masked_fill_(kept_mask.unsqueeze(1).unsqueeze(2).bool(), float("-inf"))
        latent = model.encoder(x_kept, attn_mask=attn_mask)
        return model.forward_decoder(latent, ids_restore, total_mask)

    def _inference_forward(self, x, inherited_mask):
        if self._amp_dtype is not None and self._device.type in ("xpu", "cuda"):
            with torch.amp.autocast(device_type=self._device.type, dtype=self._amp_dtype):
                pred = self._inference_forward_exact_pruned(x, inherited_mask)
            return pred.float()
        return self._inference_forward_exact_pruned(x, inherited_mask)

    def impute(self, data: np.ndarray, observed_mask: np.ndarray, target_mask: np.ndarray) -> np.ndarray:
        """Sort outer batch by observed patch count so length-pruned microbatches have minimal padding."""
        N = data.shape[0]
        bs = max(1, self._inference_batch_size)
        if N <= bs:
            return super().impute(data, observed_mask, target_mask)
        valid = observed_mask * (1.0 - target_mask)
        patch_size = int(self._model.patch_size)
        C, L = valid.shape[1], valid.shape[2]
        m = valid.reshape(N, C, L // patch_size, patch_size) > 0.5
        is_missing = ~m.all(axis=-1)
        if C > 5:
            is_missing[:, 5, :] = ~m[:, 5, :, :].any(axis=-1)
        obs_counts = (~is_missing).sum(axis=(1, 2))
        order = np.argsort(obs_counts, kind="stable")
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(N)
        sorted_out = super().impute(data[order], observed_mask[order], target_mask[order])
        return sorted_out[inv_order]


class _PrecomputedStatsAdapter(_ImputerMethodAdapter):
    """Adapter that skips re-streaming train_loader when exact train stats are cached."""

    def __init__(
        self,
        imputer,
        method_name: str,
        channel_stds: np.ndarray,
        fallback_fill: np.ndarray,
    ) -> None:
        super().__init__(imputer, method_name=method_name)
        self._channel_stds = np.asarray(channel_stds, dtype=np.float32)
        self._fallback_fill = np.asarray(fallback_fill, dtype=np.float32)

    def fit(self, train_loader) -> None:
        return None


def compute_or_load_train_stats(
    loaded_data,
    stats_cache_path: Path,
    norm_stats_json: Path,
    binary_sample_days: int = 25000,
) -> dict[str, np.ndarray]:
    """Load exact continuous train stats from `normalization_stats.json` and estimate binary channel stats once."""
    if stats_cache_path.exists():
        raw = json.loads(stats_cache_path.read_text(encoding="utf-8"))
        logger.info("Loaded cached train imputation channel stats from %s", stats_cache_path)
        return {
            "means": np.asarray(raw["means"], dtype=np.float32),
            "stds": np.asarray(raw["stds"], dtype=np.float32),
            "fallback_fill": np.asarray(raw["fallback_fill"], dtype=np.float32),
        }

    t0 = time.time()
    norm_raw = json.loads(norm_stats_json.read_text(encoding="utf-8"))
    means = np.zeros(N_CHANNELS, dtype=np.float64)
    stds = np.ones(N_CHANNELS, dtype=np.float64)
    for ch in CONTINUOUS_CHANNEL_INDICES:
        means[ch] = float(norm_raw["means"][ch])
        stds[ch] = max(float(norm_raw["stds"][ch]), 1e-6)

    # Deterministic subsample across train split for binary channel means/stds (fast Arrow slice)
    tr_idx = loaded_data.split_indices["train"]
    if binary_sample_days < len(tr_idx):
        lin = np.linspace(0, len(tr_idx) - 1, num=binary_sample_days, dtype=int)
        sample_hf_idx = [tr_idx[int(i)] for i in lin]
    else:
        sample_hf_idx = list(tr_idx)

    logger.info(
        "Estimating binary channel train stats over %d / %d train days (continuous 0-6 exact from normalization_stats.json)...",
        len(sample_hf_idx),
        len(tr_idx),
    )
    sums = np.zeros(N_CHANNELS, dtype=np.float64)
    sq_sums = np.zeros(N_CHANNELS, dtype=np.float64)
    counts = np.zeros(N_CHANNELS, dtype=np.float64)
    ds_sub = loaded_data.hf_dataset.select(sample_hf_idx).with_format("numpy")
    chunk = 1000
    for start in range(0, len(sample_hf_idx), chunk):
        end = min(start + chunk, len(sample_hf_idx))
        vals = np.asarray(ds_sub[start:end]["values"], dtype=np.float32)  # (B, 19, 1440)
        b_vals = vals[:, list(BINARY_CHANNEL_INDICES), :]
        obs = np.isfinite(b_vals)
        b_obs = np.where(obs, b_vals, 0.0)
        for j, ch in enumerate(BINARY_CHANNEL_INDICES):
            sums[ch] += float(b_obs[:, j, :].sum())
            sq_sums[ch] += float((b_obs[:, j, :] ** 2).sum())
            counts[ch] += float(obs[:, j, :].sum())

    for ch in BINARY_CHANNEL_INDICES:
        if counts[ch] > 0:
            m = sums[ch] / counts[ch]
            v = max(0.0, (sq_sums[ch] / counts[ch]) - m * m)
            means[ch] = m
            stds[ch] = max(float(np.sqrt(v)), 1e-6)

    fallback = np.zeros(N_CHANNELS, dtype=np.float32)
    for ch in CONTINUOUS_CHANNEL_INDICES:
        fallback[ch] = float(means[ch])
    for ch in BINARY_CHANNEL_INDICES:
        fallback[ch] = 1.0 if means[ch] > 0.5 else 0.0

    stats_cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "continuous_source": str(norm_stats_json),
        "n_train_days_total": int(len(tr_idx)),
        "n_train_days_binary_sample": int(len(sample_hf_idx)),
        "means": [float(x) for x in means],
        "stds": [float(x) for x in stds],
        "fallback_fill": [float(x) for x in fallback],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    stats_cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved train channel stats to %s (%.1fs)", stats_cache_path, time.time() - t0)
    return {
        "means": means.astype(np.float32),
        "stds": stds.astype(np.float32),
        "fallback_fill": fallback.astype(np.float32),
    }


def build_or_load_user_cohort(
    all_test_users: list[str],
    max_users: int,
    cohort_seed: int,
    cohort_path: Path,
) -> list[str]:
    """Deterministic unbiased uniform random subset of test users."""
    if cohort_path.exists():
        raw = json.loads(cohort_path.read_text(encoding="utf-8"))
        users = [str(u) for u in raw["users"]]
        if len(users) == max_users:
            logger.info("Loaded deterministic test user cohort (%d users) from %s", len(users), cohort_path)
            return users

    sorted_users = sorted(set(str(u) for u in all_test_users))
    if max_users >= len(sorted_users):
        chosen = sorted_users
    else:
        rng = np.random.default_rng(cohort_seed)
        idx = rng.choice(len(sorted_users), size=max_users, replace=False)
        chosen = sorted(sorted_users[i] for i in idx)

    cohort_path.parent.mkdir(parents=True, exist_ok=True)
    cohort_path.write_text(
        json.dumps(
            {
                "sampling": "uniform_without_replacement_over_applicable_test_users",
                "seed": int(cohort_seed),
                "total_applicable_test_users": len(sorted_users),
                "selected_users": len(chosen),
                "users": chosen,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved deterministic test user cohort (%d / %d users) to %s", len(chosen), len(sorted_users), cohort_path)
    return chosen


def compare_against_reference(
    per_user_df: pd.DataFrame,
    ref_parquet: Path,
) -> dict:
    """Compare reproduced per_user_errors against official HF leaderboard reference parquet."""
    ref_df = pd.read_parquet(ref_parquet)
    key_cols = ["scenario", "split", "channel", "channel_type", "user_id"]
    a = per_user_df.copy()
    b = ref_df.copy()
    for df in (a, b):
        for c in key_cols + ["subgroup_attr", "subgroup_value"]:
            if c in df.columns:
                df[c] = df[c].astype(str)
    a = a[(a["subgroup_attr"] == "all") & (a["subgroup_value"] == "all") & (a["split"] == "test")]
    b = b[(b["subgroup_attr"] == "all") & (b["subgroup_value"] == "all") & (b["split"] == "test")]

    # Restrict reference to users evaluated in this run (full set when max_users is None).
    eval_users = set(a["user_id"].unique())
    b_sub = b[b["user_id"].isin(eval_users)]

    merged = a[key_cols + ["E_per_user"]].merge(
        b_sub[key_cols + ["E_per_user"]],
        on=key_cols,
        how="inner",
        suffixes=("_repro", "_ref"),
    )
    diff = np.abs(
        merged["E_per_user_repro"].to_numpy(dtype=np.float64)
        - merged["E_per_user_ref"].to_numpy(dtype=np.float64)
    )
    x = merged["E_per_user_repro"].to_numpy(dtype=np.float64)
    y = merged["E_per_user_ref"].to_numpy(dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    corr = float(np.corrcoef(x[finite], y[finite])[0, 1]) if finite.sum() > 2 else float("nan")
    return {
        "ref_parquet": str(ref_parquet),
        "n_rows_repro": int(len(a)),
        "n_rows_ref_matched_users": int(len(b_sub)),
        "n_rows_joined": int(len(merged)),
        "n_users_repro": int(len(eval_users)),
        "max_abs_diff": float(np.max(diff)) if len(diff) else float("nan"),
        "mean_abs_diff": float(np.mean(diff)) if len(diff) else float("nan"),
        "median_abs_diff": float(np.median(diff)) if len(diff) else float("nan"),
        "p99_abs_diff": float(np.percentile(diff, 99)) if len(diff) else float("nan"),
        "pearson_corr": corr,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Track 2A Imputation models on OpenMHC Full")
    ap.add_argument(
        "--model-type",
        required=True,
        choices=["locf", "linear", "mean", "baselines_all", "dlinear", "lsm2"],
    )
    ap.add_argument("--model-name", required=True, help="Canonical method label in output parquet")
    ap.add_argument("--release-dir", default=None, help="Release directory for dlinear or lsm2")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "datasets" / "openmhc" / "data"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / ".local" / "openmhc-repro" / "imputation" / "test_substrates"))
    ap.add_argument("--stats-cache", default=str(REPO_ROOT / ".local" / "openmhc-repro" / "imputation" / "train_channel_stats.json"))
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--torch-dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--batch-size", type=int, default=512, help="Outer DataLoader batch size")
    ap.add_argument("--inference-batch-size", type=int, default=64, help="Model inner inference batch size")
    ap.add_argument("--max-users", type=int, default=None, help="Optional deterministic participant cohort size")
    ap.add_argument("--cohort-seed", type=int, default=42)
    ap.add_argument("--cohort-file", default=None, help="Optional explicit JSON cohort file")
    ap.add_argument("--reference-parquet", default=None, help="Optional HF reference parquet for parity check")
    ap.add_argument("--keep-pairs", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_work_dir = out_dir / f"_work_{args.model_name}"
    if run_work_dir.exists():
        shutil.rmtree(run_work_dir)
    run_work_dir.mkdir(parents=True, exist_ok=True)

    masks_dir = data_dir / "imputation" / "masks" / "sharable_users_seed42_2026_max91d"
    splits_file = data_dir / "splits" / "sharable_users_seed42_2026.json"

    data_cfg = DataConfig(
        daily_hf_dir=str(data_dir / "processed" / "daily_hf"),
        split_file=str(splits_file),
        version="full",
        split_seed=42,
        batch_size=args.batch_size,
        num_workers=0,
        num_eval_workers=1,
        pin_memory=False,
        n_days=1,
    )
    masking_cfg = MaskingConfig(mask_seed=42, masks_file=str(masks_dir))
    eval_cfg = EvalConfig(eval_splits=["test"])
    cfg = ImputationEvalConfig(
        seed=42,
        data=data_cfg,
        masking=masking_cfg,
        output=OutputConfig(results_dir=str(run_work_dir)),
        evaluation=eval_cfg,
        visualization=VisualizationConfig(),
        wandb=WandbConfig(),
    )

    # 1. Load dataset & official splits using fast metadata-only QA filtering (exact equivalent of apply_filters)
    import datasets as hf_ds
    from data.filters.daily_filters import LowChannelVarianceFilter, WearTimeFilter
    from data.transforms.nan_transforms import ZeroToNaNTransform
    from imputation_evaluation.data.data_loader import ImputationDataset, LoadedData
    from imputation_evaluation.data.splits import load_split_file

    filter_cache_path = out_dir.parent / "daily_hf_filtered_indices.npy"
    raw_ds = hf_ds.load_from_disk(str(data_dir / "processed" / "daily_hf"))
    if filter_cache_path.exists():
        keep_idx = np.load(filter_cache_path)
        logger.info("Loaded cached QA-filtered row indices (%d / %d) from %s", len(keep_idx), len(raw_ds), filter_cache_path)
    else:
        t_filt = time.time()
        meta_ds = raw_ds.select_columns(["total_nonwear_minutes", "channel_variance"])
        wf = WearTimeFilter(0.5)
        vf = LowChannelVarianceFilter(None)
        keep_list = []
        chunk_sz = 100000
        for s0 in range(0, len(meta_ds), chunk_sz):
            s1 = min(s0 + chunk_sz, len(meta_ds))
            b = meta_ds[s0:s1]
            m1 = wf(b)
            m2 = vf(b)
            for j, (ok1, ok2) in enumerate(zip(m1, m2)):
                if ok1 and ok2:
                    keep_list.append(s0 + j)
        keep_idx = np.asarray(keep_list, dtype=np.int64)
        filter_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(filter_cache_path, keep_idx)
        logger.info("Fast metadata-only QA filter: %d -> %d rows in %.1fs (cached to %s)", len(raw_ds), len(keep_idx), time.time() - t_filt, filter_cache_path)

    ds_filt = raw_ds.select(keep_idx.tolist())
    user_ids_arr = np.asarray(ds_filt["user_id"])
    splits = load_split_file(splits_file)
    tr_idx = np.where(np.isin(user_ids_arr, np.array(list(splits["train"]))))[0].tolist()
    va_idx = np.where(np.isin(user_ids_arr, np.array(list(splits["validation"]))))[0].tolist()
    te_idx = np.where(np.isin(user_ids_arr, np.array(list(splits["test"]))))[0].tolist()
    zero_to_nan = ZeroToNaNTransform()
    loaded_data = LoadedData(
        train_loader=None,
        val_loader=None,
        test_loader=None,
        hf_dataset=ds_filt,
        split_indices={"train": tr_idx, "val": va_idx, "test": te_idx},
        zero_to_nan_transform=zero_to_nan,
        n_days=1,
    )
    loader_obj = ImputationDataLoader(cfg.data)

    # 2. Load or compute exact train-split channel stats
    train_stats = compute_or_load_train_stats(
        loaded_data,
        Path(args.stats_cache).resolve(),
        data_dir / "processed" / "normalization_stats.json",
    )

    # 3. Load official precomputed test masks across all 6 scenarios
    generators = create_mask_generators(cfg.masking)
    scenario_names = [g.name for g in generators]
    mask_cache = MaskCache.load(masks_dir=masks_dir, scenarios=scenario_names, splits=["test"])
    mask_cache.check_sample_keys(loaded_data.hf_dataset, loaded_data.split_indices)

    applicable_test_indices = set(mask_cache.get_applicable_indices("test"))
    all_user_ids = list(loaded_data.hf_dataset["user_id"])
    test_split_hf_indices = loaded_data.split_indices["test"]

    selected_users: list[str] | None = None
    if args.max_users is not None or args.cohort_file is not None:
        applicable_users = sorted({str(all_user_ids[test_split_hf_indices[si]]) for si in applicable_test_indices})
        if args.cohort_file is not None:
            cohort_path = Path(args.cohort_file).resolve()
            selected_users = [str(u) for u in json.loads(cohort_path.read_text(encoding="utf-8"))["users"]]
        else:
            cohort_path = out_dir.parent / "cohorts" / f"cohort_u{args.max_users}_seed{args.cohort_seed}.json"
            selected_users = build_or_load_user_cohort(
                applicable_users, args.max_users, args.cohort_seed, cohort_path
            )
        selected_set = set(selected_users)
        applicable_test_indices = {
            si for si in applicable_test_indices if str(all_user_ids[test_split_hf_indices[si]]) in selected_set
        }
        logger.info(
            "Filtered to %d deterministic test users -> %d applicable test days",
            len(selected_set),
            len(applicable_test_indices),
        )
    else:
        logger.info("Full test split: %d applicable test days", len(applicable_test_indices))

    # Build list of (mtype, mname, ref_pq) jobs to evaluate using this single dataset load
    if args.model_type == "baselines_all":
        ref_root = Path(args.reference_parquet).resolve() if args.reference_parquet else None
        jobs = [
            ("locf", "locf", (ref_root / "locf.parquet") if ref_root and ref_root.is_dir() else None),
            ("linear", "linear", (ref_root / "linear.parquet") if ref_root and ref_root.is_dir() else None),
            ("mean", "mean", (ref_root / "mean.parquet") if ref_root and ref_root.is_dir() else None),
        ]
    else:
        jobs = [
            (
                args.model_type,
                args.model_name,
                Path(args.reference_parquet).resolve() if args.reference_parquet else None,
            )
        ]

    # Build eval DataLoader once (test split only)
    _, eval_test_loader = loader_obj.create_eval_loaders(
        split_indices=loaded_data.split_indices,
        hf_dataset=loaded_data.hf_dataset,
        batch_size=cfg.data.batch_size,
        num_workers=0,
        pin_memory=False,
        applicable_indices={"test": applicable_test_indices},
        user_grouped_batches=False,
    )

    for mtype, mname, ref_pq in jobs:
        job_work = out_dir / f"_work_{mname}"
        if job_work.exists():
            shutil.rmtree(job_work)
        job_work.mkdir(parents=True, exist_ok=True)

        if mtype == "locf":
            imputer = CachedStatsLOCFImputer(train_stats["means"], data_dir=data_dir)
        elif mtype == "linear":
            imputer = CachedStatsLinearImputer(train_stats["means"], data_dir=data_dir)
        elif mtype == "mean":
            imputer = CachedStatsMeanImputer(train_stats["means"], data_dir=data_dir)
        elif mtype == "dlinear":
            if not args.release_dir:
                raise ValueError("--release-dir required for dlinear")
            imputer = DLinearImputer.from_release(
                args.release_dir,
                version="full",
                device=args.device,
                inference_batch_size=args.inference_batch_size,
                data_dir=data_dir,
            )
        elif mtype == "lsm2":
            if not args.release_dir:
                raise ValueError("--release-dir required for lsm2")
            imputer = AutocastLSM2Imputer.from_release(
                args.release_dir,
                version="full",
                device=args.device,
                inference_batch_size=args.inference_batch_size,
                inference_dropout_removal_ratio=0.0,
                torch_dtype=args.torch_dtype,
                data_dir=data_dir,
            )
        else:
            raise ValueError(f"Unsupported model_type: {mtype}")

        adapter = _PrecomputedStatsAdapter(
            imputer,
            method_name=mname,
            channel_stds=train_stats["stds"],
            fallback_fill=train_stats["fallback_fill"],
        )

        pairs_dir = job_work / "pairs"
        t_eval = time.time()
        evaluator = ImputationEvaluator(
            scenarios=scenario_names,
            num_eval_workers=1,
            n_days=1,
            pairs_dir=pairs_dir,
        )
        evaluator.run(
            val_loader=None,
            test_loader=eval_test_loader,
            mask_cache=mask_cache,
            method=adapter,
            channel_stds=train_stats["stds"],
            hf_dataset=loaded_data.hf_dataset,
            split_indices=loaded_data.split_indices,
            zero_to_nan_transform=loaded_data.zero_to_nan_transform,
            fallback_fill=train_stats["fallback_fill"],
        )
        eval_sec = time.time() - t_eval
        logger.info("[%s] Evaluation forward+pairs finished in %.1fs", mname, eval_sec)

        per_user_df, display = build_per_user_errors(
            method_pairs_dir=pairs_dir,
            method_name=mname,
            scenarios=scenario_names,
            splits=["test"],
            channel_stds=train_stats["stds"],
            include_auc=True,
        )

        sidecar = read_fallback_sidecar(pairs_dir, "test") or {}
        scenarios_summary = {}
        for sc in scenario_names:
            sc_counts = merge_counts_and_fallback(sidecar.get(sc), n_channels=N_CHANNELS)
            disp = display.get((sc, "test"), {})
            scenarios_summary[sc] = {
                "n_samples": int(disp.get("n_samples", 0)),
                "overall_fallback_rate": float(sc_counts.get("overall_fallback_rate", 0.0)),
                "continuous": disp.get("continuous", {}),
                "binary": disp.get("binary", {}),
            }

        out_parquet = out_dir / f"{mname}.parquet"
        write_per_user_errors_parquet(per_user_df, out_parquet)

        parity = None
        if ref_pq and ref_pq.exists():
            parity = compare_against_reference(per_user_df, ref_pq)
            logger.info(
                "[%s] Parity vs HF ref: joined=%d, corr=%.8f, median_abs_diff=%.3e, max_abs_diff=%.3e",
                mname,
                parity["n_rows_joined"],
                parity["pearson_corr"],
                parity["median_abs_diff"],
                parity["max_abs_diff"],
            )

        run_meta = {
            "model_name": mname,
            "model_type": mtype,
            "release_dir": str(Path(args.release_dir).resolve()) if args.release_dir else None,
            "device": args.device,
            "torch_dtype": args.torch_dtype,
            "batch_size": args.batch_size,
            "inference_batch_size": args.inference_batch_size,
            "n_applicable_test_days": len(applicable_test_indices),
            "n_users_evaluated": int(per_user_df["user_id"].nunique()) if not per_user_df.empty else 0,
            "n_rows": int(len(per_user_df)),
            "max_users": args.max_users,
            "cohort_seed": args.cohort_seed if args.max_users is not None else None,
            "eval_sec": round(eval_sec, 2),
            "total_sec": round(time.time() - t_start, 2),
            "scenarios": scenarios_summary,
            "parity_vs_hf_ref": parity,
        }
        meta_path = out_dir / f"{mname}.run.json"
        meta_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
        logger.info("Saved %s and %s", out_parquet, meta_path)

        if not args.keep_pairs:
            shutil.rmtree(job_work, ignore_errors=True)

    if run_work_dir.exists() and not args.keep_pairs:
        shutil.rmtree(run_work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
