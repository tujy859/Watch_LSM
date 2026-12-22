"""Evaluate Track 1 (Downstream Health Prediction, 32 tasks) on OpenMHC Full.

Uses the official `openmhc.evaluate_prediction` engine and `openmhc.LinearProbe`
(RobustStandardScaler -> PCA-50 -> LogisticRegression / LogRegOrdinal / OLS) across
all 32 official tasks and all 5 domains on the full test split (1,762 test users).

Memory-safe design for 32 GB hosts (avoiding upstream `prepare_daily_hourly_hf`'s
~20 GB intermediate Python-list / Arrow-copy RAM spike):
- Uses `LazyHourlyStore` over mmap'd Arrow `daily_hourly_hf` (`<400 MB` RAM) to serve
  exact `(n, 24, 19)` NaN-at-missing tensors and chunked scans.
- `linear`: Exact raw 38-d `[mean(19) | std(19)]` + demographics + official linear probe.
- `multirocket`: Official 49,728-d MultiRocket + PCA-50 linear probe via chunked transform.
- `chronos2`: Official Chronos-2 last-latent encoder + channel mean-pool + PCA-50 linear probe.
  Exploits full-history task invariance (`TemporalWindowConfig().is_full_history == True`)
  so each eligible participant (5,319 train+test users) runs once on XPU.
- `lsm2`: Official LSM-2 ViT-1D dense encoder (`forward_encoder_dense`) + observed-token
  mean-pool + per-user day mean-pool + PCA-50 linear probe on Intel Arc XPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
import warnings
from collections import defaultdict
from pathlib import Path

import datasets as hf_ds
import numpy as np
import pandas as pd
import torch

import openmhc
from data.processing.hf_config import N_CHANNELS
from downstream_evaluation.config import PROBE_BY_TASK_TYPE, ClassifierConfig
from downstream_evaluation.data.loader import DataLoader as MHCDownstreamLoader
from downstream_evaluation.data.provider import lookup_filename
from downstream_evaluation.data.splits import load_split_file
from downstream_evaluation.demo_covariates import (
    apply_demographics,
    build_demo_user_lookup_from_labels_df,
)
from downstream_evaluation.evaluation.bootstrap_skill_rank import reduce_substrate_to_point
from downstream_evaluation.models._feature_align import aligned_feature_matrix
from downstream_evaluation.models.lsm2.model import _build_transforms, _load_lsm2_model
from downstream_evaluation.models.multirocket import (
    MAX_DILATIONS_PER_KERNEL,
    N_FEATURES_PER_KERNEL,
    NORMALISE,
    NUM_KERNELS,
)
from downstream_evaluation.models.registry import create_model
from downstream_evaluation.models.tsfm import build_user_timeline, build_window
from openmhc._evaluate import _DatasetPaths
from openmhc.models.lsm2.utils import create_inherited_mask

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
_DEMO_COVARIATES = ["age", "BiologicalSex", "BMI_values"]


class LazyHourlyStore:
    """Memory-efficient Arrow-backed reader for `daily_hourly_hf` (<400 MB RAM)."""

    def __init__(self, data_dir: Path) -> None:
        paths = _DatasetPaths.from_root(str(data_dir))
        ds = hf_ds.load_from_disk(str(paths.daily_hourly_hf))
        if isinstance(ds, hf_ds.DatasetDict):
            ds = hf_ds.concatenate_datasets(list(ds.values()))
        self._ds = ds
        self._table = ds.data
        self._users = [str(u) for u in ds["user_id"]]
        self._dates = [str(d)[:10] for d in ds["date"]]
        self._rows_by_user: dict[str, list[int]] = defaultdict(list)
        self._row_by_key: dict[tuple[str, str], int] = {}
        for i, (u, d) in enumerate(zip(self._users, self._dates)):
            self._rows_by_user[u].append(i)
            self._row_by_key[(u, d)] = i
        logger.info(
            "LazyHourlyStore indexed %d rows, %d users",
            len(self._users),
            len(self._rows_by_user),
        )

    def __len__(self) -> int:
        return len(self._users)

    def _slice_rows(self, indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Fetch selected rows as (n, 24, 19) float32 values (NaN at missing) and mask."""
        if not indices:
            empty = np.empty((0, 24, N_CHANNELS), dtype=np.float32)
            return empty, empty.copy()
        sub = self._ds.select(indices).with_format("numpy")
        vals = np.asarray(sub["values"], dtype=np.float32)  # (n, 19, 24)
        mask = np.asarray(sub["mask"], dtype=np.float32)  # (n, 19, 24)
        vals = np.ascontiguousarray(vals.transpose(0, 2, 1))  # (n, 24, 19)
        mask = np.ascontiguousarray(mask.transpose(0, 2, 1))
        vals[mask > 0.5] = np.nan
        return vals, mask

    def iter_chunks(self, chunk_size: int = 20000):
        """Yield `(start, end, vals_24_19, mask_24_19, users_slice)` in bounded memory."""
        n = len(self._users)
        ds_np = self._ds.with_format("numpy")
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            batch = ds_np[start:end]
            vals = np.asarray(batch["values"], dtype=np.float32)  # (B, 19, 24)
            mask = np.asarray(batch["mask"], dtype=np.float32)  # (B, 19, 24)
            vals = np.ascontiguousarray(vals.transpose(0, 2, 1))  # (B, 24, 19)
            mask = np.ascontiguousarray(mask.transpose(0, 2, 1))
            vals[mask > 0.5] = np.nan
            yield start, end, vals, mask, self._users[start:end]

    def user_days(self, user_id: str) -> tuple[np.ndarray, list[str]]:
        """Exact twin of `DataLoader.user_days`: date-ascending `(vals (n, 24, 19), dates)`."""
        rows = self._rows_by_user.get(str(user_id), [])
        if not rows:
            return np.empty((0, 24, N_CHANNELS), dtype=np.float32), []
        order = sorted(rows, key=lambda i: self._dates[i])
        vals, _ = self._slice_rows(order)
        return vals, [self._dates[i] for i in order]


class FastLinearTrack1:
    """Memory-safe exact replica of `downstream_evaluation.models.linear.Linear`."""

    name = "linear"
    input_granularity = "daily"
    needs_segments = False

    def __init__(self, data_dir: Path, cache_file: Path, seed: int = 42) -> None:
        self._data_dir = Path(data_dir).resolve()
        self._cache_file = Path(cache_file).resolve()
        self.seed = int(seed)
        self._ctx = None
        self._clf = None
        self._ttype: str | None = None
        self._demo_lookup: dict | None = None
        self._day_feats: np.ndarray | None = None  # (N, 38) float32
        self._row_by_key: dict[tuple[str, str], int] | None = None

    def set_context(self, ctx) -> None:
        self._ctx = ctx

    def _ensure_ready(self) -> None:
        if self._day_feats is not None:
            return
        paths = _DatasetPaths.from_root(str(self._data_dir))
        lookup_path = Path(paths.root) / "processed" / lookup_filename("daily", full_history=True)
        labels_df = pd.read_parquet(lookup_path)
        self._demo_lookup = build_demo_user_lookup_from_labels_df(labels_df, _DEMO_COVARIATES)

        store = LazyHourlyStore(self._data_dir)
        self._row_by_key = store._row_by_key

        if self._cache_file.exists():
            z = np.load(self._cache_file)
            if len(z["day_feats"]) == len(store):
                self._day_feats = z["day_feats"].astype(np.float32)
                logger.info("Loaded cached per-day 38-d Linear stats from %s", self._cache_file)
                return

        t0 = time.time()
        n = len(store)
        feats = np.empty((n, 2 * N_CHANNELS), dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for start, end, vals, _mask, _u in store.iter_chunks(chunk_size=25000):
                seg_mean = np.nanmean(vals, axis=1)  # (B, 19)
                seg_std = np.nanstd(vals, axis=1)  # (B, 19)
                feats[start:end, :N_CHANNELS] = seg_mean
                feats[start:end, N_CHANNELS:] = seg_std
        self._day_feats = feats
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self._cache_file, day_feats=feats)
        logger.info("Computed & cached per-day 38-d Linear stats (%d rows) in %.1fs", n, time.time() - t0)

    def _features(self) -> np.ndarray:
        self._ensure_ready()
        out = np.zeros((len(self._ctx.user_ids), 2 * N_CHANNELS), dtype=np.float32)
        for i, (uid, dates) in enumerate(zip(self._ctx.user_ids, self._ctx.dates)):
            u = str(uid)
            rows = sorted(
                self._row_by_key[(u, k)]
                for d in dates
                if (u, k := str(d)[:10]) in self._row_by_key
            )
            if rows:
                out[i] = np.mean(self._day_feats[rows], axis=0)
            else:
                out[i] = np.nan
        X = apply_demographics(
            out, self._ctx.user_ids, self._ctx.task, self._demo_lookup, _DEMO_COVARIATES
        )
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, data, labels, task_type) -> None:
        self._ttype = task_type
        X = self._features()
        y = labels.astype(int) if self._ttype in ("binary", "multiclass", "ordinal") else labels
        cfg = ClassifierConfig(
            type=PROBE_BY_TASK_TYPE[self._ttype], use_scaler=True, pca_n_components=None
        )
        self._clf = create_model(cfg, random_state=self.seed, task_type=self._ttype)
        self._clf.fit(X, y)

    def predict(self, data) -> np.ndarray:
        X = self._features()
        if self._ttype == "binary":
            return self._clf.predict_proba(X)[:, 1]
        return self._clf.predict(X)


class MemorySafeMultiRocket:
    """Memory-safe exact MultiRocket + PCA-50 probe using chunked Arrow reads."""

    name = "multirocket"
    input_granularity = "daily"
    needs_segments = False

    def __init__(self, data_dir: Path, cache_file: Path, seed: int = 42, n_jobs: int = 4) -> None:
        self._data_dir = Path(data_dir).resolve()
        self._cache_file = Path(cache_file).resolve()
        self.seed = int(seed)
        self._n_jobs = int(n_jobs)
        self._ctx = None
        self._probe = None
        self._pooled: dict[str, np.ndarray] | None = None

    def set_context(self, ctx) -> None:
        self._ctx = ctx

    def _ensure_pooled(self) -> None:
        if self._pooled is not None:
            return
        if self._cache_file.exists():
            z = np.load(self._cache_file, allow_pickle=True)
            uids = z["user_ids"].astype(str)
            emb = z["embeddings"].astype(np.float32)
            self._pooled = {u: emb[i] for i, u in enumerate(uids)}
            logger.info("Loaded cached MultiRocket features (%d users) from %s", len(self._pooled), self._cache_file)
            return

        from sktime.transformations.panel.rocket import MultiRocketMultivariate

        t0 = time.time()
        paths = _DatasetPaths.from_root(str(self._data_dir))
        split_users = load_split_file(paths.splits_file)
        train_set = {str(u) for u in split_users["train"]}
        store = LazyHourlyStore(self._data_dir)

        # Pass 1: exact train-split per-channel mean/std over observed (mask < 0.5)
        sums = np.zeros(N_CHANNELS, dtype=np.float64)
        sq = np.zeros(N_CHANNELS, dtype=np.float64)
        counts = np.zeros(N_CHANNELS, dtype=np.float64)
        train_indices = []
        for start, end, vals, mask, users_chunk in store.iter_chunks(chunk_size=25000):
            is_tr = np.array([u in train_set for u in users_chunk], dtype=bool)
            if not is_tr.any():
                continue
            for rel_i in np.flatnonzero(is_tr):
                train_indices.append(start + int(rel_i))
            tv = np.nan_to_num(vals[is_tr], nan=0.0)
            tm = mask[is_tr]
            obs = tm < 0.5
            vm = np.where(obs, tv, 0.0)
            sums += vm.sum(axis=(0, 1))
            sq += (vm ** 2).sum(axis=(0, 1))
            counts += obs.sum(axis=(0, 1))
        means = np.zeros(N_CHANNELS, dtype=np.float64)
        stds = np.ones(N_CHANNELS, dtype=np.float64)
        valid = counts > 0
        means[valid] = sums[valid] / counts[valid]
        var = np.maximum(0.0, (sq[valid] / counts[valid]) - means[valid] ** 2)
        sigma = np.sqrt(var)
        stds[valid] = np.where(sigma > 1e-6, sigma, 1.0)
        means_f32 = means.astype(np.float32)
        stds_f32 = stds.astype(np.float32)
        logger.info("MultiRocket pass-1 train stats computed over %d train segments (%.1fs)", len(train_indices), time.time() - t0)

        # Fit MultiRocket kernels on train segments (float32 -> float64 inside sktime)
        # Note: allocate single contiguous train panel (len(train_indices) ~ 680k * 19 * 24 * 4B = 1.24 GB)
        n_tr = len(train_indices)
        tr_panel = np.empty((n_tr, N_CHANNELS, 24), dtype=np.float32)
        pos = 0
        for start, end, vals, mask, users_chunk in store.iter_chunks(chunk_size=25000):
            is_tr = np.array([u in train_set for u in users_chunk], dtype=bool)
            k = int(is_tr.sum())
            if k == 0:
                continue
            X = (np.nan_to_num(vals[is_tr], nan=0.0) - means_f32) / stds_f32
            X *= (1.0 - mask[is_tr])
            np.nan_to_num(X, copy=False, nan=0.0)
            tr_panel[pos : pos + k] = X.transpose(0, 2, 1)
            pos += k

        transformer = MultiRocketMultivariate(
            num_kernels=NUM_KERNELS,
            max_dilations_per_kernel=MAX_DILATIONS_PER_KERNEL,
            n_features_per_kernel=N_FEATURES_PER_KERNEL,
            normalise=NORMALISE,
            n_jobs=self._n_jobs,
            random_state=self.seed,
        )
        transformer.fit(tr_panel.astype(np.float64, copy=False))
        del tr_panel
        logger.info("MultiRocket kernel fit completed in %.1fs", time.time() - t0)

        # Pass 2: chunk-transform & running per-user mean (5000 rows * 49728 * 4B ~ 1 GB)
        u_sums: dict[str, np.ndarray] = {}
        u_counts: dict[str, int] = {}
        for start, end, vals, mask, users_chunk in store.iter_chunks(chunk_size=5000):
            X = (np.nan_to_num(vals, nan=0.0) - means_f32) / stds_f32
            X *= (1.0 - mask)
            np.nan_to_num(X, copy=False, nan=0.0)
            panel = X.transpose(0, 2, 1).astype(np.float64, copy=False)
            feats = np.asarray(transformer.transform(panel), dtype=np.float32)
            for i, u in enumerate(users_chunk):
                if u in u_sums:
                    u_sums[u] += feats[i]
                    u_counts[u] += 1
                else:
                    u_sums[u] = feats[i].copy()
                    u_counts[u] = 1
            del feats, panel
            logger.info("MultiRocket transform: %d/%d segments (%.1fs)", end, len(store), time.time() - t0)

        self._pooled = {
            u: (u_sums[u] / max(u_counts[u], 1)).astype(np.float16).astype(np.float32) for u in u_sums
        }
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        uids = sorted(self._pooled.keys())
        mat = np.stack([self._pooled[u] for u in uids], axis=0).astype(np.float16)
        np.savez_compressed(self._cache_file, user_ids=np.array(uids), embeddings=mat)
        logger.info("Saved MultiRocket cache (%d users) -> %s", len(uids), self._cache_file)

    def fit(self, data, labels, task_type) -> None:
        self._ensure_pooled()
        X = aligned_feature_matrix("MultiRocket", self._ctx.user_ids, self._pooled, "segment store")
        self._probe = openmhc.LinearProbe(task_type, seed=self.seed).fit(X, labels)

    def predict(self, data) -> np.ndarray:
        self._ensure_pooled()
        X = aligned_feature_matrix("MultiRocket", self._ctx.user_ids, self._pooled, "segment store")
        return self._probe.predict(X)


def _predict_last_latent_xpu(
    pipeline,
    x_np: np.ndarray,
    *,
    prediction_length: int = 24,
    context_length: int = 336,
    batch_size: int = 32,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Faithful port of `downstream_evaluation.models.chronos2._predict_last_latent` with XPU/bf16 support."""
    from torch.utils.data import DataLoader
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    model_device = pipeline.model.device
    model_dtype = pipeline.model.dtype
    ctx_len = min(int(context_length), int(pipeline.model_context_length))
    num_output_patches = min(
        math.ceil(prediction_length / pipeline.model_output_patch_size),
        pipeline.max_output_patches,
    )
    output_size = num_output_patches * pipeline.model_output_patch_size

    test_dataset = Chronos2Dataset(
        x_np,
        context_length=ctx_len,
        prediction_length=prediction_length,
        batch_size=batch_size,
        output_patch_size=pipeline.model_output_patch_size,
        mode=DatasetMode.TEST,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=None,
        pin_memory=(model_device.type == "cuda"),
        shuffle=False,
        drop_last=False,
    )

    all_latents: list[torch.Tensor] = []
    use_autocast = amp_dtype is not None and model_device.type in ("xpu", "cuda")

    with torch.no_grad():
        for batch in test_loader:
            batch_context = batch["context"].to(device=model_device, dtype=model_dtype)
            batch_group_ids = batch["group_ids"].to(device=model_device)
            batch_fc = batch["future_covariates"]
            encode_kwargs: dict = {}
            if batch_fc is not None:
                batch_fc = batch_fc.to(device=model_device, dtype=model_dtype)
                if output_size > batch_fc.shape[1]:
                    pad = torch.full(
                        (len(batch_fc), output_size - batch_fc.shape[1]),
                        fill_value=torch.nan,
                        device=model_device,
                        dtype=model_dtype,
                    )
                    batch_fc = torch.cat([batch_fc, pad], dim=1)
                else:
                    batch_fc = batch_fc[..., :output_size]
                encode_kwargs["future_covariates"] = batch_fc

            if use_autocast:
                with torch.amp.autocast(device_type=model_device.type, dtype=amp_dtype):
                    encoder_outputs, *_ = pipeline.model.encode(
                        context=batch_context,
                        group_ids=batch_group_ids,
                        num_output_patches=num_output_patches,
                        **encode_kwargs,
                    )
            else:
                encoder_outputs, *_ = pipeline.model.encode(
                    context=batch_context,
                    group_ids=batch_group_ids,
                    num_output_patches=num_output_patches,
                    **encode_kwargs,
                )

            last_latents = encoder_outputs.last_hidden_state[:, -1, :].to(
                dtype=torch.float32, device="cpu"
            )
            for start, end in batch["target_idx_ranges"]:
                all_latents.append(last_latents[start:end])

    return torch.stack(all_latents, dim=0).numpy().astype(np.float32)


class FastChronos2Track1:
    """Memory-safe deduplicated full-history Chronos-2 Track 1 encoder on XPU."""

    input_granularity = "daily"
    needs_segments = False

    def __init__(
        self,
        *,
        method_name: str,
        checkpoint: Path,
        data_dir: Path,
        cache_file: Path,
        device: str = "xpu",
        torch_dtype: str = "bfloat16",
        window_hours: int = 336,
        batch_size: int = 16,
        prediction_length: int = 24,
        seed: int = 42,
    ) -> None:
        self.name = method_name
        self._checkpoint = Path(checkpoint).resolve()
        self._data_dir = Path(data_dir).resolve()
        self._cache_file = Path(cache_file).resolve()
        self._device = device
        self._torch_dtype = torch_dtype
        self._window_hours = int(window_hours)
        self._batch_size = int(batch_size)
        self._prediction_length = int(prediction_length)
        self.seed = int(seed)
        self._temporal = None
        self._ctx = None
        self._probe = None
        self._by_user: dict[str, np.ndarray] | None = None
        self.extraction_stats: dict = {}

    def set_temporal_window(self, temporal) -> None:
        self._temporal = temporal
        if not temporal.is_full_history:
            raise ValueError("FastChronos2Track1 requires full-history TemporalWindowConfig")

    def set_context(self, ctx) -> None:
        self._ctx = ctx

    def _ensure_embeddings(self) -> None:
        if self._by_user is not None:
            return
        if self._cache_file.exists():
            z = np.load(self._cache_file, allow_pickle=True)
            uids = z["user_ids"].astype(str)
            emb = z["embeddings"].astype(np.float32)
            self._by_user = {u: emb[i] for i, u in enumerate(uids)}
            self.extraction_stats = {"cached": True, "n_users": len(self._by_user), "dim": int(emb.shape[1])}
            logger.info("[%s] Loaded cached user embeddings (%d users, dim=%d) from %s", self.name, len(self._by_user), emb.shape[1], self._cache_file)
            return

        from chronos import Chronos2Pipeline

        t0 = time.time()
        paths = _DatasetPaths.from_root(str(self._data_dir))
        split_users = load_split_file(paths.splits_file)
        target_split_users = {str(u) for u in split_users["train"]} | {str(u) for u in split_users["test"]}
        lookup_path = paths.root / "processed" / lookup_filename("daily", full_history=True)
        lk_users = set(pd.read_parquet(lookup_path, columns=["user_id"])["user_id"].astype(str).unique())
        eligible_users = sorted(target_split_users & lk_users)
        logger.info(
            "[%s] Extracting Chronos-2 last-latent for %d eligible train+test users (ctx=%d, device=%s, dtype=%s)",
            self.name, len(eligible_users), self._window_hours, self._device, self._torch_dtype,
        )

        ckpt_target = self._checkpoint
        manifest_file = ckpt_target / "openmhc_manifest.json"
        if manifest_file.exists():
            m = json.loads(manifest_file.read_text(encoding="utf-8"))
            ckpt_target = (ckpt_target / m["checkpoint"]).resolve()

        dtype_map = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        load_dtype = dtype_map[self._torch_dtype]
        pipeline = Chronos2Pipeline.from_pretrained(str(ckpt_target), device_map=self._device, dtype=load_dtype)
        pipeline.model.eval()
        amp_dtype = None if self._torch_dtype == "float32" else load_dtype

        store = LazyHourlyStore(self._data_dir)
        out_uids: list[str] = []
        out_embs: list[np.ndarray] = []
        batch_users: list[str] = []
        batch_x: list[np.ndarray] = []

        def flush() -> None:
            if not batch_x:
                return
            x_np = np.stack(batch_x, axis=0)
            latents = _predict_last_latent_xpu(
                pipeline,
                x_np,
                prediction_length=self._prediction_length,
                context_length=self._window_hours,
                batch_size=len(batch_x) * N_CHANNELS,
                amp_dtype=amp_dtype,
            )
            pooled = latents.mean(axis=1).astype(np.float32)
            out_uids.extend(batch_users)
            out_embs.append(pooled)
            batch_users.clear()
            batch_x.clear()

        for i, uid in enumerate(eligible_users, 1):
            day_values, day_dates = store.user_days(uid)
            timeline = build_user_timeline(day_values, day_dates, N_CHANNELS)
            if timeline is None:
                continue
            ex = build_window(
                timeline, uid, "all", "2020-06-01", self._window_hours, N_CHANNELS, weeks_after=None
            )
            if ex is None:
                continue
            x_item = np.where(ex.padding_mask, ex.window, np.nan).astype(np.float32, copy=False)
            batch_users.append(uid)
            batch_x.append(x_item)
            if len(batch_x) >= self._batch_size:
                flush()
            if i % 250 == 0 or i == len(eligible_users):
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (len(eligible_users) - i) / max(rate, 1e-6)
                logger.info("[%s] %d/%d users | %.1f users/s | elapsed=%.1fs | ETA=%.1fs", self.name, i, len(eligible_users), rate, elapsed, eta)
        flush()

        del pipeline
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()

        emb_mat = np.concatenate(out_embs, axis=0).astype(np.float32) if out_embs else np.empty((0, 768), dtype=np.float32)
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self._cache_file, user_ids=np.array(out_uids), embeddings=emb_mat)
        self._by_user = {u: emb_mat[idx] for idx, u in enumerate(out_uids)}
        elapsed = time.time() - t0
        self.extraction_stats = {
            "cached": False,
            "n_users": len(self._by_user),
            "dim": int(emb_mat.shape[1]),
            "window_hours": self._window_hours,
            "torch_dtype": self._torch_dtype,
            "elapsed_sec": round(elapsed, 2),
        }
        logger.info("[%s] Saved %d user embeddings -> %s (%.1fs)", self.name, len(self._by_user), self._cache_file, elapsed)

    def fit(self, data, labels, task_type) -> None:
        self._ensure_embeddings()
        X = aligned_feature_matrix(self.name, self._ctx.user_ids, self._by_user, "chronos2 cache")
        self._probe = openmhc.LinearProbe(task_type, seed=self.seed).fit(X, labels)

    def predict(self, data) -> np.ndarray:
        self._ensure_embeddings()
        X = aligned_feature_matrix(self.name, self._ctx.user_ids, self._by_user, "chronos2 cache")
        return self._probe.predict(X)


def _load_lsm2_model_safe(ckpt_path: Path, device: torch.device):
    """Load frozen LSM2ViT1D model without requiring LightningCLI/jsonargparse."""
    from openmhc.models.lsm2.modules import LSM2Module

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hp = {k: v for k, v in ckpt.get("hyper_parameters", {}).items() if not str(k).startswith("_")}
    module = LSM2Module(**hp)
    module.load_state_dict(ckpt["state_dict"], strict=True)
    model = module.model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


class FastLSM2Track1:
    """XPU-accelerated LSM-2 Track 1 encoder with optional deterministic per-user day cap."""

    input_granularity = "daily"
    needs_segments = False

    def __init__(
        self,
        *,
        method_name: str,
        checkpoint: Path,
        data_dir: Path,
        cache_file: Path,
        device: str = "xpu",
        torch_dtype: str = "bfloat16",
        batch_size: int = 8,
        max_days_per_user: int | None = None,
        seed: int = 42,
    ) -> None:
        self.name = method_name
        self._checkpoint = Path(checkpoint).resolve()
        self._data_dir = Path(data_dir).resolve()
        self._cache_file = Path(cache_file).resolve()
        self._device = device
        self._torch_dtype = torch_dtype
        self._batch_size = int(batch_size)
        self._max_days_per_user = max_days_per_user
        self.seed = int(seed)
        self._ctx = None
        self._probe = None
        self._by_user: dict[str, np.ndarray] | None = None
        self.extraction_stats: dict = {}

    def set_context(self, ctx) -> None:
        self._ctx = ctx

    def _ensure_embeddings(self) -> None:
        if self._by_user is not None:
            return
        if self._cache_file.exists():
            z = np.load(self._cache_file, allow_pickle=True)
            uids = z["user_ids"].astype(str)
            emb = z["embeddings"].astype(np.float32)
            self._by_user = {u: emb[i] for i, u in enumerate(uids)}
            self.extraction_stats = {
                "cached": True,
                "n_users": len(self._by_user),
                "dim": int(emb.shape[1]),
                "max_days_per_user": self._max_days_per_user,
            }
            logger.info("[%s] Loaded cached LSM-2 user embeddings (%d users) from %s", self.name, len(self._by_user), self._cache_file)
            return

        t0 = time.time()
        paths = _DatasetPaths.from_root(str(self._data_dir))
        split_users = load_split_file(paths.splits_file)
        target_split_users = {str(u) for u in split_users["train"]} | {str(u) for u in split_users["test"]}
        lookup_path = paths.root / "processed" / lookup_filename("daily", full_history=True)
        lk = pd.read_parquet(lookup_path, columns=["user_id", "date"])
        eligible_by_user: dict[str, list[str]] = defaultdict(list)
        for u, d in zip(lk["user_id"].astype(str), lk["date"].astype(str)):
            if u in target_split_users:
                eligible_by_user[u].append(d[:10])

        total_days = 0
        for u in list(eligible_by_user.keys()):
            ds = sorted(set(eligible_by_user[u]))
            if self._max_days_per_user is not None and len(ds) > self._max_days_per_user:
                idx = np.linspace(0, len(ds) - 1, num=self._max_days_per_user, dtype=int)
                ds = [ds[j] for j in idx]
            eligible_by_user[u] = ds
            total_days += len(ds)

        logger.info(
            "[%s] Extracting LSM-2 dense encoder embeddings: %d users, %d total days (max_days_per_user=%s, device=%s, dtype=%s)",
            self.name, len(eligible_by_user), total_days, self._max_days_per_user, self._device, self._torch_dtype,
        )

        ckpt_file = self._checkpoint
        if ckpt_file.is_dir():
            manifest = ckpt_file / "openmhc_manifest.json"
            if manifest.exists():
                m = json.loads(manifest.read_text(encoding="utf-8"))
                ckpt_file = (ckpt_file / m["checkpoint"]).resolve()
            else:
                ckpt_file = sorted(ckpt_file.glob("*.ckpt"))[0]

        dev = torch.device(self._device)
        model = _load_lsm2_model_safe(ckpt_file, dev)
        patch_size = model.patch_size
        transforms = _build_transforms(paths.daily_hf.parent / "normalization_stats.json")
        amp_dtype = {"float32": None, "bfloat16": torch.bfloat16, "float16": torch.float16}[self._torch_dtype]
        use_autocast = amp_dtype is not None and dev.type in ("xpu", "cuda")

        loader = MHCDownstreamLoader(str(self._data_dir), granularity="daily", resolution="minute")
        sorted_users = sorted(eligible_by_user.keys())
        out_uids: list[str] = []
        out_embs: list[np.ndarray] = []
        days_done = 0

        pending_x: list[torch.Tensor] = []
        pending_u: list[str] = []
        user_sums: dict[str, np.ndarray] = {}
        user_counts: dict[str, int] = {}
        buf_limit = max(self._batch_size * 16, 128)

        def _forward_encoder_exact_pruned(xb: torch.Tensor, inherited: torch.Tensor):
            B = xb.shape[0]
            x_clean = torch.nan_to_num(xb, nan=0.0)
            x_p = model.patch_embed(x_clean) + model.pos_embed.to(xb.device, dtype=xb.dtype)
            N, D = x_p.shape[1], x_p.shape[2]
            len_keep = max(1, int((inherited == 0).sum(dim=1).max().item()))
            if len_keep >= N:
                x_kept = x_p
                kept_mask = inherited
            else:
                order_key = inherited * (N + 1.0) + torch.arange(
                    N, device=xb.device, dtype=inherited.dtype
                ).unsqueeze(0)
                ids_shuffle = torch.argsort(order_key, dim=1)
                ids_keep = ids_shuffle[:, :len_keep]
                x_kept = torch.gather(x_p, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
                kept_mask = torch.gather(inherited, dim=1, index=ids_keep)
            attn_mask = torch.zeros(B, 1, 1, len_keep, device=xb.device)
            attn_mask.masked_fill_(kept_mask.unsqueeze(1).unsqueeze(2).bool(), float("-inf"))
            latent = model.encoder(x_kept, attn_mask=attn_mask)
            return latent, kept_mask

        def flush_days() -> None:
            nonlocal days_done
            if not pending_x:
                return
            X_all = torch.stack(pending_x, dim=0)
            inh_all = create_inherited_mask(X_all, patch_size=patch_size)
            obs_counts = (inh_all == 0).sum(dim=1).numpy()
            order = np.argsort(obs_counts, kind="stable")
            for start in range(0, len(order), self._batch_size):
                idx = order[start : start + self._batch_size]
                Xb = X_all[idx].to(dev)
                inherited = inh_all[idx].to(dev)
                with torch.no_grad():
                    if use_autocast:
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                            latent, mask_out = _forward_encoder_exact_pruned(Xb, inherited)
                    else:
                        latent, mask_out = _forward_encoder_exact_pruned(Xb, inherited)
                latent_np = latent.detach().cpu().float().numpy()
                mask_np = mask_out.detach().cpu().numpy()
                for j, orig_i in enumerate(idx):
                    obs = mask_np[j] == 0
                    if obs.sum() == 0:
                        continue
                    uid_j = pending_u[int(orig_i)]
                    vec = latent_np[j, obs, :].mean(axis=0).astype(np.float64)
                    if uid_j in user_sums:
                        user_sums[uid_j] += vec
                        user_counts[uid_j] += 1
                    else:
                        user_sums[uid_j] = vec
                        user_counts[uid_j] = 1
            days_done += len(pending_x)
            pending_x.clear()
            pending_u.clear()

        for ui, uid in enumerate(sorted_users, 1):
            day_values, _ = loader.participant_minute(uid, eligible_by_user[uid])
            for v in day_values:
                X = torch.as_tensor(v).float()
                for tr in transforms:
                    X = tr(X)
                pending_x.append(X)
                pending_u.append(uid)
                if len(pending_x) >= buf_limit:
                    flush_days()
            if ui % 250 == 0 or ui == len(sorted_users):
                flush_days()
                elapsed = time.time() - t0
                rate = days_done / max(elapsed, 1e-6)
                eta = (total_days - days_done) / max(rate, 1e-6)
                logger.info("[%s] %d/%d users | %d/%d days | %.1f days/s | elapsed=%.1fs | ETA=%.1fs", self.name, ui, len(sorted_users), days_done, total_days, rate, elapsed, eta)
        flush_days()

        del model
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()

        for uid in sorted_users:
            if uid in user_sums and user_counts[uid] > 0:
                out_uids.append(uid)
                out_embs.append((user_sums[uid] / user_counts[uid]).astype(np.float32))

        emb_mat = np.stack(out_embs, axis=0).astype(np.float32) if out_embs else np.empty((0, 384), dtype=np.float32)
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self._cache_file, user_ids=np.array(out_uids), embeddings=emb_mat)
        self._by_user = {u: emb_mat[idx] for idx, u in enumerate(out_uids)}
        elapsed = time.time() - t0
        self.extraction_stats = {
            "cached": False,
            "n_users": len(self._by_user),
            "n_days_encoded": int(days_done),
            "max_days_per_user": self._max_days_per_user,
            "dim": int(emb_mat.shape[1]),
            "torch_dtype": self._torch_dtype,
            "elapsed_sec": round(elapsed, 2),
        }
        logger.info("[%s] Saved %d LSM-2 user embeddings -> %s (%.1fs)", self.name, len(self._by_user), self._cache_file, elapsed)

    def fit(self, data, labels, task_type) -> None:
        self._ensure_embeddings()
        X = aligned_feature_matrix(self.name, self._ctx.user_ids, self._by_user, "lsm2 cache")
        self._probe = openmhc.LinearProbe(task_type, seed=self.seed).fit(X, labels)

    def predict(self, data) -> np.ndarray:
        self._ensure_embeddings()
        X = aligned_feature_matrix(self.name, self._ctx.user_ids, self._by_user, "lsm2 cache")
        return self._probe.predict(X)


def compare_against_reference(sub_df: pd.DataFrame, ref_parquet: Path) -> dict:
    """Compare reproduced Track 1 per-user predictions vs HF reference parquet."""
    ref_df = pd.read_parquet(ref_parquet)
    a = sub_df[sub_df["subgroup_attr"].astype(str) == "all"].copy()
    b = ref_df[ref_df["subgroup_attr"].astype(str) == "all"].copy()
    for df in (a, b):
        df["task"] = df["task"].astype(str)
        df["user_id"] = df["user_id"].astype(str)
        df["task_type"] = df["task_type"].astype(str)

    m = a[["task", "task_type", "user_id", "y_true", "y_pred", "y_proba"]].merge(
        b[["task", "user_id", "y_true", "y_pred", "y_proba"]],
        on=["task", "user_id"],
        how="inner",
        suffixes=("_repro", "_ref"),
    )
    is_bin = m["task_type"] == "binary"
    v_repro = np.where(is_bin, m["y_proba_repro"].to_numpy(np.float64), m["y_pred_repro"].to_numpy(np.float64))
    v_ref = np.where(is_bin, m["y_proba_ref"].to_numpy(np.float64), m["y_pred_ref"].to_numpy(np.float64))
    diff = np.abs(v_repro - v_ref)
    y_diff = np.abs(m["y_true_repro"].to_numpy(np.float64) - m["y_true_ref"].to_numpy(np.float64))
    finite = np.isfinite(v_repro) & np.isfinite(v_ref)
    corr = float(np.corrcoef(v_repro[finite], v_ref[finite])[0, 1]) if finite.sum() > 2 else float("nan")
    return {
        "ref_parquet": str(ref_parquet),
        "n_rows_repro": int(len(a)),
        "n_rows_ref": int(len(b)),
        "n_rows_joined": int(len(m)),
        "y_true_max_abs_diff": float(np.max(y_diff)) if len(y_diff) else float("nan"),
        "pred_max_abs_diff": float(np.max(diff)) if len(diff) else float("nan"),
        "pred_mean_abs_diff": float(np.mean(diff)) if len(diff) else float("nan"),
        "pred_median_abs_diff": float(np.median(diff)) if len(diff) else float("nan"),
        "pred_pearson_corr": corr,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Track 1 Downstream Prediction (32 tasks) on OpenMHC Full")
    ap.add_argument("--model-type", required=True, choices=["linear", "multirocket", "chronos2", "lsm2"])
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--release-dir", default=None, help="Checkpoint/release dir for chronos2 or lsm2")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "datasets" / "openmhc" / "data"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / ".local" / "openmhc-repro" / "downstream" / "test_substrates"))
    ap.add_argument("--cache-dir", default=str(REPO_ROOT / ".local" / "openmhc-repro" / "downstream" / "embeddings"))
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--torch-dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--window-hours", type=int, default=336, help="Context window hours for Chronos-2")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-days-per-user", type=int, default=None, help="Deterministic day cap per user for LSM-2")
    ap.add_argument("--n-jobs", type=int, default=4, help="n_jobs for MultiRocket")
    ap.add_argument("--reference-parquet", default=None)
    ap.add_argument("--baseline-parquet", default=None)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    extra_stats: dict = {}
    if args.model_type == "linear":
        model = FastLinearTrack1(data_dir=data_dir, cache_file=cache_dir / "linear_day_stats38.npz", seed=42)
    elif args.model_type == "multirocket":
        model = MemorySafeMultiRocket(
            data_dir=data_dir,
            cache_file=cache_dir / f"{args.model_name}_pooled.npz",
            seed=42,
            n_jobs=args.n_jobs,
        )
    elif args.model_type == "chronos2":
        if not args.release_dir:
            raise ValueError("--release-dir required for chronos2")
        model = FastChronos2Track1(
            method_name=args.model_name,
            checkpoint=Path(args.release_dir),
            data_dir=data_dir,
            cache_file=cache_dir / f"{args.model_name}_ctx{args.window_hours}.npz",
            device=args.device,
            torch_dtype=args.torch_dtype,
            window_hours=args.window_hours,
            batch_size=args.batch_size,
            seed=42,
        )
    elif args.model_type == "lsm2":
        if not args.release_dir:
            raise ValueError("--release-dir required for lsm2")
        k_tag = f"k{args.max_days_per_user}" if args.max_days_per_user is not None else "all"
        model = FastLSM2Track1(
            method_name=args.model_name,
            checkpoint=Path(args.release_dir),
            data_dir=data_dir,
            cache_file=cache_dir / f"{args.model_name}_{k_tag}.npz",
            device=args.device,
            torch_dtype=args.torch_dtype,
            batch_size=args.batch_size,
            max_days_per_user=args.max_days_per_user,
            seed=42,
        )
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    preds_dir = out_dir / "_per_task_preds"
    res = openmhc.evaluate_prediction(
        model,
        version="full",
        tasks="all",
        data_dir=str(data_dir),
        seed=42,
        predictions_dir=str(preds_dir),
        output_dir=str(out_dir),
        method_name=args.model_name,
    )

    if hasattr(model, "extraction_stats"):
        extra_stats = model.extraction_stats

    sub_df = res.per_user_pairs
    parity = None
    if args.reference_parquet and sub_df is not None:
        parity = compare_against_reference(sub_df, Path(args.reference_parquet).resolve())
        logger.info(
            "[%s] Parity vs HF ref: joined=%d, corr=%.8f, median_diff=%.3e, max_diff=%.3e",
            args.model_name,
            parity["n_rows_joined"],
            parity["pred_pearson_corr"],
            parity["pred_median_abs_diff"],
            parity["pred_max_abs_diff"],
        )

    quick_skill = None
    if args.baseline_parquet and sub_df is not None and args.model_name != "linear":
        bl_df = pd.read_parquet(Path(args.baseline_parquet).resolve())
        bl_df["method"] = "linear"
        cur_df = pd.read_parquet(out_dir / f"{args.model_name}.parquet")
        cur_df["method"] = args.model_name
        comb = pd.concat([bl_df, cur_df], ignore_index=True)
        pt = reduce_substrate_to_point(comb, baseline="linear")
        quick_skill = pt.get(args.model_name)
        logger.info("[%s] Quick point Skill Score vs linear: %s", args.model_name, quick_skill)

    meta = {
        "model_name": args.model_name,
        "model_type": args.model_type,
        "release_dir": str(Path(args.release_dir).resolve()) if args.release_dir else None,
        "device": args.device,
        "torch_dtype": args.torch_dtype,
        "window_hours": args.window_hours if args.model_type == "chronos2" else None,
        "max_days_per_user": args.max_days_per_user if args.model_type == "lsm2" else None,
        "overall_fallback_rate": float(res.overall_fallback_rate),
        "n_rows": int(len(sub_df)) if sub_df is not None else 0,
        "n_users": int(sub_df["user_id"].nunique()) if sub_df is not None else 0,
        "n_tasks": int(sub_df["task"].nunique()) if sub_df is not None else 0,
        "extraction_stats": extra_stats,
        "parity_vs_hf_ref": parity,
        "quick_point_skill_vs_linear": quick_skill,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    meta_path = out_dir / f"{args.model_name}.run.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Saved %s (%d rows, %.1fs)", out_dir / f"{args.model_name}.parquet", meta["n_rows"], meta["elapsed_sec"])


if __name__ == "__main__":
    main()
