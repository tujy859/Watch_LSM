"""Track 1 XGBoost feature engineering, training optimization, 2x2 demographics & LSM-2 fusion.

Runs strictly zero-leakage experiments on OpenMHC Full (32 tasks, 5 domains):
- All model/hyperparameter selection and early stopping happen strictly inside the
  official `train` split (5-fold stratified/quantile CV).
- Official `validation` split (622 retained-day users, untouched by `openmhc.evaluate_prediction`)
  serves as an independent development benchmark.
- Final evaluation runs through the exact official `openmhc.evaluate_prediction` engine
  on the held-out `test` split (1,762 users / 30,999 task-user rows), followed by unified
  `B = 1,000` (`seed = 42`) paired participant cluster bootstrap scoring and fairness audit.

Stages:
- Stage 0: Official 495-feature local XGBoost anchor (parity vs `hfref_xgboost`).
- Stage 1: Training strategy optimization on official 495 features (5-fold CV early
           stopping + CV bagging + task-adaptive regularization + sparse/collinear pruning).
- Stage 2: Modular V2 feature engineering ablations (`+M1`, `+M1+M2`, `+M1+M2+M3`, pruned).
- Stage 3: Symmetric 2x2 demographics alignment (no-demo vs +demo following
           `task_feature_exclusions.json`) and LSM-2 + XGBoost V2 fusion.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

import openmhc
from downstream_evaluation.config import PROBE_BY_TASK_TYPE, ClassifierConfig
from downstream_evaluation.data.loader import DataLoader as MHCDownstreamLoader
from downstream_evaluation.data.provider import TaskDataProvider, lookup_filename
from downstream_evaluation.data.splits import load_split_file
from downstream_evaluation.demo_covariates import (
    DEMO_ALIAS,
    _kept_cov_indices,
    build_demo_user_lookup_from_labels_df,
)
from downstream_evaluation.evaluation.bootstrap_skill_rank import (
    aggregate_skill_rank as ds_aggregate_skill_rank,
    align_across_methods as ds_align_across_methods,
    compute_per_draw_errors as ds_compute_per_draw_errors,
    load_bootstrap_test_users as ds_load_test_users,
    reduce_substrate_to_point as ds_reduce_point,
)
from downstream_evaluation.evaluation.metrics import get_task_type, prepare_predictions
from downstream_evaluation.models._feature_align import aligned_feature_matrix
from downstream_evaluation.models.lsm2.model import _build_transforms
from downstream_evaluation.models.registry import (
    LogRegOrdinalWrapper,
    RobustStandardScaler,
    create_model,
)
from downstream_evaluation.models.xgboost.model import (
    _build_xgb,
    load_handcrafted_features,
)
from openmhc._evaluate import _DatasetPaths
from openmhc.models.lsm2.utils import create_inherited_mask

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
_DEMO_COVARIATES = ["age", "BiologicalSex", "BMI_values"]


# ---------------------------------------------------------------------------
# Clean Demographics Lookup (preserving true NaN instead of OOD 0.0)
# ---------------------------------------------------------------------------


def build_clean_demo_lookup(data_dir: Path) -> dict[str, np.ndarray]:
    """Build `{user_id: np.array([age, BiologicalSex, BMI_values])}` keeping missing as NaN."""
    from downstream_evaluation.data.provider import age_target
    from openmhc._evaluate import _ensure_labels_env

    paths = _DatasetPaths.from_root(str(data_dir))
    _ensure_labels_env(paths.label_paths)
    lookup_path = Path(paths.root) / "processed" / lookup_filename("daily", full_history=True)
    labels_df = pd.read_parquet(lookup_path, columns=["user_id"] + _DEMO_COVARIATES)
    for c in _DEMO_COVARIATES:
        sentinel = -1.0 if np.issubdtype(labels_df[c].dtype, np.floating) else -1
        labels_df.loc[labels_df[c] == sentinel, c] = np.nan
    user_demo = labels_df.groupby("user_id")[_DEMO_COVARIATES].first()
    for uid in user_demo.index[user_demo["age"].notna()]:
        user_demo.loc[uid, "age"] = age_target(str(uid))
    return {str(uid): row.to_numpy(dtype=np.float32) for uid, row in user_demo.iterrows()}


def extract_demo_matrix(
    uids: np.ndarray,
    task_name: str,
    demo_lookup: dict[str, np.ndarray],
) -> np.ndarray:
    """Return `(len(uids), k)` demographic matrix honoring `task_feature_exclusions.json`."""
    cov_idx = _kept_cov_indices(task_name, _DEMO_COVARIATES)
    if not cov_idx:
        return np.empty((len(uids), 0), dtype=np.float32)
    out = np.full((len(uids), len(cov_idx)), np.nan, dtype=np.float32)
    for i, u in enumerate(uids):
        vec = demo_lookup.get(str(u))
        if vec is not None:
            out[i] = vec[cov_idx]
    return out


# ---------------------------------------------------------------------------
# LSM-2 Validation Embedding Completion (k<=5d, reusing existing train+test cache)
# ---------------------------------------------------------------------------


def ensure_lsm2_embeddings_with_val(
    data_dir: Path,
    base_cache: Path,
    out_cache: Path,
    release_dir: Path,
    device: str = "xpu",
    torch_dtype: str = "bfloat16",
    batch_size: int = 8,
    max_days_per_user: int = 5,
) -> dict[str, np.ndarray]:
    """Ensure `lsm2_official (k<=5d)` embeddings cover train + validation + test."""
    if out_cache.exists():
        z = np.load(out_cache, allow_pickle=True)
        uids = z["user_ids"].astype(str)
        emb = z["embeddings"].astype(np.float32)
        logger.info("Loaded LSM-2 (train+val+test) embeddings: %d users from %s", len(uids), out_cache)
        return {u: emb[i] for i, u in enumerate(uids)}

    existing: dict[str, np.ndarray] = {}
    if base_cache.exists():
        z = np.load(base_cache, allow_pickle=True)
        for u, e in zip(z["user_ids"].astype(str), z["embeddings"].astype(np.float32)):
            existing[u] = e
        logger.info("Loaded %d existing LSM-2 train+test embeddings from %s", len(existing), base_cache)

    paths = _DatasetPaths.from_root(str(data_dir))
    split_users = load_split_file(paths.splits_file)
    all_target_users = (
        {str(u) for u in split_users["train"]}
        | {str(u) for u in split_users["validation"]}
        | {str(u) for u in split_users["test"]}
    )
    lookup_path = paths.root / "processed" / lookup_filename("daily", full_history=True)
    lk = pd.read_parquet(lookup_path, columns=["user_id", "date"])
    missing_by_user: dict[str, list[str]] = defaultdict(list)
    for u, d in zip(lk["user_id"].astype(str), lk["date"].astype(str)):
        if u in all_target_users and u not in existing:
            missing_by_user[u].append(d[:10])

    if missing_by_user:
        from openmhc.models.lsm2.modules import LSM2Module

        total_days = 0
        for u in list(missing_by_user.keys()):
            ds = sorted(set(missing_by_user[u]))
            if len(ds) > max_days_per_user:
                idx = np.linspace(0, len(ds) - 1, num=max_days_per_user, dtype=int)
                ds = [ds[j] for j in idx]
            missing_by_user[u] = ds
            total_days += len(ds)

        logger.info(
            "Extracting missing LSM-2 validation embeddings: %d users, %d days (device=%s)",
            len(missing_by_user),
            total_days,
            device,
        )
        t0 = time.time()
        ckpt_file = release_dir
        if ckpt_file.is_dir():
            mf = ckpt_file / "openmhc_manifest.json"
            if mf.exists():
                ckpt_file = (ckpt_file / json.loads(mf.read_text(encoding="utf-8"))["checkpoint"]).resolve()
            else:
                ckpt_file = sorted(ckpt_file.glob("*.ckpt"))[0]

        dev = torch.device(device)
        ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
        hp = {k: v for k, v in ckpt.get("hyper_parameters", {}).items() if not str(k).startswith("_")}
        mod = LSM2Module(**hp)
        mod.load_state_dict(ckpt["state_dict"], strict=True)
        model = mod.model.to(dev).eval()
        for p in model.parameters():
            p.requires_grad = False

        patch_size = model.patch_size
        transforms = _build_transforms(paths.daily_hf.parent / "normalization_stats.json")
        amp_dtype = {"float32": None, "bfloat16": torch.bfloat16, "float16": torch.float16}[torch_dtype]
        use_autocast = amp_dtype is not None and dev.type in ("xpu", "cuda")
        loader = MHCDownstreamLoader(str(data_dir), granularity="daily", resolution="minute")

        pending_x: list[torch.Tensor] = []
        pending_u: list[str] = []
        u_sums: dict[str, np.ndarray] = {}
        u_cnts: dict[str, int] = {}

        def _enc_pruned(xb: torch.Tensor, inherited: torch.Tensor):
            B = xb.shape[0]
            x_p = model.patch_embed(torch.nan_to_num(xb, nan=0.0)) + model.pos_embed.to(
                xb.device, dtype=xb.dtype
            )
            N, D = x_p.shape[1], x_p.shape[2]
            len_keep = max(1, int((inherited == 0).sum(dim=1).max().item()))
            if len_keep >= N:
                x_kept, kept_mask = x_p, inherited
            else:
                order_key = inherited * (N + 1.0) + torch.arange(
                    N, device=xb.device, dtype=inherited.dtype
                ).unsqueeze(0)
                ids_keep = torch.argsort(order_key, dim=1)[:, :len_keep]
                x_kept = torch.gather(x_p, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
                kept_mask = torch.gather(inherited, dim=1, index=ids_keep)
            attn_mask = torch.zeros(B, 1, 1, len_keep, device=xb.device)
            attn_mask.masked_fill_(kept_mask.unsqueeze(1).unsqueeze(2).bool(), float("-inf"))
            return model.encoder(x_kept, attn_mask=attn_mask), kept_mask

        def flush() -> None:
            if not pending_x:
                return
            X_all = torch.stack(pending_x, dim=0)
            inh_all = create_inherited_mask(X_all, patch_size=patch_size)
            order = np.argsort((inh_all == 0).sum(dim=1).numpy(), kind="stable")
            for start in range(0, len(order), batch_size):
                ix = order[start : start + batch_size]
                Xb = X_all[ix].to(dev)
                inh = inh_all[ix].to(dev)
                with torch.no_grad():
                    if use_autocast:
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                            lat, m_out = _enc_pruned(Xb, inh)
                    else:
                        lat, m_out = _enc_pruned(Xb, inh)
                lat_np = lat.detach().cpu().float().numpy()
                m_np = m_out.detach().cpu().numpy()
                for j, oi in enumerate(ix):
                    obs = m_np[j] == 0
                    if obs.sum() == 0:
                        continue
                    uj = pending_u[int(oi)]
                    vec = lat_np[j, obs, :].mean(axis=0).astype(np.float64)
                    if uj in u_sums:
                        u_sums[uj] += vec
                        u_cnts[uj] += 1
                    else:
                        u_sums[uj] = vec
                        u_cnts[uj] = 1
            pending_x.clear()
            pending_u.clear()

        for uid in sorted(missing_by_user.keys()):
            day_vals, _ = loader.participant_minute(uid, missing_by_user[uid])
            for v in day_vals:
                X = torch.as_tensor(v).float()
                for tr in transforms:
                    X = tr(X)
                pending_x.append(X)
                pending_u.append(uid)
                if len(pending_x) >= max(batch_size * 16, 128):
                    flush()
        flush()
        del model
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()

        for u, s in u_sums.items():
            existing[u] = (s / u_cnts[u]).astype(np.float32)
        logger.info("Extracted %d validation LSM-2 embeddings in %.1fs", len(u_sums), time.time() - t0)

    uids = sorted(existing.keys())
    mat = np.stack([existing[u] for u in uids], axis=0).astype(np.float32)
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_cache, user_ids=np.array(uids), embeddings=mat)
    return existing


# ---------------------------------------------------------------------------
# Feature Table Assembly (Official 495 + V2 M1/M2/M3)
# ---------------------------------------------------------------------------


class FeatureBank:
    """Loads official 495 + V2 M1/M2/M3 user tables aligned on `user_id`."""

    def __init__(self, xgb_opt_dir: Path, data_dir: Path) -> None:
        off_df = load_handcrafted_features(xgb_opt_dir / "official_features")
        v2_df = pl.read_parquet(xgb_opt_dir / "v2_features" / "v2_all_user_features.parquet")

        # Drop diagnostic metadata prefixes if any leaked in
        v2_keep = [
            c for c in v2_df.columns
            if c == "user_id" or (c.startswith(("m1_", "m2_", "m3_")))
        ]
        v2_df = v2_df.select(v2_keep)

        joined = off_df.join(v2_df, on="user_id", how="full", coalesce=True)
        self.user_ids = [str(u) for u in joined["user_id"].to_list()]
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}

        self.off_cols = [c for c in off_df.columns if c != "user_id"]
        self.m1_cols = [c for c in v2_keep if c.startswith("m1_")]
        self.m2_cols = [c for c in v2_keep if c.startswith("m2_")]
        self.m3_cols = [c for c in v2_keep if c.startswith("m3_")]

        # Identify official sparse ARIMA/CC (126 cols: 68%-81% NaN) separately from stat cols
        self.off_sparse_arima_cc = [
            c for c in self.off_cols if c.startswith(("sp_arima_", "cc_lag"))
        ]
        self.off_no_arima_cc_cols = [
            c for c in self.off_cols if c not in set(self.off_sparse_arima_cc)
        ]
        self.off_day_count_cols = [
            c for c in self.off_cols if c.startswith("sp_stat_N_")
        ]
        self.off_no_arima_cc_no_n_cols = [
            c for c in self.off_no_arima_cc_cols if c not in set(self.off_day_count_cols)
        ]
        self.off_redundant_stat = [
            c for c in self.off_cols
            if c.startswith(("sp_stat_VAR_", "sp_stat_POWER_", "sp_stat_N_"))
        ]
        self.off_core_cols = [
            c for c in self.off_cols
            if c not in set(self.off_sparse_arima_cc) and c not in set(self.off_redundant_stat)
        ]

        all_cols = self.off_cols + self.m1_cols + self.m2_cols + self.m3_cols
        self.col_to_idx = {c: i for i, c in enumerate(all_cols)}
        X_raw = joined.select(all_cols).to_numpy().astype(np.float32)
        self.X_all = np.where(np.isinf(X_raw), np.nan, X_raw).astype(np.float32)
        self.demo_lookup = build_clean_demo_lookup(data_dir)
        logger.info(
            "FeatureBank ready: %d users | off=%d (no_arima_cc=%d, no_n=%d, core=%d, arima_cc=%d, sp_stat_N=%d) | M1=%d, M2=%d, M3=%d",
            len(self.user_ids),
            len(self.off_cols),
            len(self.off_no_arima_cc_cols),
            len(self.off_no_arima_cc_no_n_cols),
            len(self.off_core_cols),
            len(self.off_sparse_arima_cc),
            len(self.off_day_count_cols),
            len(self.m1_cols),
            len(self.m2_cols),
            len(self.m3_cols),
        )

    def get_columns(self, feature_set: str) -> list[str]:
        if feature_set == "none":
            return []
        if feature_set == "official_495":
            return list(self.off_cols)
        if feature_set == "official_no_arima_cc":
            return list(self.off_no_arima_cc_cols)
        if feature_set == "official_pruned":
            return list(self.off_core_cols)
        if feature_set == "v2_m1":
            return list(self.off_no_arima_cc_cols) + list(self.m1_cols)
        if feature_set == "v2_m12":
            return list(self.off_no_arima_cc_cols) + list(self.m1_cols) + list(self.m2_cols)
        if feature_set == "v2_full":
            return list(self.off_no_arima_cc_cols) + list(self.m1_cols) + list(self.m2_cols) + list(self.m3_cols)
        if feature_set == "v2_full_no_n":
            return list(self.off_no_arima_cc_no_n_cols) + list(self.m1_cols) + list(self.m2_cols) + list(self.m3_cols)
        if feature_set == "v2_plus_all_off":
            return list(self.off_cols) + list(self.m1_cols) + list(self.m2_cols) + list(self.m3_cols)
        raise ValueError(f"Unknown feature_set: {feature_set!r}")

    def matrix_for(
        self,
        user_ids: np.ndarray,
        feature_set: str,
        *,
        task_name: str,
        with_demographics: bool = False,
    ) -> np.ndarray:
        cols = self.get_columns(feature_set)
        if cols:
            c_idx = [self.col_to_idx[c] for c in cols]
            r_idx = [self.user_index[str(u)] for u in user_ids]
            X = self.X_all[np.ix_(r_idx, c_idx)]
        else:
            X = np.empty((len(user_ids), 0), dtype=np.float32)
        if with_demographics:
            D = extract_demo_matrix(user_ids, task_name, self.demo_lookup)
            if D.shape[1] > 0:
                X = np.hstack([X, D]) if X.shape[1] > 0 else D
        return X


# ---------------------------------------------------------------------------
# Stage 0 / Stage 1-3 Model Implementations (all openmhc.Method compatible)
# ---------------------------------------------------------------------------


def _make_folds(y: np.ndarray, task_type: str, n_splits: int = 5, seed: int = 42):
    """Build deterministic CV splits strictly inside the training cohort."""
    n = len(y)
    if task_type == "binary":
        pos = int(np.sum(y == 1))
        neg = n - pos
        k = min(n_splits, pos, neg)
        if k >= 2:
            return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n), y))
        return list(KFold(n_splits=min(n_splits, n), shuffle=True, random_state=seed).split(np.zeros(n)))
    if task_type == "ordinal":
        _, counts = np.unique(y, return_counts=True)
        k = min(n_splits, int(counts.min()))
        if k >= 2:
            return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n), y))
        return list(KFold(n_splits=min(n_splits, n), shuffle=True, random_state=seed).split(np.zeros(n)))
    # Regression: quantile-stratified K-fold for balanced target distribution across folds
    n_bins = min(10, max(2, n // (n_splits * 4)))
    try:
        bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
        if len(np.unique(bins)) >= 2 and np.bincount(bins).min() >= n_splits:
            return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(n), bins))
    except Exception:
        pass
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(n)))


def _score_oof(y_true: np.ndarray, y_pred: np.ndarray, task_type: str) -> float:
    if task_type == "binary":
        if len(np.unique(y_true)) < 2 or not np.all(np.isfinite(y_pred)):
            return -1e9
        return float(average_precision_score(y_true, y_pred))
    if task_type == "ordinal":
        if len(np.unique(y_pred)) < 2:
            return -1e9
        val = float(spearmanr(y_true, y_pred)[0])
        return val if math.isfinite(val) else -1e9
    if np.var(y_pred) < 1e-12:
        return -1e9
    val = float(pearsonr(y_true, y_pred)[0])
    return val if math.isfinite(val) else -1e9


def _prune_train_columns(X_tr: np.ndarray, max_nan_frac: float | None = None) -> np.ndarray:
    """Return boolean keep-mask computed strictly on X_train (drops all-NaN/constant/high-NaN)."""
    if X_tr.shape[1] == 0:
        return np.zeros(0, dtype=bool)
    nan_frac = np.isnan(X_tr).mean(axis=0)
    keep = nan_frac < 1.0
    if max_nan_frac is not None:
        keep &= nan_frac <= max_nan_frac
    # Drop zero-variance finite columns
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stds = np.nanstd(X_tr, axis=0)
    keep &= np.isfinite(stds) & (stds > 1e-12)
    if not keep.any():
        keep[0] = True
    return keep


# Task-adaptive XGBoost candidate grids (compact, regularization-focused)
_REG_CANDIDATES = [
    {"name": "d2_sreg", "max_depth": 2, "min_child_weight": 15, "colsample_bytree": 0.25, "reg_lambda": 10.0, "reg_alpha": 1.0, "subsample": 0.8},
    {"name": "d2_ureg", "max_depth": 2, "min_child_weight": 30, "colsample_bytree": 0.20, "reg_lambda": 25.0, "reg_alpha": 2.0, "subsample": 0.75},
    {"name": "d2_mreg", "max_depth": 2, "min_child_weight": 5, "colsample_bytree": 0.30, "reg_lambda": 3.0, "reg_alpha": 0.3, "subsample": 0.8},
    {"name": "d3_bal", "max_depth": 3, "min_child_weight": 10, "colsample_bytree": 0.30, "reg_lambda": 5.0, "reg_alpha": 0.5, "subsample": 0.8},
    {"name": "d4_rich", "max_depth": 4, "min_child_weight": 15, "colsample_bytree": 0.35, "reg_lambda": 5.0, "reg_alpha": 0.5, "subsample": 0.8},
]

_BIN_CANDIDATES = [
    {"name": "d2_sreg", "max_depth": 2, "min_child_weight": 10, "colsample_bytree": 0.25, "reg_lambda": 10.0, "reg_alpha": 1.0, "subsample": 0.8, "spw": "none"},
    {"name": "d2_ureg", "max_depth": 2, "min_child_weight": 20, "colsample_bytree": 0.20, "reg_lambda": 25.0, "reg_alpha": 2.0, "subsample": 0.75, "spw": "none"},
    {"name": "d2_mreg", "max_depth": 2, "min_child_weight": 3, "colsample_bytree": 0.30, "reg_lambda": 3.0, "reg_alpha": 0.2, "subsample": 0.8, "spw": "none"},
    {"name": "d3_bal", "max_depth": 3, "min_child_weight": 10, "colsample_bytree": 0.30, "reg_lambda": 5.0, "reg_alpha": 0.5, "subsample": 0.8, "spw": "none"},
    {"name": "d4_rich", "max_depth": 4, "min_child_weight": 10, "colsample_bytree": 0.35, "reg_lambda": 5.0, "reg_alpha": 0.5, "subsample": 0.8, "spw": "none"},
    {"name": "d2_sreg_sqrtw", "max_depth": 2, "min_child_weight": 10, "colsample_bytree": 0.25, "reg_lambda": 10.0, "reg_alpha": 1.0, "subsample": 0.8, "spw": "sqrt"},
]

_ORD_CANDIDATES = [
    # Balanced class weights (symmetric with upstream LogRegOrdinalWrapper class_weight="balanced")
    {"name": "d2_sreg_bal", "max_depth": 2, "min_child_weight": 15, "colsample_bytree": 0.25, "reg_lambda": 10.0, "reg_alpha": 1.0, "subsample": 0.8, "balanced": True},
    {"name": "d2_ureg_bal", "max_depth": 2, "min_child_weight": 30, "colsample_bytree": 0.20, "reg_lambda": 25.0, "reg_alpha": 2.0, "subsample": 0.75, "balanced": True},
    {"name": "d2_mreg_bal", "max_depth": 2, "min_child_weight": 5, "colsample_bytree": 0.30, "reg_lambda": 3.0, "reg_alpha": 0.3, "subsample": 0.8, "balanced": True},
    {"name": "d3_bal_bal", "max_depth": 3, "min_child_weight": 15, "colsample_bytree": 0.30, "reg_lambda": 8.0, "reg_alpha": 0.5, "subsample": 0.8, "balanced": True},
    # Unbalanced (for strong-signal tasks like BMI_categories where argmax naturally spans all classes)
    {"name": "d2_sreg_unb", "max_depth": 2, "min_child_weight": 15, "colsample_bytree": 0.25, "reg_lambda": 10.0, "reg_alpha": 1.0, "subsample": 0.8, "balanced": False},
    {"name": "d3_bal_unb", "max_depth": 3, "min_child_weight": 15, "colsample_bytree": 0.30, "reg_lambda": 8.0, "reg_alpha": 0.5, "subsample": 0.8, "balanced": False},
]


class OfficialReplicaXGBMethod:
    """Exact replica of upstream fixed-parameter XGBoost (Stage 0 anchor + demo toggle)."""

    input_granularity = "daily"
    needs_segments = False

    def __init__(
        self,
        *,
        name: str,
        bank: FeatureBank,
        feature_set: str = "official_495",
        with_demographics: bool = False,
        seed: int = 42,
    ) -> None:
        self.name = name
        self._bank = bank
        self._feature_set = feature_set
        self._with_demo = with_demographics
        self.seed = seed
        self._ctx = None
        self._clf = None
        self._ttype = None

    def set_context(self, ctx) -> None:
        self._ctx = ctx

    def fit(self, data, labels, task_type) -> None:
        self._ttype = task_type
        X = self._bank.matrix_for(
            self._ctx.user_ids, self._feature_set, task_name=self._ctx.task, with_demographics=self._with_demo
        )
        y = labels.astype(int) if task_type in ("binary", "multiclass", "ordinal") else labels
        self._clf = _build_xgb(task_type, self.seed)
        self._clf.fit(X, y)

    def predict(self, data) -> np.ndarray:
        X = self._bank.matrix_for(
            self._ctx.user_ids, self._feature_set, task_name=self._ctx.task, with_demographics=self._with_demo
        )
        if self._ttype == "binary":
            return self._clf.predict_proba(X)[:, 1]
        return self._clf.predict(X)


class TunedCVXGBMethod:
    """5-fold CV early-stopped, regularized, bagged XGBoost (official ordinal argmax contract)."""

    input_granularity = "daily"
    needs_segments = False

    def __init__(
        self,
        *,
        name: str,
        bank: FeatureBank,
        feature_set: str,
        with_demographics: bool = False,
        max_nan_frac: float | None = None,
        lsm2_embeddings: dict[str, np.ndarray] | None = None,
        lsm2_pca_dim: int | None = 50,
        add_dense_colsample: bool = False,
        n_splits: int = 5,
        seed: int = 42,
    ) -> None:
        self.name = name
        self._bank = bank
        self._feature_set = feature_set
        self._with_demo = with_demographics
        self._max_nan_frac = max_nan_frac
        self._lsm2 = lsm2_embeddings
        self._lsm2_pca_dim = lsm2_pca_dim
        self._add_dense_colsample = add_dense_colsample
        self._n_splits = n_splits
        self.seed = seed
        self._ctx = None
        self._ttype: str | None = None
        self._keep_mask: np.ndarray | None = None
        self._models: list = []
        self._lsm2_pcas: list = []
        self._levels: np.ndarray | None = None
        self.task_diagnostics: dict[str, dict] = {}
        self.last_oof_pred: np.ndarray | None = None

    def set_context(self, ctx) -> None:
        self._ctx = ctx

    def _raw_features(self, user_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        X_tab = self._bank.matrix_for(
            user_ids, self._feature_set, task_name=self._ctx.task, with_demographics=self._with_demo
        )
        X_lsm = None
        if self._lsm2 is not None:
            X_lsm = aligned_feature_matrix(self.name, user_ids, self._lsm2, "lsm2 cache").astype(np.float32)
        return X_tab, X_lsm

    def _fit_lsm_transform(self, X_lsm_tr: np.ndarray, X_lsm_va: np.ndarray):
        if self._lsm2_pca_dim is None:
            return "raw", X_lsm_tr.astype(np.float32), X_lsm_va.astype(np.float32)
        scaler = RobustStandardScaler(clip_value=10.0)
        Z_tr = scaler.fit_transform(X_lsm_tr)
        Z_va = scaler.transform(X_lsm_va)
        k = min(self._lsm2_pca_dim, Z_tr.shape[0], Z_tr.shape[1])
        pca = PCA(n_components=k, random_state=self.seed)
        return (scaler, pca), pca.fit_transform(Z_tr).astype(np.float32), pca.transform(Z_va).astype(np.float32)

    @staticmethod
    def _apply_lsm_transform(pair, X_lsm: np.ndarray) -> np.ndarray:
        if pair == "raw":
            return X_lsm.astype(np.float32)
        scaler, pca = pair
        return pca.transform(scaler.transform(X_lsm)).astype(np.float32)

    @staticmethod
    def _combine_features(X_tab: np.ndarray, Z_lsm: np.ndarray | None) -> np.ndarray:
        if Z_lsm is None:
            return X_tab
        if X_tab.shape[1] == 0:
            return Z_lsm
        return np.hstack([X_tab, Z_lsm])

    def _get_candidates(self, task_type: str) -> list[dict]:
        if task_type == "regression":
            cands = list(_REG_CANDIDATES)
            if self._add_dense_colsample:
                cands.extend([
                    {"name": "d2_sreg_c08", "max_depth": 2, "min_child_weight": 15, "colsample_bytree": 0.80, "reg_lambda": 10.0, "reg_alpha": 1.0, "subsample": 0.8},
                    {"name": "d3_bal_c08", "max_depth": 3, "min_child_weight": 10, "colsample_bytree": 0.80, "reg_lambda": 5.0, "reg_alpha": 0.5, "subsample": 0.8},
                ])
            return cands
        if task_type == "binary":
            cands = list(_BIN_CANDIDATES)
            if self._add_dense_colsample:
                cands.extend([
                    {"name": "d2_sreg_c08", "max_depth": 2, "min_child_weight": 10, "colsample_bytree": 0.80, "reg_lambda": 10.0, "reg_alpha": 1.0, "subsample": 0.8, "spw": "none"},
                    {"name": "d3_bal_c08", "max_depth": 3, "min_child_weight": 10, "colsample_bytree": 0.80, "reg_lambda": 5.0, "reg_alpha": 0.5, "subsample": 0.8, "spw": "none"},
                ])
            return cands
        cands = list(_ORD_CANDIDATES)
        if self._add_dense_colsample:
            cands.extend([
                {"name": "d2_sreg_bal_c08", "max_depth": 2, "min_child_weight": 15, "colsample_bytree": 0.80, "reg_lambda": 10.0, "reg_alpha": 1.0, "subsample": 0.8, "balanced": True},
                {"name": "d3_bal_unb_c08", "max_depth": 3, "min_child_weight": 15, "colsample_bytree": 0.80, "reg_lambda": 8.0, "reg_alpha": 0.5, "subsample": 0.8, "balanced": False},
            ])
        return cands

    def fit(self, data, labels, task_type) -> None:
        self._ttype = task_type
        X_tab_full, X_lsm_full = self._raw_features(self._ctx.user_ids)
        self._keep_mask = _prune_train_columns(X_tab_full, max_nan_frac=self._max_nan_frac)
        X_tab = X_tab_full[:, self._keep_mask] if X_tab_full.shape[1] > 0 else X_tab_full
        y = labels.astype(int) if task_type in ("binary", "multiclass", "ordinal") else labels.astype(np.float32)
        folds = _make_folds(y, task_type, n_splits=self._n_splits, seed=self.seed)

        # Precompute per-fold LSM-2 PCA strictly on each fold's training split (zero leakage!)
        fold_data = []
        for tr_i, va_i in folds:
            if X_lsm_full is not None:
                tfm, Z_tr, Z_va = self._fit_lsm_transform(X_lsm_full[tr_i], X_lsm_full[va_i])
                X_tr = self._combine_features(X_tab[tr_i], Z_tr)
                X_va = self._combine_features(X_tab[va_i], Z_va)
            else:
                tfm = None
                X_tr = X_tab[tr_i]
                X_va = X_tab[va_i]
            fold_data.append((tr_i, va_i, X_tr, X_va, tfm))

        best_score = -1e18
        best_pack = None
        best_oof = None
        best_cfg_name = ""
        best_avg_trees = 0.0
        cands = self._get_candidates(task_type)

        if task_type == "regression":
            def _fit_reg(args_t):
                c_idx, f_idx = args_t
                cand = cands[c_idx]
                tr_i, va_i, X_tr, X_va, tfm = fold_data[f_idx]
                clf = XGBRegressor(
                    n_estimators=800,
                    learning_rate=0.05,
                    max_depth=cand["max_depth"],
                    min_child_weight=cand["min_child_weight"],
                    subsample=cand["subsample"],
                    colsample_bytree=cand["colsample_bytree"],
                    reg_lambda=cand["reg_lambda"],
                    reg_alpha=cand["reg_alpha"],
                    objective="reg:squarederror",
                    eval_metric="rmse",
                    early_stopping_rounds=35,
                    max_bin=128,
                    tree_method="hist",
                    n_jobs=1,
                    random_state=self.seed + f_idx,
                )
                clf.fit(X_tr, y[tr_i], eval_set=[(X_va, y[va_i])], verbose=False)
                pred_va = clf.predict(X_va)
                nt = int(getattr(clf, "best_iteration", 0) or 0) + 1
                return c_idx, f_idx, clf, pred_va, nt

            jobs = [(ci, fi) for ci in range(len(cands)) for fi in range(len(fold_data))]
            res_map: dict[tuple[int, int], tuple] = {}
            with ThreadPoolExecutor(max_workers=12) as ex:
                for ci, fi, clf, pred_va, nt in ex.map(_fit_reg, jobs):
                    res_map[(ci, fi)] = (clf, pred_va, nt)

            for ci, cand in enumerate(cands):
                oof = np.zeros(len(y), dtype=np.float64)
                models, tfms, n_trees = [], [], []
                for fi, (_, va_i, _, _, tfm) in enumerate(fold_data):
                    clf, pred_va, nt = res_map[(ci, fi)]
                    oof[va_i] = pred_va
                    models.append(clf)
                    tfms.append(tfm)
                    n_trees.append(nt)
                sc = _score_oof(y, oof, task_type)
                if sc > best_score:
                    best_score = sc
                    best_pack = (models, tfms)
                    best_oof = oof
                    best_cfg_name = cand["name"]
                    best_avg_trees = float(np.mean(n_trees))

        elif task_type == "binary":
            pos_tot = max(int(np.sum(y == 1)), 1)
            neg_tot = max(len(y) - pos_tot, 1)
            sqrt_w = float(min(5.0, math.sqrt(neg_tot / pos_tot)))

            def _fit_bin(args_t):
                c_idx, f_idx = args_t
                cand = cands[c_idx]
                tr_i, va_i, X_tr, X_va, tfm = fold_data[f_idx]
                if len(np.unique(y[tr_i])) < 2:
                    return c_idx, f_idx, None, np.full(len(va_i), float(y[tr_i].mean())), 0
                spw = sqrt_w if cand["spw"] == "sqrt" else 1.0
                clf = XGBClassifier(
                    n_estimators=800,
                    learning_rate=0.05,
                    max_depth=cand["max_depth"],
                    min_child_weight=cand["min_child_weight"],
                    subsample=cand["subsample"],
                    colsample_bytree=cand["colsample_bytree"],
                    reg_lambda=cand["reg_lambda"],
                    reg_alpha=cand["reg_alpha"],
                    scale_pos_weight=spw,
                    eval_metric="logloss",
                    early_stopping_rounds=35,
                    max_bin=128,
                    tree_method="hist",
                    n_jobs=1,
                    random_state=self.seed + f_idx,
                )
                if len(np.unique(y[va_i])) >= 2:
                    clf.fit(X_tr, y[tr_i], eval_set=[(X_va, y[va_i])], verbose=False)
                else:
                    clf.set_params(n_estimators=80, early_stopping_rounds=None)
                    clf.fit(X_tr, y[tr_i], verbose=False)
                pred_va = clf.predict_proba(X_va)[:, 1]
                bi = getattr(clf, "best_iteration", None)
                nt = (int(bi) + 1) if bi is not None else 80
                return c_idx, f_idx, clf, pred_va, nt

            jobs = [(ci, fi) for ci in range(len(cands)) for fi in range(len(fold_data))]
            res_map = {}
            with ThreadPoolExecutor(max_workers=12) as ex:
                for ci, fi, clf, pred_va, nt in ex.map(_fit_bin, jobs):
                    res_map[(ci, fi)] = (clf, pred_va, nt)

            for ci, cand in enumerate(cands):
                oof = np.zeros(len(y), dtype=np.float64)
                models, tfms, n_trees = [], [], []
                for fi, (_, va_i, _, _, tfm) in enumerate(fold_data):
                    clf, pred_va, nt = res_map[(ci, fi)]
                    oof[va_i] = pred_va
                    if clf is not None:
                        models.append(clf)
                        tfms.append(tfm)
                        n_trees.append(nt)
                sc = _score_oof(y, oof, task_type)
                if sc > best_score:
                    best_score = sc
                    best_pack = (models, tfms)
                    best_oof = oof
                    best_cfg_name = cand["name"]
                    best_avg_trees = float(np.mean(n_trees)) if n_trees else 0.0

        elif task_type == "ordinal":
            levels = np.sort(np.unique(y))
            self._levels = levels
            n_thresh = len(levels) - 1

            def _fit_ord(args_t):
                c_idx, f_idx, k_i = args_t
                cand = cands[c_idx]
                tr_i, va_i, X_tr, X_va, tfm = fold_data[f_idx]
                by_tr = (y[tr_i] > levels[k_i]).astype(int)
                by_va = (y[va_i] > levels[k_i]).astype(int)
                if len(np.unique(by_tr)) < 2:
                    const_p = float(by_tr.mean())
                    return c_idx, f_idx, k_i, const_p, np.full(len(va_i), const_p), 0
                if cand.get("balanced", True):
                    pos_k = max(int(by_tr.sum()), 1)
                    neg_k = max(len(by_tr) - pos_k, 1)
                    spw_k = neg_k / pos_k
                    sw_tr = np.where(by_tr == 1, spw_k, 1.0)
                    sw_va = np.where(by_va == 1, spw_k, 1.0)
                else:
                    sw_tr, sw_va = None, None
                clf = XGBClassifier(
                    n_estimators=800,
                    learning_rate=0.05,
                    max_depth=cand["max_depth"],
                    min_child_weight=cand["min_child_weight"],
                    subsample=cand["subsample"],
                    colsample_bytree=cand["colsample_bytree"],
                    reg_lambda=cand["reg_lambda"],
                    reg_alpha=cand["reg_alpha"],
                    objective="binary:logistic",
                    eval_metric="logloss",
                    early_stopping_rounds=35,
                    max_bin=128,
                    tree_method="hist",
                    n_jobs=1,
                    random_state=self.seed + f_idx * 31 + k_i,
                )
                if len(np.unique(by_va)) >= 2:
                    clf.fit(
                        X_tr,
                        by_tr,
                        sample_weight=sw_tr,
                        eval_set=[(X_va, by_va)],
                        sample_weight_eval_set=([sw_va] if sw_va is not None else None),
                        verbose=False,
                    )
                else:
                    clf.set_params(n_estimators=80, early_stopping_rounds=None)
                    clf.fit(X_tr, by_tr, sample_weight=sw_tr, verbose=False)
                pred_va = clf.predict_proba(X_va)[:, 1]
                bi = getattr(clf, "best_iteration", None)
                nt = (int(bi) + 1) if bi is not None else 80
                return c_idx, f_idx, k_i, clf, pred_va, nt

            jobs = [
                (ci, fi, ki)
                for ci in range(len(cands))
                for fi in range(len(fold_data))
                for ki in range(n_thresh)
            ]
            ord_map: dict[tuple[int, int, int], tuple] = {}
            with ThreadPoolExecutor(max_workers=12) as ex:
                for ci, fi, ki, clf, pred_va, nt in ex.map(_fit_ord, jobs):
                    ord_map[(ci, fi, ki)] = (clf, pred_va, nt)

            for ci, cand in enumerate(cands):
                oof_thresh = np.zeros((len(y), n_thresh), dtype=np.float64)
                models_by_fold, tfms, n_trees = [], [], []
                for fi, (_, va_i, _, _, tfm) in enumerate(fold_data):
                    th_clfs = []
                    for ki in range(n_thresh):
                        clf, pred_va, nt = ord_map[(ci, fi, ki)]
                        oof_thresh[va_i, ki] = pred_va
                        th_clfs.append(clf)
                        if nt > 0:
                            n_trees.append(nt)
                    models_by_fold.append(th_clfs)
                    tfms.append(tfm)
                probs = np.zeros((len(y), len(levels)), dtype=np.float64)
                probs[:, 0] = 1.0 - oof_thresh[:, 0]
                for k_i in range(1, n_thresh):
                    probs[:, k_i] = oof_thresh[:, k_i - 1] - oof_thresh[:, k_i]
                probs[:, -1] = oof_thresh[:, -1]
                oof_cls = probs.argmax(axis=1).astype(int)
                sc = _score_oof(y, oof_cls, task_type)
                if sc > best_score:
                    best_score = sc
                    best_pack = (models_by_fold, tfms)
                    best_oof = oof_cls
                    best_cfg_name = cand["name"]
                    best_avg_trees = float(np.mean(n_trees)) if n_trees else 0.0
        else:
            raise ValueError(f"Unsupported task_type: {task_type}")

        self._models, self._lsm2_pcas = best_pack
        self.last_oof_pred = best_oof
        lsm_dim = (
            (int(X_lsm_full.shape[1]) if self._lsm2_pca_dim is None else min(self._lsm2_pca_dim, int(X_lsm_full.shape[1])))
            if X_lsm_full is not None
            else 0
        )
        self.task_diagnostics[str(self._ctx.task)] = {
            "task_type": task_type,
            "n_train": int(len(y)),
            "n_features_kept": int(self._keep_mask.sum()) + lsm_dim,
            "selected_cfg": best_cfg_name,
            "oof_metric": round(float(best_score), 5),
            "avg_best_trees": round(best_avg_trees, 1),
        }

    def predict(self, data) -> np.ndarray:
        X_tab_full, X_lsm_full = self._raw_features(self._ctx.user_ids)
        X_tab = X_tab_full[:, self._keep_mask] if X_tab_full.shape[1] > 0 else X_tab_full
        n = len(X_tab)

        if self._ttype == "regression":
            preds = np.zeros(n, dtype=np.float64)
            for clf, tfm in zip(self._models, self._lsm2_pcas):
                Z = self._apply_lsm_transform(tfm, X_lsm_full) if tfm is not None else None
                X = self._combine_features(X_tab, Z)
                preds += clf.predict(X)
            return preds / len(self._models)

        if self._ttype == "binary":
            preds = np.zeros(n, dtype=np.float64)
            for clf, tfm in zip(self._models, self._lsm2_pcas):
                Z = self._apply_lsm_transform(tfm, X_lsm_full) if tfm is not None else None
                X = self._combine_features(X_tab, Z)
                preds += clf.predict_proba(X)[:, 1]
            return preds / len(self._models)

        # Ordinal: average K-1 threshold probabilities across folds -> official argmax
        n_levels = len(self._levels)
        n_thresh = n_levels - 1
        thresh_avg = np.zeros((n, n_thresh), dtype=np.float64)
        for th_clfs, tfm in zip(self._models, self._lsm2_pcas):
            Z = self._apply_lsm_transform(tfm, X_lsm_full) if tfm is not None else None
            X = self._combine_features(X_tab, Z)
            for k_i, clf in enumerate(th_clfs):
                if isinstance(clf, float):
                    thresh_avg[:, k_i] += clf
                else:
                    thresh_avg[:, k_i] += clf.predict_proba(X)[:, 1]
        thresh_avg /= len(self._models)
        probs = np.zeros((n, n_levels), dtype=np.float64)
        probs[:, 0] = 1.0 - thresh_avg[:, 0]
        for k_i in range(1, n_thresh):
            probs[:, k_i] = thresh_avg[:, k_i - 1] - thresh_avg[:, k_i]
        probs[:, -1] = thresh_avg[:, -1]
        return probs.argmax(axis=1).astype(int)


class LSM2ProbeMethod:
    """Official LSM-2 linear probe, optionally aligned with clean demographics (+demo)."""

    input_granularity = "daily"
    needs_segments = False

    def __init__(
        self,
        *,
        name: str,
        lsm2_embeddings: dict[str, np.ndarray],
        demo_lookup: dict[str, np.ndarray],
        with_demographics: bool = False,
        seed: int = 42,
    ) -> None:
        self.name = name
        self._lsm2 = lsm2_embeddings
        self._demo = demo_lookup
        self._with_demo = with_demographics
        self.seed = seed
        self._ctx = None
        self._ttype = None
        self._emb_scaler = None
        self._emb_pca = None
        self._demo_medians = None
        self._probe = None

    def set_context(self, ctx) -> None:
        self._ctx = ctx

    def _fit_demo_transform(self, D_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if D_tr.shape[1] == 0:
            return np.empty(0, dtype=np.float32), D_tr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            meds = np.nanmedian(D_tr, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0).astype(np.float32)
        miss = np.isnan(D_tr).astype(np.float32)
        filled = np.where(np.isnan(D_tr), meds, D_tr).astype(np.float32)
        return meds, np.hstack([filled, miss])

    @staticmethod
    def _apply_demo_transform(meds: np.ndarray, D: np.ndarray) -> np.ndarray:
        if D.shape[1] == 0:
            return D
        miss = np.isnan(D).astype(np.float32)
        filled = np.where(np.isnan(D), meds, D).astype(np.float32)
        return np.hstack([filled, miss])

    def fit(self, data, labels, task_type) -> None:
        self._ttype = task_type
        X_emb = aligned_feature_matrix(self.name, self._ctx.user_ids, self._lsm2, "lsm2 cache").astype(np.float32)
        y = labels.astype(int) if task_type in ("binary", "multiclass", "ordinal") else labels

        D_tr = extract_demo_matrix(self._ctx.user_ids, self._ctx.task, self._demo)
        if not self._with_demo or D_tr.shape[1] == 0:
            self._used_demo_in_fit = False
            self._probe = openmhc.LinearProbe(task_type, seed=self.seed).fit(X_emb, y)
            return

        # Append clean demographics AFTER unscaled PCA-50 (matching openmhc.LinearProbe)
        self._used_demo_in_fit = True
        k = min(50, X_emb.shape[0], X_emb.shape[1])
        self._emb_pca = PCA(n_components=k, random_state=self.seed)
        Z_pca = self._emb_pca.fit_transform(X_emb)

        self._demo_medians, D_feat = self._fit_demo_transform(D_tr)
        X_comb = np.hstack([Z_pca, D_feat])

        cfg = ClassifierConfig(
            type=PROBE_BY_TASK_TYPE[task_type], use_scaler=True, pca_n_components=None
        )
        self._probe = create_model(cfg, random_state=self.seed, task_type=task_type)
        self._probe.fit(X_comb, y)

    def predict(self, data) -> np.ndarray:
        X_emb = aligned_feature_matrix(self.name, self._ctx.user_ids, self._lsm2, "lsm2 cache").astype(np.float32)
        if not self._used_demo_in_fit:
            return self._probe.predict(X_emb)
        Z_pca = self._emb_pca.transform(X_emb)
        D_te = extract_demo_matrix(self._ctx.user_ids, self._ctx.task, self._demo)
        D_feat = self._apply_demo_transform(self._demo_medians, D_te)
        X_comb = np.hstack([Z_pca, D_feat])
        if self._ttype == "binary":
            return self._probe.predict_proba(X_comb)[:, 1]
        return self._probe.predict(X_comb)


class LinearNoDemoMethod:
    """Exact replica of Track 1 Linear baseline WITHOUT demographics (pure 38-d wearable reference)."""

    name = "linear_nodemo"
    input_granularity = "daily"
    needs_segments = False

    def __init__(self, data_dir: Path, cache_file: Path, seed: int = 42) -> None:
        self._data_dir = data_dir
        self._cache_file = cache_file
        self.seed = seed
        self._ctx = None
        self._clf = None
        self._ttype = None
        self._day_feats = None
        self._row_by_key = None

    def set_context(self, ctx) -> None:
        self._ctx = ctx

    def _ensure_ready(self) -> None:
        if self._day_feats is not None:
            return
        import datasets as hf_ds

        paths = _DatasetPaths.from_root(str(self._data_dir))
        ds = hf_ds.load_from_disk(str(paths.daily_hourly_hf))
        if isinstance(ds, hf_ds.DatasetDict):
            ds = hf_ds.concatenate_datasets(list(ds.values()))
        users = [str(u) for u in ds["user_id"]]
        dates = [str(d)[:10] for d in ds["date"]]
        self._row_by_key = {(u, d): i for i, (u, d) in enumerate(zip(users, dates))}
        z = np.load(self._cache_file)
        self._day_feats = z["day_feats"].astype(np.float32)

    def _features(self) -> np.ndarray:
        self._ensure_ready()
        out = np.zeros((len(self._ctx.user_ids), 38), dtype=np.float32)
        for i, (uid, dates) in enumerate(zip(self._ctx.user_ids, self._ctx.dates)):
            u = str(uid)
            rows = sorted(
                self._row_by_key[(u, k)]
                for d in dates
                if (u, k := str(d)[:10]) in self._row_by_key
            )
            out[i] = np.mean(self._day_feats[rows], axis=0) if rows else np.nan
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, data, labels, task_type) -> None:
        self._ttype = task_type
        X = self._features()
        y = labels.astype(int) if task_type in ("binary", "multiclass", "ordinal") else labels
        cfg = ClassifierConfig(
            type=PROBE_BY_TASK_TYPE[task_type], use_scaler=True, pca_n_components=None
        )
        self._clf = create_model(cfg, random_state=self.seed, task_type=task_type)
        self._clf.fit(X, y)

    def predict(self, data) -> np.ndarray:
        X = self._features()
        if self._ttype == "binary":
            return self._clf.predict_proba(X)[:, 1]
        return self._clf.predict(X)


class LateFusionLSM2XGBMethod:
    """Zero-leakage OOF-weighted late fusion of LSM-2 linear probe + TunedCVXGBMethod.

    Selects blend weight `w in {0.0, 0.1, ..., 1.0}` strictly by 5-fold OOF metric
    inside `train` (never touching validation or test). For ordinal tasks, blends the
    K-1 threshold probabilities before applying official argmax decoding.
    """

    input_granularity = "daily"
    needs_segments = False

    def __init__(
        self,
        *,
        name: str,
        bank: FeatureBank,
        feature_set: str,
        lsm2_embeddings: dict[str, np.ndarray],
        with_demographics: bool = False,
        max_nan_frac: float | None = None,
        seed: int = 42,
    ) -> None:
        self.name = name
        self._bank = bank
        self._feature_set = feature_set
        self._lsm2 = lsm2_embeddings
        self._with_demo = with_demographics
        self._max_nan_frac = max_nan_frac
        self.seed = seed
        self._ctx = None
        self._ttype = None
        self._xgb = None
        self._lsm = None
        self._w_xgb = 0.5
        self._lsm_scale = (0.0, 1.0)
        self._xgb_scale = (0.0, 1.0)
        self.task_weights: dict[str, dict] = {}

    def set_context(self, ctx) -> None:
        self._ctx = ctx

    def _fit_predict_lsm_oof(self, user_ids: np.ndarray, y: np.ndarray, task_type: str, folds):
        """Get 5-fold OOF predictions (or K-1 threshold probs for ordinal) from LSM-2 probe."""
        X_emb = aligned_feature_matrix(self.name, user_ids, self._lsm2, "lsm2 cache").astype(np.float32)
        D_all = extract_demo_matrix(user_ids, self._ctx.task, self._bank.demo_lookup) if self._with_demo else np.empty((len(y), 0), dtype=np.float32)

        if task_type == "ordinal":
            levels = np.sort(np.unique(y))
            oof = np.zeros((len(y), len(levels) - 1), dtype=np.float64)
        else:
            oof = np.zeros(len(y), dtype=np.float64)

        for tr_i, va_i in folds:
            m = LSM2ProbeMethod(
                name="_tmp_lsm",
                lsm2_embeddings=self._lsm2,
                demo_lookup=self._bank.demo_lookup,
                with_demographics=self._with_demo,
                seed=self.seed,
            )
            from openmhc._protocols import EvalContext

            m.set_context(EvalContext(task=self._ctx.task, split="train", user_ids=user_ids[tr_i], dates=None, data_dir=None))
            m.fit(None, y[tr_i], task_type)
            m.set_context(EvalContext(task=self._ctx.task, split="val", user_ids=user_ids[va_i], dates=None, data_dir=None))
            if task_type == "ordinal":
                X_v = X_emb[va_i]
                if not m._used_demo_in_fit:
                    pipe = m._probe._clf
                    clf = pipe.steps[-1][1]
                    Xt = X_v
                    for _, step in pipe.steps[:-1]:
                        Xt = step.transform(Xt)
                    th_p = np.column_stack([c.predict_proba(Xt)[:, 1] for c in clf.clfs])
                else:
                    Z_v = m._emb_pca.transform(X_v)
                    Df = m._apply_demo_transform(m._demo_medians, D_all[va_i])
                    Xc = np.hstack([Z_v, Df])
                    pipe = m._probe
                    clf = pipe.steps[-1][1]
                    Xt = Xc
                    for _, step in pipe.steps[:-1]:
                        Xt = step.transform(Xt)
                    th_p = np.column_stack([c.predict_proba(Xt)[:, 1] for c in clf.clfs])
                oof[va_i] = th_p
            else:
                oof[va_i] = m.predict(None)
        return oof

    def _lsm_predict_raw(self, user_ids: np.ndarray):
        from openmhc._protocols import EvalContext

        self._lsm.set_context(EvalContext(task=self._ctx.task, split="test", user_ids=user_ids, dates=None, data_dir=None))
        if self._ttype != "ordinal":
            return self._lsm.predict(None)
        X_v = aligned_feature_matrix(self.name, user_ids, self._lsm2, "lsm2 cache").astype(np.float32)
        if not self._lsm._used_demo_in_fit:
            pipe = self._lsm._probe._clf
            clf = pipe.steps[-1][1]
            Xt = X_v
            for _, step in pipe.steps[:-1]:
                Xt = step.transform(Xt)
            return np.column_stack([c.predict_proba(Xt)[:, 1] for c in clf.clfs])
        Z_v = self._lsm._emb_pca.transform(X_v)
        D_v = extract_demo_matrix(user_ids, self._ctx.task, self._bank.demo_lookup)
        Df = self._lsm._apply_demo_transform(self._lsm._demo_medians, D_v)
        Xc = np.hstack([Z_v, Df])
        pipe = self._lsm._probe
        clf = pipe.steps[-1][1]
        Xt = Xc
        for _, step in pipe.steps[:-1]:
            Xt = step.transform(Xt)
        return np.column_stack([c.predict_proba(Xt)[:, 1] for c in clf.clfs])

    def fit(self, data, labels, task_type) -> None:
        self._ttype = task_type
        y = labels.astype(int) if task_type in ("binary", "multiclass", "ordinal") else labels.astype(np.float32)
        folds = _make_folds(y, task_type, n_splits=5, seed=self.seed)

        # 1. Fit full TunedCVXGBMethod (captures OOF on exact same folds!)
        self._xgb = TunedCVXGBMethod(
            name=f"{self.name}_xgb",
            bank=self._bank,
            feature_set=self._feature_set,
            with_demographics=self._with_demo,
            max_nan_frac=self._max_nan_frac,
            n_splits=5,
            seed=self.seed,
        )
        self._xgb.set_context(self._ctx)
        self._xgb.fit(None, labels, task_type)

        # 2. Fit full LSM-2 probe + get LSM-2 OOF on exact same folds
        self._lsm = LSM2ProbeMethod(
            name=f"{self.name}_lsm",
            lsm2_embeddings=self._lsm2,
            demo_lookup=self._bank.demo_lookup,
            with_demographics=self._with_demo,
            seed=self.seed,
        )
        self._lsm.set_context(self._ctx)
        self._lsm.fit(None, labels, task_type)
        lsm_oof = self._fit_predict_lsm_oof(self._ctx.user_ids, y, task_type, folds)

        # 3. Get XGB OOF (for ordinal, reconstruct threshold probs via fold models)
        if task_type == "ordinal":
            levels = self._xgb._levels
            n_th = len(levels) - 1
            xgb_oof = np.zeros((len(y), n_th), dtype=np.float64)
            X_tab = self._bank.matrix_for(
                self._ctx.user_ids, self._feature_set, task_name=self._ctx.task, with_demographics=self._with_demo
            )[:, self._xgb._keep_mask]
            for f_idx, (_, va_i) in enumerate(folds):
                for k_i, clf in enumerate(self._xgb._models[f_idx]):
                    xgb_oof[va_i, k_i] = clf if isinstance(clf, float) else clf.predict_proba(X_tab[va_i])[:, 1]
            best_w, best_sc = 0.5, -1e18
            for w in np.linspace(0.0, 1.0, 11):
                th = w * xgb_oof + (1.0 - w) * lsm_oof
                probs = np.zeros((len(y), len(levels)), dtype=np.float64)
                probs[:, 0] = 1.0 - th[:, 0]
                for k_i in range(1, n_th):
                    probs[:, k_i] = th[:, k_i - 1] - th[:, k_i]
                probs[:, -1] = th[:, -1]
                sc = _score_oof(y, probs.argmax(axis=1).astype(int), task_type)
                if sc > best_sc:
                    best_sc, best_w = sc, float(w)
            self._w_xgb = best_w
        else:
            xgb_oof = self._xgb.last_oof_pred
            if task_type == "regression":
                self._lsm_scale = (float(np.mean(lsm_oof)), float(np.std(lsm_oof) + 1e-8))
                self._xgb_scale = (float(np.mean(xgb_oof)), float(np.std(xgb_oof) + 1e-8))
                l_z = (lsm_oof - self._lsm_scale[0]) / self._lsm_scale[1]
                x_z = (xgb_oof - self._xgb_scale[0]) / self._xgb_scale[1]
            else:
                l_z, x_z = lsm_oof, xgb_oof
            best_w, best_sc = 0.5, -1e18
            for w in np.linspace(0.0, 1.0, 11):
                blend = w * x_z + (1.0 - w) * l_z
                sc = _score_oof(y, blend, task_type)
                if sc > best_sc:
                    best_sc, best_w = sc, float(w)
            self._w_xgb = best_w

        self.task_weights[str(self._ctx.task)] = {
            "w_xgb": round(self._w_xgb, 2),
            "oof_blend_metric": round(float(best_sc), 5),
        }

    def predict(self, data) -> np.ndarray:
        self._xgb.set_context(self._ctx)
        lsm_p = self._lsm_predict_raw(self._ctx.user_ids)

        if self._ttype == "ordinal":
            X_tab = self._bank.matrix_for(
                self._ctx.user_ids, self._feature_set, task_name=self._ctx.task, with_demographics=self._with_demo
            )[:, self._xgb._keep_mask]
            n_levels = len(self._xgb._levels)
            n_th = n_levels - 1
            xgb_th = np.zeros((len(X_tab), n_th), dtype=np.float64)
            for th_clfs in self._xgb._models:
                for k_i, clf in enumerate(th_clfs):
                    xgb_th[:, k_i] += clf if isinstance(clf, float) else clf.predict_proba(X_tab)[:, 1]
            xgb_th /= len(self._xgb._models)
            th = self._w_xgb * xgb_th + (1.0 - self._w_xgb) * lsm_p
            probs = np.zeros((len(X_tab), n_levels), dtype=np.float64)
            probs[:, 0] = 1.0 - th[:, 0]
            for k_i in range(1, n_th):
                probs[:, k_i] = th[:, k_i - 1] - th[:, k_i]
            probs[:, -1] = th[:, -1]
            return probs.argmax(axis=1).astype(int)

        xgb_p = self._xgb.predict(None)
        if self._ttype == "regression":
            l_z = (lsm_p - self._lsm_scale[0]) / self._lsm_scale[1]
            x_z = (xgb_p - self._xgb_scale[0]) / self._xgb_scale[1]
            return self._w_xgb * x_z + (1.0 - self._w_xgb) * l_z
        return self._w_xgb * xgb_p + (1.0 - self._w_xgb) * lsm_p


# ---------------------------------------------------------------------------
# Evaluation helpers: Validation dev eval + Official Test eval + B=1000 Audit
# ---------------------------------------------------------------------------


def eval_on_validation_split(
    model,
    provider: TaskDataProvider,
    tasks: list[str],
    demo_groups: dict[str, set[str]],
) -> pd.DataFrame:
    """Evaluate any Method on the held-out official `validation` split (train -> val)."""
    from openmhc._protocols import EvalContext

    rows = []
    for task in tasks:
        tr = provider.task_data(task, "train")
        va = provider.task_data(task, "validation")
        if len(tr.user_ids) == 0 or len(va.user_ids) == 0:
            continue
        ttype = get_task_type(task)
        model.set_context(EvalContext(task=task, split="train", user_ids=tr.user_ids, dates=tr.dates, data_dir=None))
        model.fit(None, tr.labels, ttype)
        model.set_context(EvalContext(task=task, split="validation", user_ids=va.user_ids, dates=va.dates, data_dir=None))
        raw = np.asarray(model.predict(None))
        y_pred, y_proba = prepare_predictions(ttype, raw)
        for u, yt, yp, ypr in zip(va.user_ids, va.labels, y_pred, y_proba):
            rows.append(
                {
                    "method": model.name,
                    "task": task,
                    "task_type": ttype,
                    "subgroup_attr": "all",
                    "subgroup_value": "all",
                    "user_id": str(u),
                    "y_true": float(yt),
                    "y_pred": float(yp),
                    "y_proba": float(ypr),
                }
            )
    return pd.DataFrame(rows)


def run_official_test_eval(
    model,
    data_dir: Path,
    out_dir: Path,
    baseline_parquet: Path,
    ref_parquet: Path | None = None,
) -> dict:
    """Run exact official `openmhc.evaluate_prediction` on test split and save substrate."""
    t0 = time.time()
    preds_dir = out_dir / "_per_task_preds"
    res = openmhc.evaluate_prediction(
        model,
        version="full",
        tasks="all",
        data_dir=str(data_dir),
        seed=42,
        predictions_dir=str(preds_dir),
        output_dir=str(out_dir),
        method_name=model.name,
    )
    sub_df = res.per_user_pairs

    bl_df = pd.read_parquet(baseline_parquet)
    bl_df["method"] = "linear"
    cur_df = pd.read_parquet(out_dir / f"{model.name}.parquet")
    cur_df["method"] = model.name
    pt = ds_reduce_point(pd.concat([bl_df, cur_df], ignore_index=True), baseline="linear")
    quick_skill = pt.get(model.name, {})

    parity = None
    if ref_parquet is not None and ref_parquet.exists() and sub_df is not None:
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
        vr = np.where(is_bin, m["y_proba_repro"].to_numpy(np.float64), m["y_pred_repro"].to_numpy(np.float64))
        vf = np.where(is_bin, m["y_proba_ref"].to_numpy(np.float64), m["y_pred_ref"].to_numpy(np.float64))
        fin = np.isfinite(vr) & np.isfinite(vf)
        diff = np.abs(vr[fin] - vf[fin])
        parity = {
            "n_rows_joined": int(len(m)),
            "pred_pearson_corr": float(np.corrcoef(vr[fin], vf[fin])[0, 1]),
            "pred_median_abs_diff": float(np.median(diff)),
            "pred_max_abs_diff": float(np.max(diff)),
        }

    meta = {
        "method": model.name,
        "overall_fallback_rate": float(res.overall_fallback_rate),
        "n_rows": int(len(sub_df)) if sub_df is not None else 0,
        "n_users": int(sub_df["user_id"].nunique()) if sub_df is not None else 0,
        "n_tasks": int(sub_df["task"].nunique()) if sub_df is not None else 0,
        "quick_point_skill_vs_linear": quick_skill,
        "parity_vs_hf_ref": parity,
        "diagnostics": getattr(model, "task_diagnostics", None) or getattr(model, "task_weights", None),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / f"{model.name}.run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "[%s] Test eval done in %.1fs | fallback=%.4f | Overall Skill=%.4f | Domains=%s",
        model.name,
        meta["elapsed_sec"],
        meta["overall_fallback_rate"],
        float(quick_skill.get("skill", {}).get("Overall", float("nan"))),
        {k: round(v, 4) for k, v in quick_skill.get("skill", {}).items() if k != "Overall"},
    )
    return meta


def score_all_xgb_experiments(
    test_sub_dir: Path,
    base_sub_dir: Path,
    ref_dir: Path,
    data_dir: Path,
    demo_parquet: Path,
    out_dir: Path,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Run unified official B=1,000 bootstrap scoring + subgroup fairness across all models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    test_uids, split_prov = ds_load_test_users(data_dir=data_dir, version="full")

    # Load demographics groups for fairness
    demo_df = pd.read_parquet(demo_parquet)
    demo_df["user_id"] = demo_df["user_id"].astype(str)
    demo_df["age_group"] = demo_df["age_group"].astype(str)
    demo_df["sex"] = demo_df["sex"].astype(str).str.lower()
    demo_groups = {
        "age_lt_40": set(demo_df.loc[demo_df["age_group"].isin(["18-29", "30-39"]), "user_id"]),
        "age_ge_40": set(demo_df.loc[demo_df["age_group"].isin(["40-49", "50-59", "60+"]), "user_id"]),
        "male": set(demo_df.loc[demo_df["sex"] == "male", "user_id"]),
        "female": set(demo_df.loc[demo_df["sex"] == "female", "user_id"]),
    }

    def _to_tasks(df: pd.DataFrame) -> dict[str, dict]:
        sub = df[df["subgroup_attr"].astype(str) == "all"].copy()
        out = {}
        for task, g in sub.groupby("task", observed=True):
            g = g.sort_values("user_id")
            out[str(task)] = {
                "uids": g["user_id"].astype(str).to_numpy(),
                "y_true": g["y_true"].to_numpy(np.float64),
                "y_pred": g["y_pred"].to_numpy(np.float64),
                "y_proba": g["y_proba"].to_numpy(np.float64),
                "task_type": str(g["task_type"].iloc[0]),
            }
        return out

    all_tasks: dict[str, dict] = {}
    all_dfs: list[pd.DataFrame] = []

    # 1. Existing local Track 1 anchors (`linear`, `multirocket`, `lsm2_official`)
    for anchor in ("linear", "multirocket", "lsm2_official"):
        p = base_sub_dir / f"{anchor}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["method"] = anchor
            all_dfs.append(df)
            all_tasks[anchor] = _to_tasks(df)

    # 2. Official HF reference anchors (`hfref_xgboost`, `hfref_lsm2`)
    for ref_name in ("xgboost", "lsm2"):
        rp = ref_dir / f"{ref_name}.parquet"
        if rp.exists():
            rname = f"hfref_{ref_name}"
            df = pd.read_parquet(rp)
            df["method"] = rname
            all_dfs.append(df)
            all_tasks[rname] = _to_tasks(df)

    # 3. All newly produced XGB opt / V2 / 2x2 / fusion substrates
    for p in sorted(test_sub_dir.glob("*.parquet")):
        if p.name.startswith("_"):
            continue
        name = p.stem
        df = pd.read_parquet(p)
        df["method"] = name
        all_dfs.append(df)
        all_tasks[name] = _to_tasks(df)

    logger.info("Scoring %d models jointly with B=%d cluster bootstrap...", len(all_tasks), n_boot)
    aligned = ds_align_across_methods(all_tasks)
    draws = ds_compute_per_draw_errors(aligned, n_bootstrap=n_boot, seed=seed, test_uids=test_uids)

    # Baseline 1: Official `linear` (+demo) — exact paper anchor
    res_vs_lin = ds_aggregate_skill_rank(draws, baseline="linear")
    res_vs_lin["skill_scores"].to_csv(out_dir / "skill_scores_vs_linear.csv", index=False)
    res_vs_lin["avg_rankings"].to_csv(out_dir / "avg_rankings_all.csv", index=False)

    # Baseline 2: `linear_nodemo` (pure wearable reference) if present
    if "linear_nodemo" in all_tasks:
        res_vs_nodemo = ds_aggregate_skill_rank(draws, baseline="linear_nodemo")
        res_vs_nodemo["skill_scores"].to_csv(out_dir / "skill_scores_vs_linear_nodemo.csv", index=False)

    # Baseline 3: Paired delta directly vs `hfref_xgboost` (shows exact 95% CI of improvement over official XGBoost!)
    if "hfref_xgboost" in all_tasks:
        res_vs_xgb = ds_aggregate_skill_rank(draws, baseline="hfref_xgboost")
        res_vs_xgb["skill_scores"].to_csv(out_dir / "skill_scores_vs_hfref_xgboost.csv", index=False)

    # Key paired hypothesis tests (exact B=1,000 paired cluster bootstrap + task W/T/L)
    pt_err = draws[draws["draw"] == -1].pivot(index="task", columns="method", values="E")
    paired_specs = [
        # Fusion vs single models (No-Demo)
        ("fusion_feat_lsm2_xgb_v2", "xgb_v2_full", "fusion_vs_single_nodemo"),
        ("fusion_late_lsm2_xgb_v2", "xgb_v2_full", "fusion_vs_single_nodemo"),
        ("fusion_feat_lsm2_xgb_v2", "hfref_lsm2", "fusion_vs_single_nodemo"),
        ("fusion_late_lsm2_xgb_v2", "hfref_lsm2", "fusion_vs_single_nodemo"),
        ("fusion_feat_lsm2_xgb_v2", "lsm2_official", "fusion_vs_single_nodemo"),
        ("fusion_feat_lsm2_xgb_v2", "lsm2_xgb_pca50", "fusion_vs_single_nodemo"),
        ("fusion_feat_lsm2_xgb_v2", "lsm2_xgb_raw384", "fusion_vs_single_nodemo"),
        # Fusion vs single models (+Demo)
        ("fusion_late_lsm2_xgb_v2_demo", "xgb_v2_full_demo", "fusion_vs_single_demo"),
        ("fusion_feat_lsm2_xgb_v2_demo", "xgb_v2_full_demo", "fusion_vs_single_demo"),
        ("fusion_late_lsm2_xgb_v2_demo", "lsm2_official_demo", "fusion_vs_single_demo"),
        ("fusion_feat_lsm2_xgb_v2_demo", "lsm2_official_demo", "fusion_vs_single_demo"),
        ("fusion_late_lsm2_xgb_v2_demo", "lsm2_xgb_pca50_demo", "fusion_vs_single_demo"),
        ("fusion_feat_lsm2_xgb_v2_demo", "lsm2_xgb_pca50_demo", "fusion_vs_single_demo"),
        # Classifier-head disentanglement (LSM-2 nonlinear XGB head vs linear probe & V2 XGB)
        ("lsm2_xgb_pca50", "lsm2_official", "head_disentanglement"),
        ("lsm2_xgb_raw384", "lsm2_official", "head_disentanglement"),
        ("lsm2_xgb_raw384", "lsm2_xgb_pca50", "head_disentanglement"),
        ("lsm2_xgb_pca50_demo", "lsm2_official_demo", "head_disentanglement"),
        ("xgb_v2_full", "lsm2_xgb_pca50", "head_disentanglement"),
        ("xgb_v2_full", "lsm2_xgb_raw384", "head_disentanglement"),
        ("xgb_v2_full_demo", "lsm2_xgb_pca50_demo", "head_disentanglement"),
        # Day-count proxy (sp_stat_N_*) removal control
        ("xgb_v2_full_no_n", "xgb_v2_full", "day_count_control"),
        ("xgb_v2_full_no_n", "hfref_lsm2", "day_count_control"),
        ("xgb_v2_full_no_n", "lsm2_official", "day_count_control"),
        ("xgb_v2_full_no_n", "lsm2_xgb_pca50", "day_count_control"),
        ("xgb_v2_full_no_n", "lsm2_xgb_raw384", "day_count_control"),
    ]
    paired_cache: dict[str, pd.DataFrame] = {}
    paired_rows: list[dict] = []
    for m_a, m_b, grp in paired_specs:
        if m_a not in all_tasks or m_b not in all_tasks:
            continue
        if m_b not in paired_cache:
            paired_cache[m_b] = ds_aggregate_skill_rank(draws, baseline=m_b)["skill_scores"]
        df_b = paired_cache[m_b]
        w_cnt = int((pt_err[m_a] < pt_err[m_b] - 1e-12).sum())
        t_cnt = int((np.abs(pt_err[m_a] - pt_err[m_b]) <= 1e-12).sum())
        l_cnt = int((pt_err[m_a] > pt_err[m_b] + 1e-12).sum())
        for scope in [
            "Overall",
            "Demographics",
            "Body metrics and biomarkers",
            "Sleep and lifestyle",
            "Mental well-being",
            "Medical conditions",
        ]:
            sub_r = df_b[(df_b["method"] == m_a) & (df_b["scope"] == scope)]
            if sub_r.empty:
                continue
            r0 = sub_r.iloc[0]
            paired_rows.append(
                {
                    "group": grp,
                    "method": m_a,
                    "baseline": m_b,
                    "scope": scope,
                    "point": float(r0["point"]),
                    "mean": float(r0["mean"]),
                    "se": float(r0["se"]),
                    "ci_lo": float(r0["ci_lo"]),
                    "ci_hi": float(r0["ci_hi"]),
                    "strictly_pos_95ci": bool(float(r0["ci_lo"]) > 0.0),
                    "strictly_neg_95ci": bool(float(r0["ci_hi"]) < 0.0),
                    "tasks_win": w_cnt if scope == "Overall" else np.nan,
                    "tasks_tie": t_cnt if scope == "Overall" else np.nan,
                    "tasks_loss": l_cnt if scope == "Overall" else np.nan,
                }
            )
    paired_df = pd.DataFrame(paired_rows)
    if not paired_df.empty:
        paired_df.to_csv(out_dir / "paired_comparisons.csv", index=False)

    # Per-task point metrics
    pt_draws = draws[draws["draw"] == -1].copy()
    pt_draws["metric_value"] = 1.0 - pt_draws["E"].astype(np.float64)
    pt_draws[["method", "task", "task_type", "domain", "metric_value"]].to_csv(
        out_dir / "per_task_metrics.csv", index=False
    )

    # Subgroup fairness vs official `linear`
    comb = pd.concat(all_dfs, ignore_index=True)
    sg_rows = []
    for sg_name, sg_users in demo_groups.items():
        sub = comb[comb["user_id"].astype(str).isin(sg_users)]
        if sub.empty:
            continue
        pt_sg = ds_reduce_point(sub, baseline="linear")
        for m_name, vals in pt_sg.items():
            sg_rows.append(
                {
                    "method": m_name,
                    "subgroup": sg_name,
                    "n_users": int(sub["user_id"].nunique()),
                    "overall_skill": float(vals["skill"].get("Overall", float("nan"))),
                }
            )
    sg_df = pd.DataFrame(sg_rows)
    if not sg_df.empty:
        piv = sg_df.pivot(index="method", columns="subgroup", values="overall_skill").reset_index()
        sg_cols = [c for c in ["age_lt_40", "age_ge_40", "male", "female"] if c in piv.columns]
        piv["S_worst"] = piv[sg_cols].min(axis=1)
        piv.to_csv(out_dir / "subgroup_fairness.csv", index=False)

    # Collect run metadata
    run_meta = {}
    for jf in sorted(test_sub_dir.glob("*.run.json")):
        run_meta[jf.stem.replace(".run", "")] = json.loads(jf.read_text(encoding="utf-8"))

    ov = res_vs_lin["skill_scores"][res_vs_lin["skill_scores"]["scope"] == "Overall"].sort_values(
        "point", ascending=False
    )
    summary = {
        "n_models": len(all_tasks),
        "n_boot": n_boot,
        "seed": seed,
        "split_provenance": split_prov,
        "overall_skill_vs_linear": ov.to_dict(orient="records"),
        "paired_overall_comparisons": (
            paired_df[paired_df["scope"] == "Overall"].to_dict(orient="records")
            if not paired_df.empty
            else []
        ),
        "run_metadata": run_meta,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Unified B=%d scoring saved -> %s", n_boot, out_dir)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Run OpenMHC Track 1 XGBoost optimization stages 0-3")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "datasets" / "openmhc" / "data"))
    ap.add_argument("--repro-root", default=str(REPO_ROOT / ".local" / "openmhc-repro"))
    ap.add_argument("--xgb-opt-dir", default=str(REPO_ROOT / ".local" / "openmhc-repro" / "xgb_opt"))
    ap.add_argument("--out-results-dir", default=str(REPO_ROOT / "docs" / "results" / "openmhc_xgb_opt"))
    ap.add_argument(
        "--stages",
        nargs="+",
        default=["val_lsm2", "stage0", "stage1", "stage2", "stage3", "stage4", "score"],
        choices=["val_lsm2", "stage0", "stage1", "stage2", "stage3", "stage4", "val_dev", "score"],
    )
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    repro_root = Path(args.repro_root).resolve()
    xgb_opt_dir = Path(args.xgb_opt_dir).resolve()
    test_sub_dir = xgb_opt_dir / "test_substrates"
    val_sub_dir = xgb_opt_dir / "val_substrates"
    test_sub_dir.mkdir(parents=True, exist_ok=True)
    val_sub_dir.mkdir(parents=True, exist_ok=True)

    base_sub_dir = repro_root / "downstream" / "test_substrates"
    emb_dir = repro_root / "downstream" / "embeddings"
    ref_dir = repro_root / "hf_leaderboard_ref" / "downstream"
    baseline_parquet = base_sub_dir / "linear.parquet"
    hf_xgb_parquet = ref_dir / "xgboost.parquet"

    lsm2_emb = None
    if any(s in args.stages for s in ("val_lsm2", "stage3", "stage4", "val_dev")):
        lsm2_emb = ensure_lsm2_embeddings_with_val(
            data_dir=data_dir,
            base_cache=emb_dir / "lsm2_official_k5.npz",
            out_cache=xgb_opt_dir / "lsm2_official_k5_with_val.npz",
            release_dir=repro_root / "hf_releases" / "openmhc-lsm2-daily",
            device="xpu",
            torch_dtype="bfloat16",
            batch_size=8,
            max_days_per_user=5,
        )

    bank = None
    if any(s in args.stages for s in ("stage0", "stage1", "stage2", "stage3", "stage4", "val_dev")):
        bank = FeatureBank(xgb_opt_dir=xgb_opt_dir, data_dir=data_dir)

    def _run_if_needed(model, ref_pq: Path | None = None):
        out_pq = test_sub_dir / f"{model.name}.parquet"
        if out_pq.exists() and not args.force:
            logger.info("Skipping existing test substrate: %s", out_pq.name)
            return
        run_official_test_eval(
            model,
            data_dir=data_dir,
            out_dir=test_sub_dir,
            baseline_parquet=baseline_parquet,
            ref_parquet=ref_pq,
        )

    if "val_dev" in args.stages:
        # Independent validation split dev check (train -> val, zero test peeking)
        paths = _DatasetPaths.from_root(str(data_dir))
        split_users = load_split_file(paths.splits_file)
        lookup_p = paths.root / "processed" / lookup_filename("daily", full_history=True)
        provider = TaskDataProvider(lookup_p, split_users, granularity="daily", data_dir=data_dir)
        from openmhc._evaluate import _ensure_labels_env

        _ensure_labels_env(paths.label_paths)
        from labels.api import TARGET_NAMES

        tasks = [t for t in TARGET_NAMES if t in provider.tasks]
        dev_models = [
            OfficialReplicaXGBMethod(name="xgb_official_495", bank=bank, feature_set="official_495"),
            TunedCVXGBMethod(name="xgb_tuned_495", bank=bank, feature_set="official_495"),
            TunedCVXGBMethod(name="xgb_tuned_pruned", bank=bank, feature_set="official_pruned"),
            TunedCVXGBMethod(name="xgb_v2_m1", bank=bank, feature_set="v2_m1"),
            TunedCVXGBMethod(name="xgb_v2_m12", bank=bank, feature_set="v2_m12"),
            TunedCVXGBMethod(name="xgb_v2_full", bank=bank, feature_set="v2_full"),
            TunedCVXGBMethod(name="xgb_v2_plus_all_off", bank=bank, feature_set="v2_plus_all_off"),
            LSM2ProbeMethod(name="lsm2_official", lsm2_embeddings=lsm2_emb, demo_lookup=bank.demo_lookup, with_demographics=False),
            LateFusionLSM2XGBMethod(name="fusion_late_v2", bank=bank, feature_set="v2_full", lsm2_embeddings=lsm2_emb, with_demographics=False),
            TunedCVXGBMethod(name="fusion_feat_v2", bank=bank, feature_set="v2_full", lsm2_embeddings=lsm2_emb, with_demographics=False),
        ]
        # Linear (+demo) on val as reference
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.openmhc_downstream_eval import FastLinearTrack1

        lin_val = FastLinearTrack1(data_dir=data_dir, cache_file=emb_dir / "linear_day_stats38.npz", seed=42)
        val_frames = []
        for dm in [lin_val] + dev_models:
            vp = val_sub_dir / f"{dm.name}.parquet"
            if vp.exists() and not args.force:
                vdf = pd.read_parquet(vp)
            else:
                t0 = time.time()
                vdf = eval_on_validation_split(dm, provider, tasks, {})
                vdf.to_parquet(vp, index=False)
                logger.info("[VAL %s] done in %.1fs (%d rows)", dm.name, time.time() - t0, len(vdf))
            val_frames.append(vdf)
        comb_val = pd.concat(val_frames, ignore_index=True)
        pt_val = ds_reduce_point(comb_val, baseline="linear")
        (val_sub_dir / "val_dev_summary.json").write_text(json.dumps(pt_val, indent=2), encoding="utf-8")
        logger.info("=== VALIDATION DEV SUMMARY (Skill vs linear) ===")
        for m_name, vals in sorted(pt_val.items(), key=lambda kv: -kv[1]["skill"].get("Overall", -9)):
            logger.info("  %-24s Overall=%+.4f | %s", m_name, vals["skill"].get("Overall", float("nan")), {k: round(v, 4) for k, v in vals["skill"].items() if k != "Overall"})

    if "stage0" in args.stages:
        _run_if_needed(
            OfficialReplicaXGBMethod(name="xgb_official_495", bank=bank, feature_set="official_495"),
            ref_pq=hf_xgb_parquet,
        )
        _run_if_needed(
            LinearNoDemoMethod(data_dir=data_dir, cache_file=emb_dir / "linear_day_stats38.npz", seed=42)
        )

    if "stage1" in args.stages:
        _run_if_needed(TunedCVXGBMethod(name="xgb_tuned_495", bank=bank, feature_set="official_495"))
        _run_if_needed(TunedCVXGBMethod(name="xgb_tuned_no_arima_cc", bank=bank, feature_set="official_no_arima_cc"))

    if "stage2" in args.stages:
        _run_if_needed(TunedCVXGBMethod(name="xgb_v2_m1", bank=bank, feature_set="v2_m1"))
        _run_if_needed(TunedCVXGBMethod(name="xgb_v2_m12", bank=bank, feature_set="v2_m12"))
        _run_if_needed(TunedCVXGBMethod(name="xgb_v2_full", bank=bank, feature_set="v2_full"))
        _run_if_needed(TunedCVXGBMethod(name="xgb_v2_plus_all_off", bank=bank, feature_set="v2_plus_all_off"))

    if "stage3" in args.stages:
        # No-demo LSM-2 + XGB V2 fusions (late OOF blend + feature-level)
        _run_if_needed(
            LateFusionLSM2XGBMethod(
                name="fusion_late_lsm2_xgb_v2",
                bank=bank,
                feature_set="v2_full",
                lsm2_embeddings=lsm2_emb,
                with_demographics=False,
            )
        )
        _run_if_needed(
            TunedCVXGBMethod(
                name="fusion_feat_lsm2_xgb_v2",
                bank=bank,
                feature_set="v2_full",
                lsm2_embeddings=lsm2_emb,
                with_demographics=False,
            )
        )
        # Symmetric +demo regime (26 non-excluded tasks add clean age/sex/BMI; 6 excluded tasks untouched)
        _run_if_needed(
            OfficialReplicaXGBMethod(
                name="xgb_official_495_demo",
                bank=bank,
                feature_set="official_495",
                with_demographics=True,
            )
        )
        _run_if_needed(
            TunedCVXGBMethod(
                name="xgb_tuned_495_demo",
                bank=bank,
                feature_set="official_495",
                with_demographics=True,
            )
        )
        _run_if_needed(
            TunedCVXGBMethod(
                name="xgb_v2_full_demo",
                bank=bank,
                feature_set="v2_full",
                with_demographics=True,
            )
        )
        _run_if_needed(
            LSM2ProbeMethod(
                name="lsm2_official_demo",
                lsm2_embeddings=lsm2_emb,
                demo_lookup=bank.demo_lookup,
                with_demographics=True,
            )
        )
        _run_if_needed(
            LateFusionLSM2XGBMethod(
                name="fusion_late_lsm2_xgb_v2_demo",
                bank=bank,
                feature_set="v2_full",
                lsm2_embeddings=lsm2_emb,
                with_demographics=True,
            )
        )
        _run_if_needed(
            TunedCVXGBMethod(
                name="fusion_feat_lsm2_xgb_v2_demo",
                bank=bank,
                feature_set="v2_full",
                lsm2_embeddings=lsm2_emb,
                with_demographics=True,
            )
        )

    if "stage4" in args.stages:
        # Control 1: Disentangle classifier head vs representation quality (LSM-2 -> TunedCVXGB)
        _run_if_needed(
            TunedCVXGBMethod(
                name="lsm2_xgb_pca50",
                bank=bank,
                feature_set="none",
                lsm2_embeddings=lsm2_emb,
                lsm2_pca_dim=50,
                add_dense_colsample=True,
                with_demographics=False,
            )
        )
        _run_if_needed(
            TunedCVXGBMethod(
                name="lsm2_xgb_pca50_demo",
                bank=bank,
                feature_set="none",
                lsm2_embeddings=lsm2_emb,
                lsm2_pca_dim=50,
                add_dense_colsample=True,
                with_demographics=True,
            )
        )
        _run_if_needed(
            TunedCVXGBMethod(
                name="lsm2_xgb_raw384",
                bank=bank,
                feature_set="none",
                lsm2_embeddings=lsm2_emb,
                lsm2_pca_dim=None,
                add_dense_colsample=True,
                with_demographics=False,
            )
        )
        # Control 2: Remove all 14 official day-count proxy columns (sp_stat_N_*) from V2 Full
        _run_if_needed(
            TunedCVXGBMethod(
                name="xgb_v2_full_no_n",
                bank=bank,
                feature_set="v2_full_no_n",
                with_demographics=False,
            )
        )

    if "score" in args.stages:
        score_all_xgb_experiments(
            test_sub_dir=test_sub_dir,
            base_sub_dir=base_sub_dir,
            ref_dir=ref_dir,
            data_dir=data_dir,
            demo_parquet=repro_root / "hf_leaderboard_ref" / "demographics.parquet",
            out_dir=Path(args.out_results_dir).resolve(),
            n_boot=args.n_boot,
            seed=42,
        )


if __name__ == "__main__":
    main()
