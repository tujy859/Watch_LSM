"""Single-pass feature extraction for OpenMHC Track 1 XGBoost optimization.

Scans `datasets/openmhc/data/processed/daily_hf` (626 Arrow shards) ONCE with
eligibility-first filtering and per-shard resumable checkpoints to produce:

1. `official_features/`: Exact upstream 495-feature baseline
   - `pipeline_timeseries_user_features.parquet`
   - `pipeline_day_dynamics_user_features.parquet`
   - `pipeline_curve_analysis_user_features.parquet` (+ `.fitmeta.json`)
   Verified against upstream `extract_xgboost_features` and `hfref_xgboost`.

2. `v2_features/`: Modular domain-engineered features (tagged by module prefix):
   - `m1_*`: Cross-channel physical ratios (`watch_energy / steps`, `energy / dist`,
             walking cost of transport, minute-matched HROS), exact pooled
             minute-level OLS coupling regressions (`energy ~ steps + dist + hr`,
             `hr ~ steps + energy`), iPhone-only stride/cadence/flights & coverage.
   - `m2_*`: Exact reconstructed minute-level non-wear mask (run >= 31 min,
             100.0% match to `total_nonwear_minutes`), physiological-state HR &
             energy stratification (asleep, awake resting, light, MVPA, workout),
             nocturnal HR dipping / reserve, rich HR quantiles, real consecutive
             sedentary / active / sleep bout distributions.
   - `m3_*`: Circular sleep & circadian timing (fixing midnight wraparound),
             intra-day minute-level autocorrelations & lagged `steps(t)-hr(t+lag)`
             cross-correlations (works even on 1-day users), pairwise short-history
             cross-day correlations (n >= 5 per pair), and wear-masked 24h profile
             FPCA (fit strictly on train split only) + wear-masked HR cosinor.

All cross-user transformations (FPCA, population-mean curve imputation) are fit
strictly on `splits/sharable_users_seed42_2026.json["train"]` (zero leakage).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import scipy.stats
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from downstream_evaluation.data.provider import lookup_filename
from downstream_evaluation.data.splits import load_split_file
from downstream_evaluation.models.xgboost.constants import (
    IPHONE_DISTANCE,
    IPHONE_FLIGHTS,
    IPHONE_STEPS,
    MINUTES_PER_DAY,
    SLEEP_ASLEEP,
    SLEEP_INBED,
    WATCH_DISTANCE,
    WATCH_ENERGY,
    WATCH_HR,
    WATCH_STEPS,
    WORKOUT_CHANNELS,
)
from downstream_evaluation.models.xgboost.extractors import (
    get_all_daily_extractors,
    get_all_user_aggregators,
)
from downstream_evaluation.models.xgboost.pipeline_curve_analysis import (
    FPCA_CHANNELS,
    _compute_averaged_curves,
    _fit_cosinor,
    build_curve_analysis_features,
)
from downstream_evaluation.models.xgboost.pipeline_day_dynamics import (
    build_signal_processing_features,
)
from openmhc._evaluate import _DatasetPaths

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
_ALL_ZERO_NAN_CHANNELS = (
    IPHONE_STEPS,
    IPHONE_DISTANCE,
    WATCH_STEPS,
    WATCH_DISTANCE,
    WATCH_ENERGY,
)
_SHORT_SLEEP_THRESHOLD = 180.0
_N_BINS_15M = 96  # 1440 / 15

# Precomputed circular trig basis over 1440 minutes
_ANGLES_1440 = 2.0 * np.pi * np.arange(MINUTES_PER_DAY, dtype=np.float64) / MINUTES_PER_DAY
_COS_1440 = np.cos(_ANGLES_1440)
_SIN_1440 = np.sin(_ANGLES_1440)
# Shifted noon-to-noon minute index: 12:00 -> 0, 00:00 -> 720, 11:59 -> 1439
_SHIFTED_NOON_IDX = (np.arange(MINUTES_PER_DAY, dtype=np.int32) - 720) % MINUTES_PER_DAY


# ---------------------------------------------------------------------------
# Exact Zero-to-NaN & Reconstructed Non-Wear Mask
# ---------------------------------------------------------------------------


def reconstruct_nonwear_mask(raw_mat: np.ndarray) -> np.ndarray:
    """Reconstruct exact minute-level non-wear boolean mask from raw (N, 19, 1440).

    Paper Appendix D definition: all 7 continuous channels (0-6) simultaneously
    equal to 0 or NaN for strictly > 30 consecutive minutes (run length >= 31).
    Verified to match `total_nonwear_minutes` with max_diff = 0.0 (100.0%).
    """
    sub = raw_mat[:, :7, :]
    inactive = np.all((sub == 0.0) | np.isnan(sub), axis=1)  # (N, 1440) bool
    n = inactive.shape[0]
    nonwear = np.zeros((n, MINUTES_PER_DAY), dtype=bool)
    for i in range(n):
        row = inactive[i]
        if not row.any():
            continue
        padded = np.empty(MINUTES_PER_DAY + 2, dtype=bool)
        padded[0] = False
        padded[1:-1] = row
        padded[-1] = False
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        lens = ends - starts
        for s, e in zip(starts[lens >= 31], ends[lens >= 31]):
            nonwear[i, s:e] = True
    return nonwear


def apply_zero_to_nan_numpy(raw_mat: np.ndarray) -> np.ndarray:
    """Exact NumPy equivalent of upstream `apply_zero_to_nan` on (N, 19, 1440)."""
    mat = raw_mat.astype(np.float32, copy=True)
    # 1. HR (ch 5): per-value 0 -> NaN
    hr = mat[:, WATCH_HR, :]
    hr[hr == 0.0] = np.nan
    # 2. Activity channels: all-zero-or-NaN row -> all-NaN
    for ch in _ALL_ZERO_NAN_CHANNELS:
        arr = mat[:, ch, :]
        dead = np.all((arr == 0.0) | np.isnan(arr), axis=1)
        arr[dead] = np.nan
    # 3. Sleep channels: 0 < total_sleep < 180 -> zeros to NaN
    for ch in (SLEEP_ASLEEP, SLEEP_INBED):
        arr = mat[:, ch, :]
        tot = np.nansum(arr, axis=1)
        short = (tot > 0.0) & (tot < _SHORT_SLEEP_THRESHOLD)
        if short.any():
            sub = arr[short]
            sub[sub == 0.0] = np.nan
            arr[short] = sub
    return mat


def _build_official_polars_df(
    user_ids: list[str],
    dates: list[str],
    total_nonwear: np.ndarray,
    clean_mat: np.ndarray,
) -> pl.DataFrame:
    """Wrap post-ZeroToNaN (N, 19, 1440) into the exact Polars schema upstream extractors expect."""
    n = clean_mat.shape[0]
    flat = np.ascontiguousarray(clean_mat, dtype=np.float32).ravel()
    offsets = np.arange(0, n * 19 + 1, dtype=np.int64) * MINUTES_PER_DAY
    inner = pa.ListArray.from_arrays(offsets, flat)
    outer = pa.FixedSizeListArray.from_arrays(inner, 19)
    data_series = pl.from_arrow(outer).alias("data")
    # Upstream synthesizes an all-zero nonwear_vector when absent in daily_hf
    nw_zeros = pl.lit([0] * MINUTES_PER_DAY).alias("nonwear_vector")
    return pl.DataFrame(
        {
            "user_id": pl.Series("user_id", user_ids, dtype=pl.Utf8),
            "date": pl.Series("date", dates, dtype=pl.Utf8),
            "total_nonwear_minutes": pl.Series(
                "total_nonwear_minutes", total_nonwear.astype(np.float32), dtype=pl.Float32
            ),
            "data": data_series,
        }
    ).with_columns(nw_zeros)


# ---------------------------------------------------------------------------
# Helper math for V2 NumPy daily feature extraction
# ---------------------------------------------------------------------------


def _bout_stats_1d(mask: np.ndarray) -> tuple[float, float, float, float, float]:
    """Compute (n_bouts, mean_len, max_len, frac_ge30, frac_ge60) on a 1D boolean mask."""
    tot = int(mask.sum())
    if tot == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    padded = np.empty(mask.size + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = mask
    padded[-1] = False
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    lens = (ends - starts).astype(np.float64)
    n_b = float(len(lens))
    mean_l = float(lens.mean())
    max_l = float(lens.max())
    frac30 = float(lens[lens >= 30].sum() / tot)
    frac60 = float(lens[lens >= 60].sum() / tot)
    return n_b, mean_l, max_l, frac30, frac60


def _active_bout_stats_1d(mask: np.ndarray) -> tuple[float, float, float, float]:
    """Compute (n_bouts, mean_len, max_len, n_ge10) on a 1D boolean mask."""
    if not mask.any():
        return 0.0, 0.0, 0.0, 0.0
    padded = np.empty(mask.size + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = mask
    padded[-1] = False
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    lens = (ends - starts).astype(np.float64)
    return float(len(lens)), float(lens.mean()), float(lens.max()), float((lens >= 10).sum())


def _safe_quantiles(vals: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    m = vals.size
    if m == 0:
        return [math.nan] * len(qs)
    if m == 1:
        v0 = float(vals[0])
        return [v0] * len(qs)
    s = np.sort(vals)
    last = m - 1
    out: list[float] = []
    for q in qs:
        pos = q * last
        lo = int(pos)
        hi = lo + 1 if lo < last else last
        frac = pos - lo
        out.append(float(s[lo] + frac * (s[hi] - s[lo])))
    return out


def _safe_median(vals: np.ndarray) -> float:
    m = vals.size
    if m == 0:
        return math.nan
    if m == 1:
        return float(vals[0])
    s = np.sort(vals)
    mid = m >> 1
    if m & 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def _safe_corr(a: np.ndarray, b: np.ndarray, min_n: int = 10) -> float:
    if a.size < min_n:
        return math.nan
    da = a - a.mean()
    db = b - b.mean()
    va = float(np.dot(da, da))
    vb = float(np.dot(db, db))
    if va <= 1e-12 or vb <= 1e-12:
        return math.nan
    return float(np.dot(da, db) / math.sqrt(va * vb))


def _autocorr_masked(x: np.ndarray, valid: np.ndarray, lag: int) -> float:
    m = valid[:-lag] & valid[lag:]
    if m.sum() < 20:
        return math.nan
    return _safe_corr(x[:-lag][m], x[lag:][m], min_n=20)


def _iv_binned(x: np.ndarray, wear: np.ndarray, bin_len: int) -> float:
    """Wear-masked Intradaily Variability on `bin_len`-minute bins."""
    n_bins = MINUTES_PER_DAY // bin_len
    xb = x.reshape(n_bins, bin_len)
    wb = wear.reshape(n_bins, bin_len) & np.isfinite(xb)
    cnt = wb.sum(axis=1)
    valid_b = cnt >= max(1, bin_len // 4)
    if valid_b.sum() < 6:
        return math.nan
    means = np.where(valid_b, np.where(wb, xb, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
    vals = means[valid_b]
    v = float(np.var(vals))
    if v <= 1e-12:
        return math.nan
    # Consecutive valid bin differences
    both = valid_b[:-1] & valid_b[1:]
    if both.sum() < 4:
        return math.nan
    diffs = means[1:][both] - means[:-1][both]
    return float(np.mean(diffs * diffs) / v)


def _rolling_sum_5(x: np.ndarray) -> np.ndarray:
    """5-minute centered rolling sum (NaN treated as 0) for quiet-rest detection."""
    x0 = np.where(np.isfinite(x), x, 0.0)
    cs = np.concatenate(([0.0], np.cumsum(x0, dtype=np.float64)))
    idx = np.arange(MINUTES_PER_DAY)
    lo = np.maximum(0, idx - 2)
    hi = np.minimum(MINUTES_PER_DAY, idx + 3)
    return cs[hi] - cs[lo]


# Sufficient statistics column names for exact pooled minute-level user OLS:
# Group A (HR-matched): [1, steps, dist, hr_bpm, energy] -> 15 upper-tri terms
_SUFF_HR_VARS = ("1", "s", "d", "h", "e")
_SUFF_HR_COLS = [
    f"_suff_hr_{_SUFF_HR_VARS[i]}_{_SUFF_HR_VARS[j]}"
    for i in range(5)
    for j in range(i, 5)
]
# Group B (Dense active watch minutes, no HR required): [1, steps, dist, energy] -> 10 upper-tri terms
_SUFF_ACT_VARS = ("1", "s", "d", "e")
_SUFF_ACT_COLS = [
    f"_suff_act_{_SUFF_ACT_VARS[i]}_{_SUFF_ACT_VARS[j]}"
    for i in range(4)
    for j in range(i, 4)
]


def extract_v2_daily_numpy(
    user_ids: list[str],
    dates: list[str],
    clean_mat: np.ndarray,
    nonwear_mask: np.ndarray,
) -> pl.DataFrame:
    """Extract all V2 M1/M2/M3 daily scalar features + pooled-OLS sufficient stats in NumPy."""
    n = clean_mat.shape[0]
    wear_mask = ~nonwear_mask
    rows: list[dict[str, float | str]] = []

    for i in range(n):
        m = clean_mat[i]  # (19, 1440) float32
        wear = wear_mask[i]
        wake_wear = wear[360:1320]
        night_wear = np.concatenate((wear[1380:1440], wear[0:360]))

        ip_s = m[IPHONE_STEPS].astype(np.float64)
        ip_d = m[IPHONE_DISTANCE].astype(np.float64)
        ip_f = m[IPHONE_FLIGHTS].astype(np.float64)
        ws = m[WATCH_STEPS].astype(np.float64)
        wd = m[WATCH_DISTANCE].astype(np.float64)
        hr = m[WATCH_HR].astype(np.float64) * 60.0  # bpm
        we = m[WATCH_ENERGY].astype(np.float64)
        slp = m[SLEEP_ASLEEP].astype(np.float64)
        inb = m[SLEEP_INBED].astype(np.float64)

        w_block = m[WORKOUT_CHANNELS]
        any_wk = np.any(np.nan_to_num(w_block, nan=0.0) > 0.0, axis=0)

        ws_fin = np.isfinite(ws)
        wd_fin = np.isfinite(wd)
        we_fin = np.isfinite(we)
        hr_valid = np.isfinite(hr) & (hr > 0.0)
        ip_s_fin = np.isfinite(ip_s)
        ip_d_fin = np.isfinite(ip_d)
        slp_fin = np.isfinite(slp)

        has_ws = bool(ws_fin.any())
        has_wd = bool(wd_fin.any())
        has_we = bool(we_fin.any())
        has_hr = bool(hr_valid.any())
        has_slp = bool(slp_fin.any() and np.nansum(slp) > 0.0)
        has_ip_f = bool(np.isfinite(ip_f).any() and np.nansum(ip_f) > 0.0)

        wear_min = float(wear.sum())
        wake_wear_min = float(wake_wear.sum())
        night_wear_min = float(night_wear.sum())

        ws_sum = float(np.nansum(ws)) if has_ws else math.nan
        wd_sum = float(np.nansum(wd)) if has_wd else math.nan
        we_sum = float(np.nansum(we)) if has_we else math.nan
        ip_s_sum = float(np.nansum(ip_s)) if ip_s_fin.any() else math.nan
        ip_d_sum = float(np.nansum(ip_d)) if ip_d_fin.any() else math.nan
        ip_f_sum = float(np.nansum(ip_f)) if np.isfinite(ip_f).any() else math.nan
        ws_act_mask = ws_fin & (ws > 0.0)
        ip_act_mask = ip_s_fin & (ip_s > 0.0)
        ws_act_min = float(ws_act_mask.sum()) if has_ws else math.nan
        ip_act_min = float(ip_act_mask.sum()) if ip_s_fin.any() else math.nan

        row: dict[str, float | str] = {
            "user_id": user_ids[i],
            "date": dates[i],
            # Non-leaking daily availability flags (aggregated as user fractions)
            "daily_m1_has_watch_hr": 1.0 if has_hr else 0.0,
            "daily_m1_has_watch_steps": 1.0 if has_ws else 0.0,
            "daily_m1_has_watch_energy": 1.0 if has_we else 0.0,
            "daily_m1_has_sleep": 1.0 if has_slp else 0.0,
            "daily_m1_has_flights": 1.0 if has_ip_f else 0.0,
            "daily_m1_has_workout": 1.0 if any_wk.any() else 0.0,
            "daily_m1_hr_obs_per_wear_hr": (
                float(hr_valid.sum()) / (wear_min / 60.0) if (has_hr and wear_min >= 60.0) else math.nan
            ),
        }

        # ===================================================================
        # MODULE M1: Cross-channel physical ratios, minute OLS stats, iPhone
        # ===================================================================
        if has_ws and has_we and ws_sum >= 200.0 and we_sum > 0.0:
            row["daily_m1_energy_per_step"] = float(np.clip(we_sum / ws_sum, 1.0, 1000.0))
        else:
            row["daily_m1_energy_per_step"] = math.nan

        if has_wd and has_we and wd_sum >= 100.0 and we_sum > 0.0:
            row["daily_m1_energy_per_dist"] = float(np.clip(we_sum / wd_sum, 1.0, 1500.0))
        else:
            row["daily_m1_energy_per_dist"] = math.nan

        if has_ws and has_we and ws_act_min >= 5.0 and we_sum > 0.0:
            row["daily_m1_energy_per_active_min"] = float(np.clip(we_sum / ws_act_min, 10.0, 20000.0))
        else:
            row["daily_m1_energy_per_active_min"] = math.nan

        if has_we and wear_min >= 60.0 and we_sum > 0.0:
            row["daily_m1_energy_per_wear_min"] = float(we_sum / wear_min)
        else:
            row["daily_m1_energy_per_wear_min"] = math.nan

        # Minute-level energy / steps & energy / dist
        es_mask = ws_fin & we_fin & (ws >= 10.0) & (we > 0.0)
        if es_mask.any():
            es_vals = np.clip(we[es_mask] / ws[es_mask], 1.0, 500.0)
            q25, q50, q75, q90 = _safe_quantiles(es_vals, (0.25, 0.50, 0.75, 0.90))
            row["daily_m1_min_e_per_step_p50"] = q50
            row["daily_m1_min_e_per_step_p90"] = q90
            row["daily_m1_min_e_per_step_iqr"] = q75 - q25
        else:
            row["daily_m1_min_e_per_step_p50"] = math.nan
            row["daily_m1_min_e_per_step_p90"] = math.nan
            row["daily_m1_min_e_per_step_iqr"] = math.nan

        # Brisk walking cost of transport (steps in [40, 130))
        walk_es_mask = ws_fin & we_fin & (ws >= 40.0) & (ws < 130.0) & (we > 0.0)
        row["daily_m1_min_e_per_step_walk_p50"] = (
            _safe_median(np.clip(we[walk_es_mask] / ws[walk_es_mask], 1.0, 400.0))
            if walk_es_mask.any()
            else math.nan
        )

        ed_mask = wd_fin & we_fin & (wd >= 10.0) & (we > 0.0)
        if ed_mask.any():
            ed_vals = np.clip(we[ed_mask] / wd[ed_mask], 1.0, 600.0)
            q50, q90 = _safe_quantiles(ed_vals, (0.50, 0.90))
            row["daily_m1_min_e_per_dist_p50"] = q50
            row["daily_m1_min_e_per_dist_p90"] = q90
        else:
            row["daily_m1_min_e_per_dist_p50"] = math.nan
            row["daily_m1_min_e_per_dist_p90"] = math.nan

        walk_ed_mask = ws_fin & wd_fin & we_fin & (ws >= 40.0) & (ws < 130.0) & (wd >= 20.0) & (we > 0.0)
        row["daily_m1_min_e_per_dist_walk_p50"] = (
            _safe_median(np.clip(we[walk_ed_mask] / wd[walk_ed_mask], 1.0, 500.0))
            if walk_ed_mask.any()
            else math.nan
        )

        # Minute-matched HR-energy & HROS ratios
        hr_vals_all = hr[hr_valid]
        daily_hr_p5 = float(np.quantile(hr_vals_all, 0.05)) if hr_vals_all.size > 0 else math.nan

        ehr_mask = hr_valid & we_fin & ws_fin & (ws > 0.0) & (we > 0.0)
        row["daily_m1_min_e_per_hr_act_p50"] = (
            _safe_median(we[ehr_mask] / hr[ehr_mask]) if ehr_mask.any() else math.nan
        )
        ehrr_mask = hr_valid & we_fin & ws_fin & (ws >= 10.0) & (we > 0.0)
        if ehrr_mask.any() and math.isfinite(daily_hr_p5):
            hrr = np.maximum(hr[ehrr_mask] - daily_hr_p5, 5.0)
            row["daily_m1_min_e_per_hrr_p50"] = _safe_median(we[ehrr_mask] / hrr)
        else:
            row["daily_m1_min_e_per_hrr_p50"] = math.nan

        hros_mask = hr_valid & ws_fin
        if hros_mask.any():
            hros_v = hr[hros_mask] / (ws[hros_mask] + 1.0)
            q25, q50, q75, q90 = _safe_quantiles(hros_v, (0.25, 0.50, 0.75, 0.90))
            row["daily_m1_min_hros_p50"] = q50
            row["daily_m1_min_hros_p75"] = q75
            row["daily_m1_min_hros_p90"] = q90
            row["daily_m1_min_hros_iqr"] = q75 - q25
        else:
            row["daily_m1_min_hros_p50"] = math.nan
            row["daily_m1_min_hros_p75"] = math.nan
            row["daily_m1_min_hros_p90"] = math.nan
            row["daily_m1_min_hros_iqr"] = math.nan

        hre_mask = hr_valid & we_fin & (we >= 0.0)
        row["daily_m1_min_hr_over_e_p50"] = (
            _safe_median(hr[hre_mask] / (we[hre_mask] / 100.0 + 1.0)) if hre_mask.any() else math.nan
        )

        # Watch stride length, cadence, speed
        w_str_mask = ws_fin & wd_fin & (ws >= 20.0) & (wd > 0.0)
        if w_str_mask.any():
            w_str = np.clip(wd[w_str_mask] / ws[w_str_mask], 0.15, 2.2)
            q50, q90 = _safe_quantiles(w_str, (0.50, 0.90))
            row["daily_m1_watch_stride_p50"] = q50
            row["daily_m1_watch_stride_p90"] = q90
            row["daily_m1_watch_stride_std"] = float(np.std(w_str))
        else:
            row["daily_m1_watch_stride_p50"] = math.nan
            row["daily_m1_watch_stride_p90"] = math.nan
            row["daily_m1_watch_stride_std"] = math.nan

        if ws_act_mask.any():
            q50, q90, q99 = _safe_quantiles(ws[ws_act_mask], (0.50, 0.90, 0.99))
            row["daily_m1_watch_cadence_p50"] = q50
            row["daily_m1_watch_cadence_p90"] = q90
            row["daily_m1_watch_cadence_p99"] = q99
        else:
            row["daily_m1_watch_cadence_p50"] = math.nan
            row["daily_m1_watch_cadence_p90"] = math.nan
            row["daily_m1_watch_cadence_p99"] = math.nan

        wd_act_mask = wd_fin & (wd > 0.0)
        if wd_act_mask.any():
            q50, q90, q99 = _safe_quantiles(wd[wd_act_mask], (0.50, 0.90, 0.99))
            row["daily_m1_watch_speed_p50"] = q50
            row["daily_m1_watch_speed_p90"] = q90
            row["daily_m1_watch_speed_p99"] = q99
        else:
            row["daily_m1_watch_speed_p50"] = math.nan
            row["daily_m1_watch_speed_p90"] = math.nan
            row["daily_m1_watch_speed_p99"] = math.nan

        # iPhone-only stride, cadence, speed, flights/step, watch-phone dist ratio
        ip_str_mask = ip_s_fin & ip_d_fin & (ip_s >= 20.0) & (ip_d > 0.0)
        if ip_str_mask.any():
            ip_str = np.clip(ip_d[ip_str_mask] / ip_s[ip_str_mask], 0.15, 2.2)
            q50, q90 = _safe_quantiles(ip_str, (0.50, 0.90))
            row["daily_m1_iphone_stride_p50"] = q50
            row["daily_m1_iphone_stride_p90"] = q90
            row["daily_m1_iphone_stride_std"] = float(np.std(ip_str))
        else:
            row["daily_m1_iphone_stride_p50"] = math.nan
            row["daily_m1_iphone_stride_p90"] = math.nan
            row["daily_m1_iphone_stride_std"] = math.nan

        if ip_act_mask.any():
            q50, q90, q99 = _safe_quantiles(ip_s[ip_act_mask], (0.50, 0.90, 0.99))
            row["daily_m1_iphone_cadence_p50"] = q50
            row["daily_m1_iphone_cadence_p90"] = q90
            row["daily_m1_iphone_cadence_p99"] = q99
        else:
            row["daily_m1_iphone_cadence_p50"] = math.nan
            row["daily_m1_iphone_cadence_p90"] = math.nan
            row["daily_m1_iphone_cadence_p99"] = math.nan

        ip_d_act = ip_d_fin & (ip_d > 0.0)
        if ip_d_act.any():
            q50, q90 = _safe_quantiles(ip_d[ip_d_act], (0.50, 0.90))
            row["daily_m1_iphone_speed_p50"] = q50
            row["daily_m1_iphone_speed_p90"] = q90
        else:
            row["daily_m1_iphone_speed_p50"] = math.nan
            row["daily_m1_iphone_speed_p90"] = math.nan

        if ip_s_fin.any() and math.isfinite(ip_s_sum) and ip_s_sum >= 200.0 and math.isfinite(ip_f_sum):
            row["daily_m1_iphone_flights_per_1ksteps"] = float(1000.0 * ip_f_sum / ip_s_sum)
        else:
            row["daily_m1_iphone_flights_per_1ksteps"] = math.nan

        if has_wd and ip_d_fin.any() and wd_sum >= 100.0 and ip_d_sum >= 100.0:
            row["daily_m1_watch_iphone_dist_ratio"] = float(np.clip(wd_sum / ip_d_sum, 0.05, 20.0))
        else:
            row["daily_m1_watch_iphone_dist_ratio"] = math.nan

        # Sufficient statistics for exact pooled minute-level user OLS:
        # Group A: matched (hr_valid & ws_fin & wd_fin & we_fin & we >= 0)
        sync_hr = hr_valid & ws_fin & wd_fin & we_fin & (we >= 0.0)
        if sync_hr.any():
            V = np.column_stack(
                (
                    np.ones(int(sync_hr.sum()), dtype=np.float64),
                    ws[sync_hr],
                    wd[sync_hr],
                    hr[sync_hr],
                    we[sync_hr],
                )
            )
            G = V.T @ V
            k_idx = 0
            for a in range(5):
                for b in range(a, 5):
                    row[_SUFF_HR_COLS[k_idx]] = float(G[a, b])
                    k_idx += 1
        else:
            for col_name in _SUFF_HR_COLS:
                row[col_name] = 0.0

        # Group B: dense active watch minutes (wear & ws_fin & wd_fin & we_fin & ws > 0 & we > 0)
        sync_act = wear & ws_fin & wd_fin & we_fin & (ws > 0.0) & (we > 0.0)
        if sync_act.any():
            V2 = np.column_stack(
                (
                    np.ones(int(sync_act.sum()), dtype=np.float64),
                    ws[sync_act],
                    wd[sync_act],
                    we[sync_act],
                )
            )
            G2 = V2.T @ V2
            k_idx = 0
            for a in range(4):
                for b in range(a, 4):
                    row[_SUFF_ACT_COLS[k_idx]] = float(G2[a, b])
                    k_idx += 1
        else:
            for col_name in _SUFF_ACT_COLS:
                row[col_name] = 0.0

        # ===================================================================
        # MODULE M2: Reconstructed wear, physiological-state HR/Energy, bouts
        # ===================================================================
        row["daily_m2_wear_minutes"] = wear_min
        row["daily_m2_wake_wear_minutes"] = wake_wear_min
        row["daily_m2_night_wear_minutes"] = night_wear_min

        if has_ws:
            w_wake_sed = wake_wear & np.isfinite(ws[360:1320]) & (ws[360:1320] == 0.0)
            w_sed_m = float(w_wake_sed.sum())
            row["daily_m2_true_watch_wake_sed_min"] = w_sed_m
            row["daily_m2_true_watch_wake_sed_frac"] = (
                w_sed_m / wake_wear_min if wake_wear_min >= 60.0 else math.nan
            )
            row["daily_m2_watch_active_frac_wear"] = (
                float((wear & ws_act_mask).sum()) / wear_min if wear_min >= 60.0 else math.nan
            )
            nb, ml, xl, f30, f60 = _bout_stats_1d(w_wake_sed)
            row["daily_m2_watch_sed_n_bouts"] = nb
            row["daily_m2_watch_sed_mean_bout"] = ml
            row["daily_m2_watch_sed_max_bout"] = xl
            row["daily_m2_watch_sed_frac_ge30"] = f30
            row["daily_m2_watch_sed_frac_ge60"] = f60
            anb, aml, axl, ag10 = _active_bout_stats_1d(wear & ws_act_mask)
            row["daily_m2_watch_act_n_bouts"] = anb
            row["daily_m2_watch_act_mean_bout"] = aml
            row["daily_m2_watch_act_max_bout"] = axl
            row["daily_m2_watch_act_n_ge10"] = ag10
        else:
            for k in (
                "daily_m2_true_watch_wake_sed_min",
                "daily_m2_true_watch_wake_sed_frac",
                "daily_m2_watch_active_frac_wear",
                "daily_m2_watch_sed_n_bouts",
                "daily_m2_watch_sed_mean_bout",
                "daily_m2_watch_sed_max_bout",
                "daily_m2_watch_sed_frac_ge30",
                "daily_m2_watch_sed_frac_ge60",
                "daily_m2_watch_act_n_bouts",
                "daily_m2_watch_act_mean_bout",
                "daily_m2_watch_act_max_bout",
                "daily_m2_watch_act_n_ge10",
            ):
                row[k] = math.nan

        if ip_s_fin.any():
            ip_wake_sed = wake_wear & np.isfinite(ip_s[360:1320]) & (ip_s[360:1320] == 0.0)
            ip_sed_m = float(ip_wake_sed.sum())
            row["daily_m2_true_iphone_wake_sed_min"] = ip_sed_m
            row["daily_m2_true_iphone_wake_sed_frac"] = (
                ip_sed_m / wake_wear_min if wake_wear_min >= 60.0 else math.nan
            )
            row["daily_m2_iphone_active_frac_wear"] = (
                float((wear & ip_act_mask).sum()) / wear_min if wear_min >= 60.0 else math.nan
            )
            nb, ml, xl, f30, _ = _bout_stats_1d(ip_wake_sed)
            row["daily_m2_iphone_sed_mean_bout"] = ml
            row["daily_m2_iphone_sed_max_bout"] = xl
            row["daily_m2_iphone_sed_frac_ge30"] = f30
            anb, aml, axl, ag10 = _active_bout_stats_1d(wear & ip_act_mask)
            row["daily_m2_iphone_act_n_bouts"] = anb
            row["daily_m2_iphone_act_max_bout"] = axl
            row["daily_m2_iphone_act_n_ge10"] = ag10
        else:
            for k in (
                "daily_m2_true_iphone_wake_sed_min",
                "daily_m2_true_iphone_wake_sed_frac",
                "daily_m2_iphone_active_frac_wear",
                "daily_m2_iphone_sed_mean_bout",
                "daily_m2_iphone_sed_max_bout",
                "daily_m2_iphone_sed_frac_ge30",
                "daily_m2_iphone_act_n_bouts",
                "daily_m2_iphone_act_max_bout",
                "daily_m2_iphone_act_n_ge10",
            ):
                row[k] = math.nan

        # True physiological-state HR & energy stratification
        asleep_flag = slp_fin & (slp > 0.5)
        roll5_ws = _rolling_sum_5(ws) if has_ws else np.full(MINUTES_PER_DAY, np.nan)
        awake_rest_mask = wear & (~asleep_flag) & (~any_wk) & (
            (ws_fin & (roll5_ws == 0.0)) if has_ws else (ip_s_fin & (_rolling_sum_5(ip_s) == 0.0))
        )
        light_mask = wear & (~asleep_flag) & (~any_wk) & ws_fin & (ws > 0.0) & (ws < 40.0)
        mvpa_mask = wear & ((ws_fin & (ws >= 40.0)) | any_wk)

        hr_asleep = hr[hr_valid & asleep_flag]
        hr_rest_aw = hr[hr_valid & awake_rest_mask]
        hr_light = hr[hr_valid & light_mask]
        hr_mvpa = hr[hr_valid & mvpa_mask]
        hr_wk = hr[hr_valid & any_wk]

        row["daily_m2_hr_asleep_p50"] = _safe_median(hr_asleep)
        row["daily_m2_hr_asleep_p10"] = _safe_quantiles(hr_asleep, (0.10,))[0]
        row["daily_m2_hr_asleep_std"] = float(np.std(hr_asleep)) if hr_asleep.size >= 3 else math.nan

        hr_rest_p50 = _safe_median(hr_rest_aw)
        row["daily_m2_hr_rest_awake_p50"] = hr_rest_p50
        row["daily_m2_hr_rest_awake_p10"] = _safe_quantiles(hr_rest_aw, (0.10,))[0]
        row["daily_m2_hr_rest_awake_std"] = (
            float(np.std(hr_rest_aw)) if hr_rest_aw.size >= 3 else math.nan
        )

        row["daily_m2_hr_light_p50"] = _safe_median(hr_light)
        hr_mvpa_p50 = _safe_median(hr_mvpa)
        row["daily_m2_hr_mvpa_p50"] = hr_mvpa_p50
        row["daily_m2_hr_mvpa_p90"] = _safe_quantiles(hr_mvpa, (0.90,))[0]
        row["daily_m2_hr_workout_p50"] = _safe_median(hr_wk)
        row["daily_m2_hr_workout_p90"] = _safe_quantiles(hr_wk, (0.90,))[0]

        # Energy by physiological state
        row["daily_m2_energy_asleep_p50"] = _safe_median(we[we_fin & asleep_flag])
        row["daily_m2_energy_rest_awake_p50"] = _safe_median(we[we_fin & awake_rest_mask])
        row["daily_m2_energy_light_p50"] = _safe_median(we[we_fin & light_mask])
        row["daily_m2_energy_mvpa_p50"] = _safe_median(we[we_fin & mvpa_mask])
        row["daily_m2_energy_workout_p50"] = _safe_median(we[we_fin & any_wk])

        # Nocturnal HR dipping & cardiovascular reserve
        hr_asl_p50 = row["daily_m2_hr_asleep_p50"]
        if math.isfinite(hr_rest_p50) and math.isfinite(hr_asl_p50) and hr_rest_p50 > 0:
            row["daily_m2_hr_dip_awake_minus_asleep"] = hr_rest_p50 - hr_asl_p50
            row["daily_m2_hr_dip_ratio"] = (hr_rest_p50 - hr_asl_p50) / hr_rest_p50
        else:
            row["daily_m2_hr_dip_awake_minus_asleep"] = math.nan
            row["daily_m2_hr_dip_ratio"] = math.nan

        row["daily_m2_hr_chronotropic_mvpa"] = (
            hr_mvpa_p50 - hr_rest_p50
            if (math.isfinite(hr_mvpa_p50) and math.isfinite(hr_rest_p50))
            else math.nan
        )

        # Rich daily HR distribution
        if hr_vals_all.size >= 5:
            q10, q25, q75, q90, q95, q99 = _safe_quantiles(
                hr_vals_all, (0.10, 0.25, 0.75, 0.90, 0.95, 0.99)
            )
            row["daily_m2_hr_p10"] = q10
            row["daily_m2_hr_p25"] = q25
            row["daily_m2_hr_p75"] = q75
            row["daily_m2_hr_p90"] = q90
            row["daily_m2_hr_p99"] = q99
            hr_mean = float(hr_vals_all.mean())
            hr_d = hr_vals_all - hr_mean
            hr_var = float(np.dot(hr_d, hr_d) / hr_vals_all.size)
            hr_std = math.sqrt(hr_var)
            row["daily_m2_hr_std"] = hr_std
            row["daily_m2_hr_skew"] = (
                float(np.mean(hr_d * hr_d * hr_d) / (hr_std * hr_var)) if hr_std > 1e-6 else 0.0
            )
            row["daily_m2_hr_reserve_p95"] = (
                q95 - hr_rest_p50 if math.isfinite(hr_rest_p50) else math.nan
            )
        else:
            for k in (
                "daily_m2_hr_p10",
                "daily_m2_hr_p25",
                "daily_m2_hr_p75",
                "daily_m2_hr_p90",
                "daily_m2_hr_p99",
                "daily_m2_hr_std",
                "daily_m2_hr_skew",
                "daily_m2_hr_reserve_p95",
            ):
                row[k] = math.nan

        # Sleep continuity bouts
        if has_slp:
            snb, sml, sxl, _ = _active_bout_stats_1d(asleep_flag)
            row["daily_m2_sleep_n_bouts"] = snb
            row["daily_m2_sleep_max_bout"] = sxl
            inb_sum = float(np.nansum(inb)) if np.isfinite(inb).any() else math.nan
            slp_sum = float(np.nansum(slp))
            row["daily_m2_sleep_waso_ratio"] = (
                float(np.clip((inb_sum - slp_sum) / inb_sum, 0.0, 1.0))
                if (math.isfinite(inb_sum) and inb_sum >= 60.0)
                else math.nan
            )
        else:
            row["daily_m2_sleep_n_bouts"] = math.nan
            row["daily_m2_sleep_max_bout"] = math.nan
            row["daily_m2_sleep_waso_ratio"] = math.nan

        # ===================================================================
        # MODULE M3: Circular circadian/sleep + intra-day temporal dynamics
        # ===================================================================
        if has_slp:
            c_m = float(_COS_1440[asleep_flag].mean())
            s_m = float(_SIN_1440[asleep_flag].mean())
            r_len = math.hypot(c_m, s_m)
            row["daily_m3_sleep_mid_cos"] = c_m
            row["daily_m3_sleep_mid_sin"] = s_m
            row["daily_m3_sleep_consolidation_R"] = r_len
            # Noon-to-noon shifted sleep onset/offset/midpoint (avoids midnight wrap bug!)
            sh_idx = _SHIFTED_NOON_IDX[asleep_flag]
            row["daily_m3_sleep_onset_noon_min"] = float(sh_idx.min())
            row["daily_m3_sleep_offset_noon_min"] = float(sh_idx.max())
            row["daily_m3_sleep_mid_noon_min"] = float(np.median(sh_idx))
        else:
            row["daily_m3_sleep_mid_cos"] = math.nan
            row["daily_m3_sleep_mid_sin"] = math.nan
            row["daily_m3_sleep_consolidation_R"] = math.nan
            row["daily_m3_sleep_onset_noon_min"] = math.nan
            row["daily_m3_sleep_offset_noon_min"] = math.nan
            row["daily_m3_sleep_mid_noon_min"] = math.nan

        # Circular activity & HR centers of mass
        for sig_name, arr_sig, fin_sig in (
            ("watch_steps", ws, ws_fin & (ws > 0.0)),
            ("watch_energy", we, we_fin & (we > 0.0)),
            ("iphone_steps", ip_s, ip_s_fin & (ip_s > 0.0)),
            ("watch_hr", hr, hr_valid),
        ):
            if fin_sig.any():
                w_vec = arr_sig[fin_sig]
                w_tot = float(w_vec.sum())
                if w_tot > 0.0:
                    cm = float(np.dot(w_vec, _COS_1440[fin_sig]) / w_tot)
                    sm = float(np.dot(w_vec, _SIN_1440[fin_sig]) / w_tot)
                    row[f"daily_m3_{sig_name}_circ_cos"] = cm
                    row[f"daily_m3_{sig_name}_circ_sin"] = sm
                    row[f"daily_m3_{sig_name}_circ_R"] = math.hypot(cm, sm)
                else:
                    row[f"daily_m3_{sig_name}_circ_cos"] = math.nan
                    row[f"daily_m3_{sig_name}_circ_sin"] = math.nan
                    row[f"daily_m3_{sig_name}_circ_R"] = math.nan
            else:
                row[f"daily_m3_{sig_name}_circ_cos"] = math.nan
                row[f"daily_m3_{sig_name}_circ_sin"] = math.nan
                row[f"daily_m3_{sig_name}_circ_R"] = math.nan

        # Intra-day minute-level autocorrelations (works even for 1-day users!)
        for sig_name, arr_sig, has_sig, fin_sig in (
            ("watch_steps", ws, has_ws, wear & ws_fin),
            ("watch_energy", we, has_we, wear & we_fin),
            ("iphone_steps", ip_s, bool(ip_s_fin.any()), wear & ip_s_fin),
        ):
            if has_sig:
                for lag in (1, 5, 15, 60):
                    row[f"daily_m3_{sig_name}_ac_lag{lag}"] = _autocorr_masked(arr_sig, fin_sig, lag)
                row[f"daily_m3_{sig_name}_iv_15m"] = _iv_binned(arr_sig, wear, 15)
                row[f"daily_m3_{sig_name}_iv_60m"] = _iv_binned(arr_sig, wear, 60)
            else:
                for lag in (1, 5, 15, 60):
                    row[f"daily_m3_{sig_name}_ac_lag{lag}"] = math.nan
                row[f"daily_m3_{sig_name}_iv_15m"] = math.nan
                row[f"daily_m3_{sig_name}_iv_60m"] = math.nan

        # Intra-day minute-level lagged cross-correlations
        if has_hr and has_ws:
            for lag in (0, 1, 2):
                if lag == 0:
                    mm = ws_fin & hr_valid
                    row["daily_m3_cc_steps_hr_lag0"] = _safe_corr(ws[mm], hr[mm], min_n=10)
                else:
                    mm = ws_fin[:-lag] & hr_valid[lag:]
                    row[f"daily_m3_cc_steps_hr_lag{lag}"] = _safe_corr(
                        ws[:-lag][mm], hr[lag:][mm], min_n=10
                    )
        else:
            row["daily_m3_cc_steps_hr_lag0"] = math.nan
            row["daily_m3_cc_steps_hr_lag1"] = math.nan
            row["daily_m3_cc_steps_hr_lag2"] = math.nan
        if has_hr and has_we:
            for lag in (0, 1):
                if lag == 0:
                    mm = we_fin & hr_valid
                    row["daily_m3_cc_energy_hr_lag0"] = _safe_corr(we[mm], hr[mm], min_n=10)
                else:
                    mm = we_fin[:-lag] & hr_valid[lag:]
                    row[f"daily_m3_cc_energy_hr_lag{lag}"] = _safe_corr(
                        we[:-lag][mm], hr[lag:][mm], min_n=10
                    )
        else:
            row["daily_m3_cc_energy_hr_lag0"] = math.nan
            row["daily_m3_cc_energy_hr_lag1"] = math.nan
        if has_ws and has_we:
            mm_se = wear & ws_fin & we_fin
            row["daily_m3_cc_steps_energy_lag0"] = _safe_corr(ws[mm_se], we[mm_se], min_n=20)
        else:
            row["daily_m3_cc_steps_energy_lag0"] = math.nan

        # Keep clean daily scalar copies for pairwise cross-day dynamics in M3
        row["_daily_ws_sum"] = ws_sum
        row["_daily_we_sum"] = we_sum
        row["_daily_ip_s_sum"] = ip_s_sum
        row["_daily_hr_med"] = _safe_median(hr_vals_all)
        row["_daily_slp_min"] = float(np.nansum(slp)) if has_slp else math.nan
        row["_daily_wk_min"] = float(np.nansum(np.nan_to_num(w_block, nan=0.0)))

        rows.append(row)

    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pooled OLS solver & V2 user-level aggregation
# ---------------------------------------------------------------------------


def _solve_ols_from_gram(
    G: np.ndarray, x_idx: list[int], y_idx: int, ref_x: np.ndarray | None = None, min_n: float = 15.0
) -> tuple[np.ndarray, float, float, float]:
    """Solve ridge-stabilized OLS from sufficient Gram matrix G = [1, ...]^T [1, ...].

    Returns `(beta, r2, rmse, pred_ref)`.
    """
    n_obs = float(G[0, 0])
    p = len(x_idx)
    if n_obs < min_n:
        return np.full(p, np.nan), math.nan, math.nan, math.nan
    XtX = G[np.ix_(x_idx, x_idx)].astype(np.float64).copy()
    Xty = G[x_idx, y_idx].astype(np.float64)
    yty = float(G[y_idx, y_idx])
    y_sum = float(G[0, y_idx])

    # Tiny relative ridge on non-intercept slopes for numerical conditioning
    for k in range(1, p):
        XtX[k, k] += max(1e-6, 1e-6 * abs(XtX[k, k]))
    try:
        beta = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        return np.full(p, np.nan), math.nan, math.nan, math.nan

    # SSE = y^T y - 2 beta^T X^T y + beta^T X^T X beta (use unregularized XtX for SSE)
    XtX_raw = G[np.ix_(x_idx, x_idx)].astype(np.float64)
    sse = max(0.0, yty - 2.0 * float(beta @ Xty) + float(beta @ XtX_raw @ beta))
    sst = max(0.0, yty - (y_sum * y_sum) / n_obs)
    r2 = float(np.clip(1.0 - sse / sst, -1.0, 1.0)) if sst > 1e-12 else math.nan
    rmse = math.sqrt(sse / n_obs)
    pred_ref = float(beta @ ref_x) if ref_x is not None else math.nan
    return beta, r2, rmse, pred_ref


def _gram_from_row(vals: list[float], dim: int) -> np.ndarray:
    G = np.zeros((dim, dim), dtype=np.float64)
    k = 0
    for a in range(dim):
        for b in range(a, dim):
            G[a, b] = vals[k]
            G[b, a] = vals[k]
            k += 1
    return G


def _build_pooled_ols_user_features(v2_daily: pl.DataFrame) -> pl.DataFrame:
    """Sum daily sufficient Gram matrices per user -> exact minute-level user OLS features."""
    sum_exprs = [pl.col(c).sum().alias(c) for c in (_SUFF_HR_COLS + _SUFF_ACT_COLS)]
    agg = v2_daily.lazy().group_by("user_id").agg(sum_exprs).collect()

    out_rows: list[dict[str, float | str]] = []
    for rec in agg.iter_rows(named=True):
        row: dict[str, float | str] = {"user_id": rec["user_id"]}

        # Group A: [1(0), steps(1), dist(2), hr(3), energy(4)]
        G_hr = _gram_from_row([float(rec[c] or 0.0) for c in _SUFF_HR_COLS], 5)

        # 1A: energy ~ 1 + steps + dist + hr
        b, r2, rmse, pred_walk = _solve_ols_from_gram(
            G_hr, [0, 1, 2, 3], 4, ref_x=np.array([1.0, 80.0, 60.0, 110.0]), min_n=20.0
        )
        pred_rest = float(b @ np.array([1.0, 0.0, 0.0, 65.0])) if np.all(np.isfinite(b)) else math.nan
        row["m1_ols_e_sdh_intercept"] = float(b[0])
        row["m1_ols_e_sdh_b_steps"] = float(b[1])
        row["m1_ols_e_sdh_b_dist"] = float(b[2])
        row["m1_ols_e_sdh_b_hr"] = float(b[3])
        row["m1_ols_e_sdh_r2"] = r2
        row["m1_ols_e_sdh_rmse"] = rmse
        row["m1_ols_e_sdh_pred_walk"] = pred_walk
        row["m1_ols_e_sdh_pred_rest"] = pred_rest

        # 1C: hr ~ 1 + steps + energy
        b2, r2_2, rmse_2, pred_hr_act = _solve_ols_from_gram(
            G_hr, [0, 1, 4], 3, ref_x=np.array([1.0, 80.0, 5000.0]), min_n=20.0
        )
        row["m1_ols_hr_se_intercept"] = float(b2[0])
        row["m1_ols_hr_se_b_steps"] = float(b2[1])
        row["m1_ols_hr_se_b_energy"] = float(b2[2])
        row["m1_ols_hr_se_r2"] = r2_2
        row["m1_ols_hr_se_rmse"] = rmse_2
        row["m1_ols_hr_se_pred_active"] = pred_hr_act

        # 1D: Simple bivariate slopes (hr ~ 1 + steps; energy ~ 1 + hr)
        b_hs, r2_hs, _, pred_hs80 = _solve_ols_from_gram(
            G_hr, [0, 1], 3, ref_x=np.array([1.0, 80.0]), min_n=15.0
        )
        row["m1_ols_hr_s_intercept"] = float(b_hs[0])
        row["m1_ols_hr_s_slope"] = float(b_hs[1])
        row["m1_ols_hr_s_r2"] = r2_hs
        row["m1_ols_hr_s_pred80"] = pred_hs80

        b_eh, r2_eh, _, pred_eh100 = _solve_ols_from_gram(
            G_hr, [0, 3], 4, ref_x=np.array([1.0, 100.0]), min_n=15.0
        )
        row["m1_ols_e_h_intercept"] = float(b_eh[0])
        row["m1_ols_e_h_slope"] = float(b_eh[1])
        row["m1_ols_e_h_r2"] = r2_eh
        row["m1_ols_e_h_pred100"] = pred_eh100

        # Group B: dense active watch minutes [1(0), steps(1), dist(2), energy(3)]
        G_act = _gram_from_row([float(rec[c] or 0.0) for c in _SUFF_ACT_COLS], 4)
        b_act, r2_act, rmse_act, pred_act_walk = _solve_ols_from_gram(
            G_act, [0, 1, 2], 3, ref_x=np.array([1.0, 80.0, 60.0]), min_n=20.0
        )
        row["m1_ols_act_e_sd_intercept"] = float(b_act[0])
        row["m1_ols_act_e_sd_b_steps"] = float(b_act[1])
        row["m1_ols_act_e_sd_b_dist"] = float(b_act[2])
        row["m1_ols_act_e_sd_r2"] = r2_act
        row["m1_ols_act_e_sd_rmse"] = rmse_act
        row["m1_ols_act_e_sd_pred_walk"] = pred_act_walk

        b_as, r2_as, _, pred_as80 = _solve_ols_from_gram(
            G_act, [0, 1], 3, ref_x=np.array([1.0, 80.0]), min_n=15.0
        )
        row["m1_ols_act_e_s_intercept"] = float(b_as[0])
        row["m1_ols_act_e_s_slope"] = float(b_as[1])
        row["m1_ols_act_e_s_r2"] = r2_as
        row["m1_ols_act_e_s_pred80"] = pred_as80

        out_rows.append(row)

    return pl.DataFrame(out_rows)


def _build_m3_pairwise_crossday_features(v2_daily: pl.DataFrame) -> pl.DataFrame:
    """Pairwise short-history cross-day correlations (n >= 5) & lag-1 AC / CV (n >= 3)."""
    cols = [
        "user_id",
        "date",
        "_daily_ws_sum",
        "_daily_we_sum",
        "_daily_ip_s_sum",
        "_daily_hr_med",
        "_daily_slp_min",
        "_daily_wk_min",
        "daily_m2_hr_rest_awake_p50",
        "daily_m1_energy_per_step",
    ]
    sub = v2_daily.select(cols).sort(["user_id", "date"])
    pairs = [
        ("ws_hrrest", "_daily_ws_sum", "daily_m2_hr_rest_awake_p50"),
        ("ws_we", "_daily_ws_sum", "_daily_we_sum"),
        ("we_hrmed", "_daily_we_sum", "_daily_hr_med"),
        ("ws_slp", "_daily_ws_sum", "_daily_slp_min"),
        ("hrrest_slp", "daily_m2_hr_rest_awake_p50", "_daily_slp_min"),
        ("wk_hrrest", "_daily_wk_min", "daily_m2_hr_rest_awake_p50"),
        ("ips_slp", "_daily_ip_s_sum", "_daily_slp_min"),
    ]
    ac_cols = [
        ("ws", "_daily_ws_sum"),
        ("we", "_daily_we_sum"),
        ("ips", "_daily_ip_s_sum"),
        ("hrmed", "_daily_hr_med"),
        ("hrrest", "daily_m2_hr_rest_awake_p50"),
        ("slp", "_daily_slp_min"),
        ("eps", "daily_m1_energy_per_step"),
    ]

    out_rows: list[dict[str, float | str]] = []
    # Partition by user_id (already sorted)
    for (uid,), grp in sub.group_by("user_id", maintain_order=True):
        row: dict[str, float | str] = {"user_id": str(uid)}
        arrs = {c: grp[c].to_numpy().astype(np.float64) for c in cols[2:]}
        for pname, ca, cb in pairs:
            a, b = arrs[ca], arrs[cb]
            m = np.isfinite(a) & np.isfinite(b)
            row[f"m3_pair_corr_{pname}"] = _safe_corr(a[m], b[m], min_n=5)
        for sname, c in ac_cols:
            v = arrs[c]
            v = v[np.isfinite(v)]
            if v.size >= 3:
                med = float(np.median(v))
                iqr = float(np.quantile(v, 0.75) - np.quantile(v, 0.25))
                row[f"m3_xday_norm_iqr_{sname}"] = iqr / (abs(med) + 1e-3)
                row[f"m3_xday_cv_{sname}"] = float(np.std(v)) / (abs(float(np.mean(v))) + 1e-3)
                row[f"m3_xday_ac1_{sname}"] = _safe_corr(v[:-1], v[1:], min_n=3)
            else:
                row[f"m3_xday_norm_iqr_{sname}"] = math.nan
                row[f"m3_xday_cv_{sname}"] = math.nan
                row[f"m3_xday_ac1_{sname}"] = math.nan
        out_rows.append(row)
    return pl.DataFrame(out_rows)


def aggregate_v2_daily_to_user(v2_daily: pl.DataFrame) -> pl.DataFrame:
    """Aggregate V2 daily features into clean user-level M1/M2/M3 feature table."""
    # 1. Availability fractions (mean of 0/1 flags -> [0, 1], non-leaking)
    frac_flags = [
        ("daily_m1_has_watch_hr", "m1_frac_days_watch_hr"),
        ("daily_m1_has_watch_steps", "m1_frac_days_watch_steps"),
        ("daily_m1_has_watch_energy", "m1_frac_days_watch_energy"),
        ("daily_m1_has_sleep", "m1_frac_days_sleep"),
        ("daily_m1_has_flights", "m1_frac_days_flights"),
        ("daily_m1_has_workout", "m1_frac_days_workout"),
    ]
    exprs: list[pl.Expr] = [pl.col(src).mean().alias(dst) for src, dst in frac_flags]

    # 2. All daily_m1_*, daily_m2_*, daily_m3_* continuous columns -> median (+ IQR for key metrics)
    iqr_keys = {
        "daily_m1_energy_per_step",
        "daily_m1_energy_per_dist",
        "daily_m1_min_e_per_step_p50",
        "daily_m1_min_hros_p50",
        "daily_m1_watch_stride_p50",
        "daily_m1_iphone_stride_p50",
        "daily_m2_wear_minutes",
        "daily_m2_true_watch_wake_sed_frac",
        "daily_m2_true_iphone_wake_sed_frac",
        "daily_m2_hr_asleep_p50",
        "daily_m2_hr_rest_awake_p50",
        "daily_m2_hr_mvpa_p50",
        "daily_m2_hr_dip_awake_minus_asleep",
        "daily_m2_hr_std",
        "daily_m3_sleep_onset_noon_min",
        "daily_m3_sleep_offset_noon_min",
        "daily_m3_sleep_mid_noon_min",
    }
    flag_set = {src for src, _ in frac_flags}
    for col in v2_daily.columns:
        if col in flag_set or not col.startswith(("daily_m1_", "daily_m2_", "daily_m3_")):
            continue
        base = col.removeprefix("daily_")
        c_clean = pl.col(col).fill_nan(None)
        exprs.append(c_clean.median().alias(f"{base}_p50"))
        if col in iqr_keys:
            exprs.append((c_clean.quantile(0.75) - c_clean.quantile(0.25)).alias(f"{base}_iqr"))

    # 3. User-level circular consistency R across days (mean cos, mean sin -> hypot)
    for stem in (
        "m3_sleep_mid",
        "m3_watch_steps_circ",
        "m3_watch_energy_circ",
        "m3_iphone_steps_circ",
        "m3_watch_hr_circ",
    ):
        c_cos = pl.col(f"daily_{stem}_cos").fill_nan(None).mean()
        c_sin = pl.col(f"daily_{stem}_sin").fill_nan(None).mean()
        exprs.append((c_cos.pow(2) + c_sin.pow(2)).sqrt().alias(f"{stem}_consistency_R"))

    base_df = v2_daily.lazy().group_by("user_id").agg(exprs).collect()
    ols_df = _build_pooled_ols_user_features(v2_daily)
    xday_df = _build_m3_pairwise_crossday_features(v2_daily)
    merged = base_df.join(ols_df, on="user_id", how="left").join(xday_df, on="user_id", how="left")
    return merged


# ---------------------------------------------------------------------------
# Wear-masked extended 24h profile curves + Train-only FPCA (Module M3)
# ---------------------------------------------------------------------------

_V2_CURVE_CHANNELS = (
    "watch_hr",
    "watch_steps",
    "watch_energy",
    "iphone_steps",
    "watch_distance",
    "sleep_asleep",
    "energy_per_step",
)


def _accumulate_v2_curves_shard(
    user_ids: list[str],
    clean_mat: np.ndarray,
    nonwear_mask: np.ndarray,
    v2_sums_96: dict[str, dict[str, np.ndarray]],
    v2_cnts_96: dict[str, dict[str, np.ndarray]],
    v2_hr_sum_1440: dict[str, np.ndarray],
    v2_hr_cnt_1440: dict[str, np.ndarray],
) -> None:
    """Accumulate wear-masked 15-min (96-bin) curves + 1440-min HR curve per user."""
    wear = ~nonwear_mask  # (N, 1440)
    uid_to_rows: dict[str, list[int]] = {}
    for idx, u in enumerate(user_ids):
        uid_to_rows.setdefault(u, []).append(idx)

    for uid, r_idx in uid_to_rows.items():
        ix = np.asarray(r_idx, dtype=np.int64)
        w = wear[ix]  # (k, 1440)
        sub = clean_mat[ix]  # (k, 19, 1440)

        # Full 1440-min wear-masked HR for cosinor
        hr = sub[:, WATCH_HR, :].astype(np.float64) * 60.0
        hr_v = w & np.isfinite(hr) & (hr > 0.0)
        if uid not in v2_hr_sum_1440:
            v2_hr_sum_1440[uid] = np.zeros(MINUTES_PER_DAY, dtype=np.float64)
            v2_hr_cnt_1440[uid] = np.zeros(MINUTES_PER_DAY, dtype=np.float64)
        v2_hr_sum_1440[uid] += np.where(hr_v, hr, 0.0).sum(axis=0)
        v2_hr_cnt_1440[uid] += hr_v.sum(axis=0)

        if uid not in v2_sums_96:
            v2_sums_96[uid] = {ch: np.zeros(_N_BINS_15M, dtype=np.float64) for ch in _V2_CURVE_CHANNELS}
            v2_cnts_96[uid] = {ch: np.zeros(_N_BINS_15M, dtype=np.float64) for ch in _V2_CURVE_CHANNELS}

        ws = sub[:, WATCH_STEPS, :].astype(np.float64)
        we = sub[:, WATCH_ENERGY, :].astype(np.float64)
        ip_s = sub[:, IPHONE_STEPS, :].astype(np.float64)
        wd = sub[:, WATCH_DISTANCE, :].astype(np.float64)
        slp = sub[:, SLEEP_ASLEEP, :].astype(np.float64)

        es_valid = w & np.isfinite(ws) & np.isfinite(we) & (ws >= 10.0) & (we > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            es_ratio = np.where(es_valid, np.clip(we / np.where(es_valid, ws, 1.0), 1.0, 500.0), 0.0)

        channel_specs = [
            ("watch_hr", hr, hr_v),
            ("watch_steps", ws, w & np.isfinite(ws)),
            ("watch_energy", we, w & np.isfinite(we)),
            ("iphone_steps", ip_s, w & np.isfinite(ip_s)),
            ("watch_distance", wd, w & np.isfinite(wd)),
            ("sleep_asleep", slp, np.isfinite(slp)),
            ("energy_per_step", es_ratio, es_valid),
        ]
        for ch_name, arr, vmask in channel_specs:
            vals_96 = np.where(vmask, arr, 0.0).reshape(len(ix), _N_BINS_15M, 15).sum(axis=(0, 2))
            cnts_96 = vmask.reshape(len(ix), _N_BINS_15M, 15).sum(axis=(0, 2)).astype(np.float64)
            v2_sums_96[uid][ch_name] += vals_96
            v2_cnts_96[uid][ch_name] += cnts_96


def build_v2_curve_features(
    v2_sums_96: dict[str, dict[str, np.ndarray]],
    v2_cnts_96: dict[str, dict[str, np.ndarray]],
    v2_hr_sum_1440: dict[str, np.ndarray],
    v2_hr_cnt_1440: dict[str, np.ndarray],
    train_users: set[str],
    n_components: int = 6,
) -> pl.DataFrame:
    """Build wear-masked 24h FPCA (train-only fit), HR cosinor, and 4h profile blocks (Module M3)."""
    uids = sorted(v2_sums_96.keys())
    n_users = len(uids)
    fit_mask = np.array([u in train_users for u in uids], dtype=bool)
    if not fit_mask.any():
        raise ValueError("No train users present in V2 curve accumulator")

    out_cols: dict[str, list] = {"user_id": uids}

    for ch_name in _V2_CURVE_CHANNELS:
        mat = np.full((n_users, _N_BINS_15M), np.nan, dtype=np.float64)
        for i, u in enumerate(uids):
            c = v2_cnts_96[u][ch_name]
            s = v2_sums_96[u][ch_name]
            ok = c > 0
            mat[i, ok] = s[ok] / c[ok]

        # Track whether user actually had observations for this channel
        obs_frac = np.isfinite(mat).mean(axis=1)
        if ch_name in ("sleep_asleep", "watch_hr"):
            # 6 four-hour block profiles (0-4, 4-8, 8-12, 12-16, 16-20, 20-24)
            for b in range(6):
                blk = mat[:, b * 16 : (b + 1) * 16]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out_cols[f"m3_prof_{ch_name}_blk{b}"] = np.nanmean(blk, axis=1).tolist()

        # Train-only bin-wise mean imputation -> Train-only PCA (sign-canonicalized)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            col_means = np.nanmean(mat[fit_mask], axis=0)
        col_means = np.where(np.isfinite(col_means), col_means, 0.0)
        filled = mat.copy()
        nan_m = np.isnan(filled)
        filled[nan_m] = np.take(col_means, np.where(nan_m)[1])

        k_eff = min(n_components, int(fit_mask.sum()), _N_BINS_15M)
        pca = PCA(n_components=k_eff, svd_solver="full", random_state=42)
        pca.fit(filled[fit_mask])
        scores = pca.transform(filled)
        for k in range(k_eff):
            comp = pca.components_[k]
            if comp[np.argmax(np.abs(comp))] < 0:
                scores[:, k] *= -1
            # Keep NaN for users with zero data on this channel so XGBoost treats missingness natively
            col_vals = np.where(obs_frac > 0.0, scores[:, k], np.nan)
            out_cols[f"m3_wfpca_{ch_name}_{k + 1}"] = col_vals.tolist()

    # Wear-masked 1440-min HR cosinor
    cos_keys = (
        "hr_cosinor_mesor",
        "hr_cosinor_amplitude",
        "hr_cosinor_acrophase",
        "hr_cosinor_r2",
        "hr_cosinor_amplitude_ratio",
    )
    for k in cos_keys:
        out_cols[f"m3_wm_{k}"] = []
    for u in uids:
        c = v2_hr_cnt_1440[u]
        s = v2_hr_sum_1440[u]
        avg = np.where(c > 0, s / np.maximum(c, 1.0), np.nan)
        res = _fit_cosinor(avg)
        for k in cos_keys:
            out_cols[f"m3_wm_{k}"].append(res[k] if res is not None else None)

    return pl.DataFrame(out_cols)


# ---------------------------------------------------------------------------
# Main single-pass orchestrator
# ---------------------------------------------------------------------------


# Worker-local globals for ProcessPoolExecutor (Windows spawn safe)
_WORKER_ELIGIBLE_KEYS: set[tuple[str, str]] | None = None
_WORKER_DAILY_EXTRACTORS = None


def _init_shard_worker(lookup_parquet: str, polars_threads: int) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(polars_threads)
    global _WORKER_ELIGIBLE_KEYS, _WORKER_DAILY_EXTRACTORS
    lk = pl.read_parquet(lookup_parquet, columns=["user_id", "date"])
    _WORKER_ELIGIBLE_KEYS = set(
        zip(
            lk["user_id"].cast(pl.Utf8).to_list(),
            lk["date"].cast(pl.Utf8).str.slice(0, 10).to_list(),
        )
    )
    _WORKER_DAILY_EXTRACTORS = get_all_daily_extractors()


def _process_single_shard(
    task: tuple[str, str, str, str, bool]
) -> tuple[str, int, bool]:
    """Process one Arrow shard into official daily chunk, V2 daily chunk, and curve partial."""
    arrow_str, off_chunk_str, v2_chunk_str, curve_partial_str, force = task
    arrow_file = Path(arrow_str)
    off_chunk_path = Path(off_chunk_str)
    v2_chunk_path = Path(v2_chunk_str)
    curve_partial_path = Path(curve_partial_str)
    empty_marker = curve_partial_path.with_suffix(".empty")

    if not force:
        if empty_marker.exists():
            return arrow_file.name, 0, True
        if off_chunk_path.exists() and v2_chunk_path.exists() and curve_partial_path.exists():
            return arrow_file.name, -1, True

    eligible_keys = _WORKER_ELIGIBLE_KEYS
    daily_extractors = _WORKER_DAILY_EXTRACTORS

    with pa.ipc.open_stream(arrow_file) as reader:
        tbl = reader.read_all()

    uids_all = tbl.column("user_id").to_pylist()
    dts_all = [str(d)[:10] for d in tbl.column("date").to_pylist()]
    elig_idx = [i for i, k in enumerate(zip(uids_all, dts_all)) if k in eligible_keys]
    if not elig_idx:
        empty_marker.write_text("empty", encoding="utf-8")
        del tbl
        return arrow_file.name, 0, False

    sub = tbl.take(elig_idx)
    del tbl
    n_el = sub.num_rows
    uids_el = [uids_all[i] for i in elig_idx]
    dts_el = [dts_all[i] for i in elig_idx]
    nw_total = sub.column("total_nonwear_minutes").to_numpy(zero_copy_only=False).astype(np.float32)

    val_arr = sub.column("values").combine_chunks()
    if hasattr(val_arr.type, "storage_type"):
        val_arr = val_arr.cast(val_arr.type.storage_type)
    raw_mat = val_arr.values.values.to_numpy(zero_copy_only=False).reshape(n_el, 19, MINUTES_PER_DAY)
    del sub, val_arr

    # 1a. Exact OFFICIAL curve partial (raw matrix BEFORE ZeroToNaN)
    uid_to_rows: dict[str, list[int]] = {}
    for i_r, u in enumerate(uids_el):
        uid_to_rows.setdefault(u, []).append(i_r)
    shard_uids = sorted(uid_to_rows.keys())
    n_su = len(shard_uids)
    off_curve_sums = np.zeros((n_su, 4, MINUTES_PER_DAY), dtype=np.float64)
    off_curve_cnts = np.zeros((n_su, 4, MINUTES_PER_DAY), dtype=np.float64)
    fpca_list = list(FPCA_CHANNELS.items())
    for ui, u in enumerate(shard_uids):
        ix = np.asarray(uid_to_rows[u], dtype=np.int64)
        for ci, (ch_idx, ch_info) in enumerate(fpca_list):
            cv = raw_mat[ix, ch_idx, :].astype(np.float64) * ch_info["scale"]
            vm = (np.isfinite(cv) & (cv > 0.0)) if ch_info["sparse_zeros"] else np.isfinite(cv)
            off_curve_sums[ui, ci] = np.where(vm, cv, 0.0).sum(axis=0)
            off_curve_cnts[ui, ci] = vm.sum(axis=0)

    # 1b. Exact minute-level nonwear mask + ZeroToNaN
    nonwear_mask = reconstruct_nonwear_mask(raw_mat)
    clean_mat = apply_zero_to_nan_numpy(raw_mat)
    del raw_mat

    # 1c. V2 wear-masked curve partial
    v2_s96_sh: dict[str, dict[str, np.ndarray]] = {}
    v2_c96_sh: dict[str, dict[str, np.ndarray]] = {}
    v2_hrs_sh: dict[str, np.ndarray] = {}
    v2_hrc_sh: dict[str, np.ndarray] = {}
    _accumulate_v2_curves_shard(
        uids_el, clean_mat, nonwear_mask, v2_s96_sh, v2_c96_sh, v2_hrs_sh, v2_hrc_sh
    )
    v2_s96_arr = np.zeros((n_su, len(_V2_CURVE_CHANNELS), _N_BINS_15M), dtype=np.float64)
    v2_c96_arr = np.zeros((n_su, len(_V2_CURVE_CHANNELS), _N_BINS_15M), dtype=np.float64)
    v2_hrs_arr = np.zeros((n_su, MINUTES_PER_DAY), dtype=np.float64)
    v2_hrc_arr = np.zeros((n_su, MINUTES_PER_DAY), dtype=np.float64)
    for ui, u in enumerate(shard_uids):
        v2_hrs_arr[ui] = v2_hrs_sh[u]
        v2_hrc_arr[ui] = v2_hrc_sh[u]
        for ci, cname in enumerate(_V2_CURVE_CHANNELS):
            v2_s96_arr[ui, ci] = v2_s96_sh[u][cname]
            v2_c96_arr[ui, ci] = v2_c96_sh[u][cname]
    np.savez_compressed(
        curve_partial_path,
        user_ids=np.array(shard_uids, dtype=object),
        off_sums=off_curve_sums,
        off_cnts=off_curve_cnts,
        v2_s96=v2_s96_arr,
        v2_c96=v2_c96_arr,
        v2_hrs=v2_hrs_arr,
        v2_hrc=v2_hrc_arr,
    )
    del off_curve_sums, off_curve_cnts, v2_s96_arr, v2_c96_arr, v2_hrs_arr, v2_hrc_arr

    # 1d. Official Polars daily extractors
    df_off = _build_official_polars_df(uids_el, dts_el, nw_total, clean_mat)
    df_off_daily = df_off.lazy().with_columns(daily_extractors).collect()
    keep_cols = [c for c in df_off_daily.columns if c not in ("data", "nonwear_vector", "timestamp")]
    df_off_daily.select(keep_cols).write_parquet(off_chunk_path)
    del df_off, df_off_daily

    # 1e. V2 NumPy daily extractors
    df_v2_daily = extract_v2_daily_numpy(uids_el, dts_el, clean_mat, nonwear_mask)
    df_v2_daily.write_parquet(v2_chunk_path)
    del df_v2_daily, clean_mat, nonwear_mask
    return arrow_file.name, n_el, False


def _arima_cc_batch_worker(batch_bytes: bytes) -> bytes:
    """Run exact upstream `extract_arima_cc_for_user` on a partition of users (BLAS=1)."""
    import io
    from downstream_evaluation.models.xgboost.signal_features import extract_arima_cc_for_user

    with threadpool_limits(limits=1):
        sub_df = pl.read_ipc(io.BytesIO(batch_bytes))
        res = sub_df.group_by("user_id", maintain_order=True).map_groups(extract_arima_cc_for_user)
        buf = io.BytesIO()
        res.write_ipc(buf)
        return buf.getvalue()


def _build_official_day_dynamics_parallel(
    checkpoint_dir: Path, output_path: Path, workers: int
) -> pl.DataFrame:
    """Bit-identical parallelized wrapper around upstream `pipeline_day_dynamics`."""
    import io
    from downstream_evaluation.models.xgboost.signal_features import (
        SIGNAL_PROCESSING_METRICS,
        build_stat_expressions,
    )

    if workers <= 1:
        return build_signal_processing_features(checkpoint_dir=checkpoint_dir, output_path=output_path)

    chunk_files = sorted(checkpoint_dir.glob("*.parquet"))
    logger.info("Day-dynamics parallel (%d workers): loading %d daily chunks...", workers, len(chunk_files))
    daily_df = pl.concat([pl.read_parquet(f) for f in chunk_files])
    available = set(daily_df.columns)
    metrics_to_use = [m for m in SIGNAL_PROCESSING_METRICS if m in available]

    logger.info("Day-dynamics Phase 1 (stat, pure Polars)...")
    stat_df = daily_df.lazy().group_by("user_id").agg(build_stat_expressions(metrics_to_use)).collect()

    logger.info("Day-dynamics Phase 2 (ARIMA + CC, %d parallel workers, BLAS=1)...", workers)
    cols_p2 = ["user_id", "date"] + metrics_to_use
    p2_df = daily_df.select(cols_p2).sort("user_id", "date")
    del daily_df
    gc.collect()

    # Partition by unique user_id into ~workers*4 balanced chunks
    uids = p2_df["user_id"].unique(maintain_order=True).to_list()
    n_parts = min(len(uids), max(workers * 4, 1))
    uid_chunks = [set(uids[i::n_parts]) for i in range(n_parts)]
    payloads: list[bytes] = []
    for u_set in uid_chunks:
        part = p2_df.filter(pl.col("user_id").is_in(list(u_set)))
        buf = io.BytesIO()
        part.write_ipc(buf)
        payloads.append(buf.getvalue())
    del p2_df

    out_parts: list[pl.DataFrame] = []
    t_ar = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_arima_cc_batch_worker, p) for p in payloads]
        for k_done, fut in enumerate(as_completed(futs), 1):
            out_parts.append(pl.read_ipc(io.BytesIO(fut.result())))
            if k_done % max(1, len(futs) // 4) == 0 or k_done == len(futs):
                logger.info("  ARIMA/CC batches %d/%d done (%.1fs)", k_done, len(futs), time.time() - t_ar)

    arima_cc_df = pl.concat(out_parts, how="diagonal_relaxed")
    result = stat_df.join(arima_cc_df, on="user_id", how="left")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(output_path)
    logger.info("Wrote parallel day-dynamics features: %s -> %s", result.shape, output_path)
    return result


def run_extraction(
    data_dir: Path,
    out_dir: Path,
    *,
    max_shards: int | None = None,
    workers: int = 4,
    force: bool = False,
) -> dict:
    t0 = time.time()
    paths = _DatasetPaths.from_root(str(data_dir))
    arrow_dir = paths.daily_hf
    arrow_files = sorted(arrow_dir.glob("data-*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(f"No data-*.arrow shards found under {arrow_dir}")
    if max_shards is not None:
        arrow_files = arrow_files[:max_shards]

    lookup_path = Path(paths.root) / "processed" / lookup_filename("daily", full_history=True)
    lk = pl.read_parquet(lookup_path, columns=["user_id", "date"])
    eligible_keys = set(
        zip(
            lk["user_id"].cast(pl.Utf8).to_list(),
            lk["date"].cast(pl.Utf8).str.slice(0, 10).to_list(),
        )
    )
    train_users = {str(u) for u in load_split_file(paths.splits_file)["train"]}
    logger.info(
        "Single-pass extraction: %d shards | %d eligible cells | %d train users | workers=%d",
        len(arrow_files),
        len(eligible_keys),
        len(train_users),
        workers,
    )

    off_dir = out_dir / "official_features"
    off_ts_ckpt = off_dir / "timeseries_daily_chunks"
    v2_dir = out_dir / "v2_features"
    v2_daily_ckpt = v2_dir / "v2_daily_chunks"
    curve_ckpt_dir = out_dir / "curve_shard_partials"
    for d in (off_dir, off_ts_ckpt, v2_dir, v2_daily_ckpt, curve_ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            str(af),
            str(off_ts_ckpt / f"{af.parent.name}_{af.stem}.parquet"),
            str(v2_daily_ckpt / f"{af.stem}.parquet"),
            str(curve_ckpt_dir / f"{af.stem}.npz"),
            force,
        )
        for af in arrow_files
    ]

    # Pass 1: Parallel or sequential single-read shard extraction
    total_elig_rows = 0
    done_cnt = 0
    if workers <= 1:
        _init_shard_worker(str(lookup_path), polars_threads=8)
        for task in tasks:
            fname, n_el, skipped = _process_single_shard(task)
            done_cnt += 1
            if n_el > 0:
                total_elig_rows += n_el
            if done_cnt % 20 == 0 or done_cnt == len(tasks) or done_cnt <= 3:
                el = time.time() - t0
                eta = (len(tasks) - done_cnt) / max(done_cnt / max(el, 1e-6), 1e-6)
                logger.info(
                    "[%d/%d] %s | elig=%d | %.2fs/shard | elapsed=%.1fs | ETA=%.1fm",
                    done_cnt, len(tasks), fname, n_el, el / done_cnt, el, eta / 60.0,
                )
    else:
        p_threads = max(2, (os.cpu_count() or 8) // workers)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_shard_worker,
            initargs=(str(lookup_path), p_threads),
        ) as ex:
            futs = [ex.submit(_process_single_shard, t) for t in tasks]
            for fut in as_completed(futs):
                fname, n_el, skipped = fut.result()
                done_cnt += 1
                if n_el > 0:
                    total_elig_rows += n_el
                if done_cnt % 25 == 0 or done_cnt == len(tasks) or done_cnt <= 4:
                    el = time.time() - t0
                    eta = (len(tasks) - done_cnt) / max(done_cnt / max(el, 1e-6), 1e-6)
                    logger.info(
                        "[%d/%d] %s | elig=%d | %.2fs/shard | elapsed=%.1fs | ETA=%.1fm",
                        done_cnt, len(tasks), fname, n_el, el / done_cnt, el, eta / 60.0,
                    )

    shard_elapsed = time.time() - t0
    logger.info("Shard scan complete (%d shards) in %.1fs (%.1fm)", len(arrow_files), shard_elapsed, shard_elapsed / 60.0)

    # -----------------------------------------------------------------------
    # Pass 2: Assemble Official 495-feature tables (under BLAS=1 for parity)
    # -----------------------------------------------------------------------
    off_ts_out = off_dir / "pipeline_timeseries_user_features.parquet"
    off_dd_out = off_dir / "pipeline_day_dynamics_user_features.parquet"
    off_ca_out = off_dir / "pipeline_curve_analysis_user_features.parquet"
    off_ca_ckpt = off_dir / "curve_analysis_avg_curves.parquet"
    off_ca_marker = off_dir / "pipeline_curve_analysis_user_features.fitmeta.json"

    with threadpool_limits(limits=1):
        # 2a. Official timeseries user aggregation
        if force or not off_ts_out.exists():
            chunk_files = sorted(off_ts_ckpt.glob("*.parquet"))
            logger.info("Aggregating %d official timeseries daily chunks...", len(chunk_files))
            all_off_daily = pl.concat([pl.read_parquet(f) for f in chunk_files])
            off_user_ts = (
                all_off_daily.lazy()
                .group_by("user_id")
                .agg(pl.len().alias("total_days"), *get_all_user_aggregators())
                .collect()
            )
            off_user_ts.write_parquet(off_ts_out)
            logger.info("Wrote official timeseries features: %s -> %s", off_user_ts.shape, off_ts_out)
            del all_off_daily, off_user_ts
            gc.collect()

        # 2b. Official day-dynamics (140 stat + 126 ARIMA/CC, parallel per-user with BLAS=1)
        if force or not off_dd_out.exists():
            _build_official_day_dynamics_parallel(
                checkpoint_dir=off_ts_ckpt, output_path=off_dd_out, workers=max(1, workers)
            )
            gc.collect()

        # 2c. Merge curve partials -> Official curve-analysis + V2 wear-masked curves
        v2_curve_out = v2_dir / "v2_curve_user_features.parquet"
        if force or not off_ca_out.exists() or not off_ca_marker.exists() or not v2_curve_out.exists():
            logger.info("Merging curve partials across %d shards...", len(arrow_files))
            off_sums: dict[str, dict[int, np.ndarray]] = {}
            off_cnts: dict[str, dict[int, np.ndarray]] = {}
            v2_s96: dict[str, dict[str, np.ndarray]] = {}
            v2_c96: dict[str, dict[str, np.ndarray]] = {}
            v2_hrs: dict[str, np.ndarray] = {}
            v2_hrc: dict[str, np.ndarray] = {}
            fpca_keys = list(FPCA_CHANNELS.keys())

            for npz_p in sorted(curve_ckpt_dir.glob("*.npz")):
                z = np.load(npz_p, allow_pickle=True)
                s_uids = z["user_ids"]
                if len(s_uids) == 0:
                    continue
                os_a, oc_a = z["off_sums"], z["off_cnts"]
                vs_a, vc_a = z["v2_s96"], z["v2_c96"]
                vh_s, vh_c = z["v2_hrs"], z["v2_hrc"]
                for ui, u_raw in enumerate(s_uids):
                    u = str(u_raw)
                    if u not in off_sums:
                        off_sums[u] = {ch: np.zeros(MINUTES_PER_DAY, dtype=np.float64) for ch in fpca_keys}
                        off_cnts[u] = {ch: np.zeros(MINUTES_PER_DAY, dtype=np.float64) for ch in fpca_keys}
                        v2_s96[u] = {cn: np.zeros(_N_BINS_15M, dtype=np.float64) for cn in _V2_CURVE_CHANNELS}
                        v2_c96[u] = {cn: np.zeros(_N_BINS_15M, dtype=np.float64) for cn in _V2_CURVE_CHANNELS}
                        v2_hrs[u] = np.zeros(MINUTES_PER_DAY, dtype=np.float64)
                        v2_hrc[u] = np.zeros(MINUTES_PER_DAY, dtype=np.float64)
                    for ci, ch in enumerate(fpca_keys):
                        off_sums[u][ch] += os_a[ui, ci]
                        off_cnts[u][ch] += oc_a[ui, ci]
                    for ci, cn in enumerate(_V2_CURVE_CHANNELS):
                        v2_s96[u][cn] += vs_a[ui, ci]
                        v2_c96[u][cn] += vc_a[ui, ci]
                    v2_hrs[u] += vh_s[ui]
                    v2_hrc[u] += vh_c[ui]

            if force or not off_ca_out.exists() or not off_ca_marker.exists():
                curves_df = _compute_averaged_curves(off_sums, off_cnts)
                curves_df.write_parquet(off_ca_ckpt)
                del curves_df, off_sums, off_cnts
                gc.collect()
                logger.info("Running official curve analysis Phases B-D (train-only FPCA)...")
                build_curve_analysis_features(
                    arrow_dir=arrow_dir,
                    output_path=off_ca_out,
                    checkpoint_path=off_ca_ckpt,
                    eligible_keys=eligible_keys,
                    fit_user_ids=train_users,
                )
                off_ca_marker.write_text(
                    json.dumps({"fpca_fit_scope": "train", "n_train_users": len(train_users)}),
                    encoding="utf-8",
                )

            if force or not v2_curve_out.exists():
                logger.info("Building V2 wear-masked 24h profile & FPCA features...")
                v2_curve_df = build_v2_curve_features(
                    v2_s96, v2_c96, v2_hrs, v2_hrc, train_users=train_users, n_components=6
                )
                v2_curve_df.write_parquet(v2_curve_out)
                logger.info("Wrote V2 curve features: %s -> %s", v2_curve_df.shape, v2_curve_out)
                del v2_s96, v2_c96, v2_hrs, v2_hrc, v2_curve_df
                gc.collect()

        # 2d. Aggregate V2 daily chunks to user level
        v2_user_out = v2_dir / "v2_daily_agg_user_features.parquet"
        if force or not v2_user_out.exists():
            v2_files = sorted(v2_daily_ckpt.glob("*.parquet"))
            logger.info("Aggregating %d V2 daily chunks...", len(v2_files))
            all_v2_daily = pl.concat([pl.read_parquet(f) for f in v2_files])
            v2_user_df = aggregate_v2_daily_to_user(all_v2_daily)
            v2_user_df.write_parquet(v2_user_out)
            logger.info("Wrote V2 aggregated user features: %s -> %s", v2_user_df.shape, v2_user_out)
            del all_v2_daily, v2_user_df
            gc.collect()

    v2_agg = pl.read_parquet(v2_dir / "v2_daily_agg_user_features.parquet")
    v2_crv = pl.read_parquet(v2_dir / "v2_curve_user_features.parquet")
    v2_full = v2_agg.join(v2_crv, on="user_id", how="full", coalesce=True)
    v2_full_out = v2_dir / "v2_all_user_features.parquet"
    v2_full.write_parquet(v2_full_out)

    from downstream_evaluation.models.xgboost.model import load_handcrafted_features

    off_merged = load_handcrafted_features(off_dir)
    summary = {
        "n_shards": len(arrow_files),
        "workers": workers,
        "shard_scan_sec": round(shard_elapsed, 2),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "official_shape": list(off_merged.shape),
        "v2_shape": list(v2_full.shape),
        "v2_module_counts": {
            "m1": sum(1 for c in v2_full.columns if c.startswith("m1_")),
            "m2": sum(1 for c in v2_full.columns if c.startswith("m2_")),
            "m3": sum(1 for c in v2_full.columns if c.startswith("m3_")),
        },
    }
    (out_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Extraction finished: %s", json.dumps(summary))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-pass official + V2 feature extraction for OpenMHC Track 1")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "datasets" / "openmhc" / "data"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / ".local" / "openmhc-repro" / "xgb_opt"))
    ap.add_argument("--max-shards", type=int, default=None, help="Limit shards for smoke/parity tests")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes for shard scan & ARIMA")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_extraction(
        data_dir=Path(args.data_dir).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        max_shards=args.max_shards,
        workers=args.workers,
        force=args.force,
    )


if __name__ == "__main__":
    main()
