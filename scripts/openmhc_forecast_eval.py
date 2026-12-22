"""Paper-faithful, batched Track 2B (Forecasting) evaluator on OpenMHC Full.

Uses the exact official OpenMHC data loader, raw history_cf cache, window boundaries,
Seasonal-Naive NaN fallback, and per-user micro-pooled MAE / pooled binary AUROC+AUPRC
scoring schema (``PER_USER_METRICS_PARQUET_COLUMNS``).

Supports:
- ``seasonal_naive``
- PyPOTS release bundles (``dlinear``, ``mixlinear``, ``segrnn``) via batched ``model.predict``
- Chronos-2 pipelines (zero-shot or merged LoRA fine-tuned) via batched ``predict_quantiles``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENMHC_SRC = PROJECT_ROOT / "repos" / "openmhc" / "src"
if str(OPENMHC_SRC) not in sys.path:
    sys.path.insert(0, str(OPENMHC_SRC))

from forecasting_evaluation.config import DataConfig, FeaturesConfig, ForecastingConfig
from forecasting_evaluation.data.cache_bundle import prepare_history_cf_raw_cache_for_split
from forecasting_evaluation.data.data_loader import ForecastingDataLoader
from forecasting_evaluation.data.online_dataset import _resolve_window_hours
from forecasting_evaluation.data.standard_scaler import ChannelStandardScalerStats, load_stats_json
from forecasting_evaluation.metrics import metric_spec as _spec
from forecasting_evaluation.metrics.per_user_errors import (
    PER_USER_METRICS_PARQUET_COLUMNS,
    write_per_user_metrics_parquet,
)
from forecasting_evaluation.models.naive.seasonal_naive import SeasonalNaiveModel


def sha256_path(path: Path) -> str | None:
    if not path.exists():
        return None
    if path.is_file():
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    # directory: hash sorted file names + contents
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode("utf-8"))
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
    return h.hexdigest()


class BatchedPyPOTSForecaster:
    """Loads an OpenMHC PyPOTS forecasting release bundle with explicit device override."""

    def __init__(self, release_dir: Path, device: str = "xpu", batch_size: int = 256) -> None:
        self.release_dir = Path(release_dir)
        self.device = device
        self.batch_size = batch_size
        manifest = json.loads((self.release_dir / "openmhc_manifest.json").read_text(encoding="utf-8"))
        self.kind = str(manifest["kind"]).lower()
        tcfg = json.loads((self.release_dir / "training_config.json").read_text(encoding="utf-8"))
        self.tcfg = tcfg
        mcfg = tcfg["model"]
        self.n_steps = int(mcfg["n_steps"])
        self.n_pred_steps = int(mcfg["n_pred_steps"])
        self.n_features = int(mcfg["n_features"])
        self.offset = int(tcfg.get("forecasting", {}).get("daily_start_hour_offset", 0))

        uses_scaler = bool(tcfg.get("training", {}).get("whether_standardscaler", True))
        scaler_path = self.release_dir / "standard_scaler_stats.json"
        if uses_scaler and not scaler_path.exists():
            raise FileNotFoundError(f"Missing standard_scaler_stats.json in {self.release_dir}")
        self.scaler: ChannelStandardScalerStats | None = load_stats_json(scaler_path) if uses_scaler else None

        pypots_files = sorted(
            p for p in self.release_dir.rglob("*.pypots") if not p.name.startswith("events.out.tfevents")
        )
        if not pypots_files:
            raise FileNotFoundError(f"No .pypots file under {self.release_dir}")
        self.ckpt_file = pypots_files[0]

        from pypots.optim import Adam

        if self.kind == "dlinear":
            from pypots.forecasting import DLinear

            self._model = DLinear(
                n_steps=self.n_steps,
                n_features=self.n_features,
                n_pred_steps=self.n_pred_steps,
                n_pred_features=self.n_features,
                moving_avg_window_size=int(mcfg["moving_avg_window_size"]),
                individual=bool(mcfg.get("individual", False)),
                d_model=int(mcfg.get("d_model", 64)),
                batch_size=self.batch_size,
                optimizer=Adam(),
                device=self.device,
                saving_path=None,
            )
        elif self.kind == "mixlinear":
            from pypots.forecasting import MixLinear

            self._model = MixLinear(
                n_steps=self.n_steps,
                n_features=self.n_features,
                n_pred_steps=self.n_pred_steps,
                n_pred_features=self.n_features,
                period_len=int(mcfg["period_len"]),
                lpf=int(mcfg.get("lpf", 2)),
                alpha=float(mcfg.get("alpha", 0.5)),
                rank=int(mcfg.get("rank", 2)),
                batch_size=self.batch_size,
                optimizer=Adam(),
                device=self.device,
                saving_path=None,
            )
        elif self.kind == "segrnn":
            from pypots.forecasting import SegRNN

            self._model = SegRNN(
                n_steps=self.n_steps,
                n_features=self.n_features,
                n_pred_steps=self.n_pred_steps,
                n_pred_features=self.n_features,
                seg_len=int(mcfg["seg_len"]),
                d_model=int(mcfg.get("d_model", 64)),
                dropout=float(mcfg.get("dropout", 0.1)),
                batch_size=self.batch_size,
                optimizer=Adam(),
                device=self.device,
                saving_path=None,
            )
        else:
            raise ValueError(f"Unsupported PyPOTS kind: {self.kind}")

        self._model.load(str(self.ckpt_file))
        self._model.model.eval()
        # Precompute numpy mean/std matching ChannelStandardScalerStats.transform_history_cf
        if self.scaler is not None:
            self._mean = np.asarray(self.scaler.means, dtype=np.float32)[:, None]
            self._std = np.asarray(self.scaler.stds, dtype=np.float32)[:, None]
            self._std = np.where(self._std == 0.0, 1.0, self._std)
        else:
            self._mean = None
            self._std = None

    def predict_user_windows(
        self, history_cf: np.ndarray, window_end_hours: list[int], horizon: int
    ) -> np.ndarray:
        """Predict all windows for one user in a single batched call -> (W, C, H)."""
        assert horizon == self.n_pred_steps
        n_win = len(window_end_hours)
        if self._mean is not None and self._std is not None:
            scaled_cf = (history_cf - self._mean) / self._std
        else:
            scaled_cf = history_cf

        batch_x = np.full((n_win, self.n_steps, self.n_features), np.nan, dtype=np.float32)
        for idx, end_h in enumerate(window_end_hours):
            start_h = max(0, end_h - self.n_steps)
            seg = scaled_cf[:, start_h:end_h]  # (C, L)
            L = seg.shape[1]
            batch_x[idx, -L:, :] = seg.T

        # Call official PyPOTS predict directly on the whole batch
        res = self._model.predict({"X": batch_x})
        fc = res["forecasting"]
        if hasattr(fc, "detach"):
            fc = fc.detach().cpu().numpy()
        else:
            fc = np.asarray(fc, dtype=np.float32)
        # fc: (W, H, C) -> transpose to (W, C, H)
        preds = np.transpose(fc, (0, 2, 1)).astype(np.float32, copy=False)
        if self._mean is not None and self._std is not None:
            preds = preds * self._std[None, :, :] + self._mean[None, :, :]
        return preds


class BatchedChronos2Forecaster:
    """Loads Chronos-2 (base or merged LoRA FT) for batched XPU/CPU evaluation."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "xpu",
        torch_dtype: str = "float32",
        batch_size: int = 256,
        max_windows_per_call: int = 32,
        context_length_override: int | None = None,
    ) -> None:
        from chronos import Chronos2Pipeline

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        resolved_dtype = dtype_map[torch_dtype]
        self.device = device
        self.batch_size = int(batch_size)
        self.max_windows_per_call = int(max_windows_per_call)
        self.quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        p = Path(model_path)
        if p.is_dir() and (p / "openmhc_manifest.json").exists():
            m = json.loads((p / "openmhc_manifest.json").read_text(encoding="utf-8"))
            p = p / m["checkpoint"]
        self.model_path = str(p)
        self.pipeline: Chronos2Pipeline = Chronos2Pipeline.from_pretrained(
            self.model_path,
            device_map=device,
            dtype=resolved_dtype,
        )
        self.context_length = int(
            context_length_override
            if context_length_override is not None
            else self.pipeline.model_context_length
        )
        self.offset = 0

    def predict_user_windows(
        self, history_cf: np.ndarray, window_end_hours: list[int], horizon: int
    ) -> np.ndarray:
        """Predict all windows for one user using batched Chronos-2 predict_quantiles."""
        n_win = len(window_end_hours)
        out = np.empty((n_win, history_cf.shape[0], horizon), dtype=np.float32)
        for start in range(0, n_win, self.max_windows_per_call):
            chunk_ends = window_end_hours[start : start + self.max_windows_per_call]
            inputs = []
            for end_h in chunk_ends:
                s_h = max(0, end_h - self.context_length)
                inputs.append({"target": history_cf[:, s_h:end_h]})
            _q, mean_list = self.pipeline.predict_quantiles(
                inputs=inputs,
                prediction_length=horizon,
                quantile_levels=self.quantile_levels,
                batch_size=self.batch_size,
            )
            for j, m_tensor in enumerate(mean_list):
                out[start + j] = m_tensor.detach().cpu().float().numpy()
        return out


def compute_user_metrics_rows(
    *,
    model_name: str,
    user_id: str,
    preds_wch: np.ndarray,
    gt_wch: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute exact OpenMHC per-user continuous MAE and pooled binary AUROC+AUPRC rows."""
    rows: list[dict[str, Any]] = []
    # Continuous channels 0..6: micro-pooled MAE over all finite cells
    for ch in _spec.CONTINUOUS_CHANNELS:
        p = preds_wch[:, ch, :].astype(np.float64, copy=False).reshape(-1)
        g = gt_wch[:, ch, :].astype(np.float64, copy=False).reshape(-1)
        valid = np.isfinite(g) & np.isfinite(p)
        cnt = int(valid.sum())
        if cnt > 0:
            mae = float(np.abs(g[valid] - p[valid]).sum() / cnt)
            rows.append(
                {
                    "model": model_name,
                    "group": "continuous",
                    "metric": "mae",
                    "channel_idx": int(ch),
                    "channel_name": _spec.channel_label(ch),
                    "user_id": user_id,
                    "metric_value": mae,
                    "n_values": cnt,
                }
            )
    # Binary channels 7..18: pooled AUROC and AUPRC over finite binary-labeled cells
    for ch in _spec.BINARY_CHANNELS:
        p = preds_wch[:, ch, :].astype(np.float64, copy=False).reshape(-1)
        g = gt_wch[:, ch, :].astype(np.float64, copy=False).reshape(-1)
        valid = np.isfinite(g) & np.isfinite(p)
        g_v = g[valid]
        p_v = p[valid]
        bin_mask = (g_v == 0.0) | (g_v == 1.0)
        g_b = g_v[bin_mask]
        p_b = p_v[bin_mask]
        if g_b.size == 0:
            continue
        n_pos = int((g_b == 1.0).sum())
        n_neg = int((g_b == 0.0).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        auroc = float(roc_auc_score(g_b, p_b))
        rows.append(
            {
                "model": model_name,
                "group": "binary",
                "metric": "auroc",
                "channel_idx": int(ch),
                "channel_name": _spec.channel_label(ch),
                "user_id": user_id,
                "metric_value": auroc,
                "n_values": 1,
            }
        )
        auprc = float(average_precision_score(g_b, p_b))
        rows.append(
            {
                "model": model_name,
                "group": "binary",
                "metric": "auprc",
                "channel_idx": int(ch),
                "channel_name": _spec.channel_label(ch),
                "user_id": user_id,
                "metric_value": auprc,
                "n_values": 1,
            }
        )
    return rows


def compare_against_reference(df: pd.DataFrame, ref_path: Path) -> dict[str, Any]:
    """Compare locally produced per-user metrics (mae + auroc) against HF leaderboard reference."""
    ref = pd.read_parquet(ref_path)
    sub = df[df["metric"].isin(["mae", "auroc"])].copy()
    key = ["group", "metric", "channel_idx", "user_id"]
    m = ref.merge(sub, on=key, suffixes=("_ref", "_local"), how="outer")
    n_ref = len(ref)
    n_local = len(sub)
    n_both = int(m["metric_value_ref"].notna().sum() & m["metric_value_local"].notna().sum())
    both = m[m["metric_value_ref"].notna() & m["metric_value_local"].notna()].copy()
    diff = (both["metric_value_local"] - both["metric_value_ref"]).abs()
    nv_diff = (both["n_values_local"] - both["n_values_ref"]).abs()
    return {
        "reference_file": str(ref_path),
        "n_ref_rows": int(n_ref),
        "n_local_rows": int(n_local),
        "n_matched_rows": int(len(both)),
        "missing_from_local": int((m["metric_value_ref"].notna() & m["metric_value_local"].isna()).sum()),
        "extra_in_local": int((m["metric_value_ref"].isna() & m["metric_value_local"].notna()).sum()),
        "max_abs_diff": float(diff.max()) if len(diff) else None,
        "median_abs_diff": float(diff.median()) if len(diff) else None,
        "mean_abs_diff": float(diff.mean()) if len(diff) else None,
        "max_n_values_diff": int(nv_diff.max()) if len(nv_diff) else None,
        "corr": float(both["metric_value_local"].corr(both["metric_value_ref"])) if len(both) > 1 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate forecasting model on OpenMHC Full.")
    parser.add_argument(
        "--model-type",
        required=True,
        choices=["seasonal_naive", "pypots", "chronos2"],
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--release-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--torch-dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-windows-per-call", type=int, default=32)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--max-users", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--reference-parquet", type=Path, default=None)
    args = parser.parse_args()

    data_root = PROJECT_ROOT / "datasets" / "openmhc" / "data"
    cache_root = PROJECT_ROOT / ".local" / "openmhc-repro" / "cache" / "forecasting_eval"
    cache_root.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MHC_DATA_DIR"] = str(data_root)

    data_cfg = DataConfig(
        trajectory_hf_dir=str(data_root / "hourly_trajectory"),
        split_file=str(data_root / "splits" / "sharable_users_seed42_2026.json"),
        day_remain_mask=str(data_root / "forecasting_sample_index" / "day_remain_mask.json"),
        sample_index_file=str(
            data_root / "forecasting_sample_index" / "sample_index_P_24_M_H_7_3_S_100.json"
        ),
        num_workers=0,
    )
    features_cfg = FeaturesConfig(channel="all")
    forecasting_cfg = ForecastingConfig(forecasting_length=24, daily_start_hour_offset=0)
    horizon = int(forecasting_cfg.forecasting_length)

    t_start = time.perf_counter()
    print(f"[{args.model_name}] Loading OpenMHC splits ({args.split})...", flush=True)
    loader = ForecastingDataLoader(data_cfg)
    train_ds, val_ds, test_ds = loader.load_splits()
    target_ds = val_ds if args.split == "val" else test_ds

    cache_model_cfg = SimpleNamespace(n_steps=1, n_pred_steps=horizon, n_features=19)
    _cache_dir, split_cache_path, row_groups = prepare_history_cf_raw_cache_for_split(
        split_name=args.split,
        split_ds=target_ds,
        data_config=data_cfg,
        model_config=cache_model_cfg,
        features_config=features_cfg,
        h5_output_dir=str(cache_root),
        overwrite=False,
    )
    if args.max_users is not None:
        row_groups = row_groups[: args.max_users]
    total_windows = sum(len(g.windows) for g in row_groups)
    print(
        f"[{args.model_name}] Cache ready: {len(row_groups)} users / {total_windows} windows ({args.split})",
        flush=True,
    )

    device = args.device
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        print(f"[{args.model_name}] XPU unavailable, falling back to cpu", flush=True)
        device = "cpu"

    forecaster: Any = None
    offset = 0
    if args.model_type == "seasonal_naive":
        sn_model = SeasonalNaiveModel(seed=42, seasonal=24)
    elif args.model_type == "pypots":
        if args.release_dir is None:
            raise ValueError("--release-dir required for pypots")
        forecaster = BatchedPyPOTSForecaster(
            args.release_dir, device=device, batch_size=args.batch_size
        )
        offset = forecaster.offset
    elif args.model_type == "chronos2":
        if args.release_dir is None:
            raise ValueError("--release-dir required for chronos2")
        forecaster = BatchedChronos2Forecaster(
            args.release_dir,
            device=device,
            torch_dtype=args.torch_dtype,
            batch_size=args.batch_size,
            max_windows_per_call=args.max_windows_per_call,
            context_length_override=args.context_length,
        )
        offset = forecaster.offset

    fallback_model = SeasonalNaiveModel(seed=42, seasonal=24)
    fallback_subst = np.zeros(19, dtype=np.int64)
    fallback_total = np.zeros(19, dtype=np.int64)

    all_rows: list[dict[str, Any]] = []
    windows_done = 0
    t_eval0 = time.perf_counter()

    with h5py.File(split_cache_path, "r") as h5f:
        for u_idx, rg in enumerate(row_groups, 1):
            user_id = str(rg.user_id)
            history_cf = np.asarray(h5f["history_cf_rows"][str(rg.dataset_row_idx)][...], dtype=np.float32)
            n_channels, traj_len = history_cf.shape

            valid_ends: list[int] = []
            gt_list: list[np.ndarray] = []
            for w in rg.windows:
                h_end, p_end = _resolve_window_hours(
                    current_day=int(w.current_day),
                    horizon_length=horizon,
                    daily_start_hour_offset=offset,
                )
                if h_end <= 0 or p_end > traj_len:
                    continue
                valid_ends.append(h_end)
                gt_list.append(history_cf[:, h_end:p_end])

            if not valid_ends:
                continue

            gt_wch = np.stack(gt_list, axis=0)  # (W, C, H)
            if args.model_type == "seasonal_naive":
                preds_list = []
                for h_end in valid_ends:
                    pt, _ = sn_model.predict(history_cf[:, :h_end], horizon)
                    preds_list.append(np.asarray(pt, dtype=np.float32))
                preds_wch = np.stack(preds_list, axis=0)
            else:
                preds_wch = forecaster.predict_user_windows(history_cf, valid_ends, horizon)

            # Exact official Seasonal-Naive fallback for any non-finite cell
            nonfinite = ~np.isfinite(preds_wch)
            if nonfinite.any():
                preds_wch = preds_wch.copy()
                for wi, h_end in enumerate(valid_ends):
                    nf_w = nonfinite[wi]
                    if nf_w.any():
                        fb, _ = fallback_model.predict(history_cf[:, :h_end], horizon)
                        preds_wch[wi][nf_w] = np.asarray(fb, dtype=np.float32)[nf_w]
                fallback_subst += nonfinite.sum(axis=(0, 2))
            fallback_total += len(valid_ends) * horizon

            user_rows = compute_user_metrics_rows(
                model_name=args.model_name,
                user_id=user_id,
                preds_wch=preds_wch,
                gt_wch=gt_wch,
            )
            all_rows.extend(user_rows)
            windows_done += len(valid_ends)

            if u_idx % 50 == 0 or u_idx == len(row_groups):
                elapsed = time.perf_counter() - t_eval0
                rate = windows_done / max(elapsed, 1e-6)
                eta = (total_windows - windows_done) / max(rate, 1e-6)
                print(
                    f"[{args.model_name}] {u_idx}/{len(row_groups)} users | {windows_done}/{total_windows} win "
                    f"| {rate:.1f} win/s | elapsed={elapsed:.1f}s | ETA={eta:.1f}s",
                    flush=True,
                )

    df_all = pd.DataFrame(all_rows, columns=PER_USER_METRICS_PARQUET_COLUMNS)
    # Save standard paper substrate (mae + auroc) matching HF leaderboard schema, plus full (with auprc)
    df_paper = df_all[df_all["metric"].isin(["mae", "auroc"])].reset_index(drop=True)
    out_parquet = args.out_dir / f"{args.model_name}.parquet"
    out_full_parquet = args.out_dir / f"{args.model_name}_with_auprc.parquet"
    write_per_user_metrics_parquet(
        df_paper,
        out_parquet,
        meta={
            "model_name": args.model_name,
            "model_type": args.model_type,
            "split": args.split,
            "device": device,
            "torch_dtype": args.torch_dtype,
            "n_users": len(row_groups),
            "n_windows": int(windows_done),
            "within_user_aggregation": "micro",
            "aggregation_unit": "user",
            "continuous_metrics": ["mae"],
            "binary_metrics": ["auroc"],
        },
    )
    df_all.to_parquet(out_full_parquet, index=False)

    total_cells = int(fallback_total.sum())
    subst_cells = int(fallback_subst.sum())
    eval_seconds = time.perf_counter() - t_eval0
    total_seconds = time.perf_counter() - t_start

    run_info: dict[str, Any] = {
        "model_name": args.model_name,
        "model_type": args.model_type,
        "release_dir": str(args.release_dir) if args.release_dir else None,
        "release_sha256": sha256_path(args.release_dir) if args.release_dir else None,
        "split": args.split,
        "device": device,
        "torch_dtype": args.torch_dtype,
        "context_length": getattr(forecaster, "context_length", getattr(forecaster, "n_steps", None)),
        "n_users_evaluated": len(row_groups),
        "n_windows_evaluated": int(windows_done),
        "n_paper_substrate_rows": int(len(df_paper)),
        "overall_fallback_rate": float(subst_cells / total_cells) if total_cells else 0.0,
        "eval_seconds": float(eval_seconds),
        "total_seconds": float(total_seconds),
        "windows_per_sec": float(windows_done / max(eval_seconds, 1e-6)),
        "output_parquet": str(out_parquet),
    }

    if args.reference_parquet is not None and args.reference_parquet.exists():
        parity = compare_against_reference(df_paper, args.reference_parquet)
        run_info["reference_parity"] = parity
        print(f"[{args.model_name}] PARITY vs HF reference: {json.dumps(parity, indent=2)}", flush=True)

    run_json = args.out_dir / f"{args.model_name}.run.json"
    run_json.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(
        f"[{args.model_name}] DONE in {eval_seconds:.1f}s ({windows_done} win, {len(df_paper)} substrate rows, fallback={run_info['overall_fallback_rate']:.4%})",
        flush=True,
    )


if __name__ == "__main__":
    main()
