"""Train OpenMHC PyPOTS forecasting baselines (DLinear, MixLinear, SegRNN) from scratch.

Uses the exact official ``forecasting_training`` components:
- Official ``ForecastingDataLoader`` & ``sharable_users_seed42_2026.json`` split
- Full uncapped paper training sample index (``sample_index_P_24_M_H_7_3.json``: 1,621 train users / 596,047 windows)
- Train-only channel ``StandardScaler`` fitted via ``prepare_history_cf_cache_bundle``
- Exact paper Tables 44-46 / NeurIPS 2026 release hyperparameters
- Outputs an OpenMHC release bundle directly consumable by ``openmhc_forecast_eval.py`` and ``mhc-forecast-eval``
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENMHC_SRC = PROJECT_ROOT / "repos" / "openmhc" / "src"
if str(OPENMHC_SRC) not in sys.path:
    sys.path.insert(0, str(OPENMHC_SRC))

from forecasting_evaluation.config import DataConfig, FeaturesConfig, ForecastingConfig
from forecasting_evaluation.data.cache_bundle import prepare_history_cf_cache_bundle
from forecasting_evaluation.data.data_loader import ForecastingDataLoader
from forecasting_evaluation.data.online_dataset import build_pypots_forecasting_dataset
from forecasting_training.config import (
    ForecastingTrainingConfig,
    ModelConfig,
    OutputConfig,
    TrainingConfig,
)
from forecasting_training.model_registry import create_model
from forecasting_training.release import write_release
from forecasting_training.runner import _find_trained_checkpoint
from forecasting_training.seeding import seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Exact paper Tables 44-46 & NeurIPS 2026 release training_config.json hyperparameters
PAPER_PRESETS: dict[str, dict] = {
    "dlinear": {
        "model": dict(
            model_name="dlinear",
            n_steps=336,
            n_pred_steps=24,
            n_features=19,
            moving_avg_window_size=301,
            individual=False,
            d_model=64,
        ),
        "training": dict(
            epochs=30,
            batch_size=512,
            patience=10,
            optimizer_lr=0.0003686,
        ),
    },
    "mixlinear": {
        "model": dict(
            model_name="mixlinear",
            n_steps=336,
            n_pred_steps=24,
            n_features=19,
            period_len=6,
            lpf=2,
            alpha=0.5,
            rank=2,
        ),
        "training": dict(
            epochs=30,
            batch_size=1024,
            patience=10,
            optimizer_lr=0.0002214,
        ),
    },
    "segrnn": {
        "model": dict(
            model_name="segrnn",
            n_steps=336,
            n_pred_steps=24,
            n_features=19,
            seg_len=12,
            d_model=64,
            dropout=0.1,
        ),
        "training": dict(
            epochs=30,
            batch_size=256,
            patience=10,
            optimizer_lr=0.002025,
        ),
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyPOTS forecaster on OpenMHC Full.")
    parser.add_argument("--model", required=True, choices=list(PAPER_PRESETS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--sample-index",
        choices=["uncapped", "capped100"],
        default="uncapped",
        help="uncapped = sample_index_P_24_M_H_7_3.json (paper train); capped100 = _S_100.json",
    )
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()

    device = args.device
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        logger.warning("XPU unavailable; falling back to cpu")
        device = "cpu"

    data_root = PROJECT_ROOT / "datasets" / "openmhc" / "data"
    cache_root = PROJECT_ROOT / ".local" / "openmhc-repro" / "cache" / "forecasting_train"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["MHC_DATA_DIR"] = str(data_root)

    idx_name = (
        "sample_index_P_24_M_H_7_3.json"
        if args.sample_index == "uncapped"
        else "sample_index_P_24_M_H_7_3_S_100.json"
    )
    preset = PAPER_PRESETS[args.model]
    t_preset = dict(preset["training"])
    if args.epochs is not None:
        t_preset["epochs"] = args.epochs
    if args.patience is not None:
        t_preset["patience"] = args.patience
    if args.batch_size is not None:
        t_preset["batch_size"] = args.batch_size
    if args.lr is not None:
        t_preset["optimizer_lr"] = args.lr

    run_dir = args.out_root / f"{args.model}_retrained_seed{args.seed}"
    saving_path = run_dir / "pypots_run"
    release_dir = run_dir / "release"
    run_dir.mkdir(parents=True, exist_ok=True)

    config = ForecastingTrainingConfig(
        seed=args.seed,
        data=DataConfig(
            trajectory_hf_dir=str(data_root / "hourly_trajectory"),
            split_file=str(data_root / "splits" / "sharable_users_seed42_2026.json"),
            day_remain_mask=str(data_root / "forecasting_sample_index" / "day_remain_mask.json"),
            sample_index_file=str(data_root / "forecasting_sample_index" / idx_name),
            num_workers=args.num_workers,
        ),
        forecasting=ForecastingConfig(forecasting_length=24, daily_start_hour_offset=0),
        features=FeaturesConfig(channel="all"),
        model=ModelConfig(**preset["model"]),
        training=TrainingConfig(
            epochs=int(t_preset["epochs"]),
            batch_size=int(t_preset["batch_size"]),
            patience=int(t_preset["patience"]),
            optimizer_lr=float(t_preset["optimizer_lr"]),
            device=device,
            num_workers=args.num_workers,
            whether_standardscaler=True,
            include_short_history=True,
        ),
        output=OutputConfig(
            saving_path=str(saving_path),
            model_saving_strategy="best",
            release_dir=str(release_dir),
            wandb_enabled=False,
        ),
    )

    t0 = time.perf_counter()
    seed_everything(config.seed)

    logger.info("[%s] Loading splits & preparing history_cf cache bundle in %s", args.model, cache_root)
    train_ds, val_ds, test_ds = ForecastingDataLoader(config.data).load_splits()
    split_datasets = {"train": train_ds, "val": val_ds, "test": test_ds}

    cache_dir, cache_paths, row_groups_by_split, _scaler = prepare_history_cf_cache_bundle(
        split_datasets=split_datasets,
        data_config=config.data,
        model_config=config.model,
        features_config=config.features,
        h5_output_dir=cache_root,
        overwrite=False,
    )

    offset = int(config.forecasting.daily_start_hour_offset)
    include_short = config.training.include_short_history
    train_dataset = build_pypots_forecasting_dataset(
        split_ds=train_ds,
        sample_index_file=config.data.sample_index_file,
        model_config=config.model,
        features_config=config.features,
        daily_start_hour_offset=offset,
        history_cf_source=cache_paths["train_standard"],
        row_groups=row_groups_by_split["train"],
        include_short_history=include_short,
    )
    val_dataset = build_pypots_forecasting_dataset(
        split_ds=val_ds,
        sample_index_file=config.data.sample_index_file,
        model_config=config.model,
        features_config=config.features,
        daily_start_hour_offset=offset,
        history_cf_source=cache_paths["val_standard"],
        row_groups=row_groups_by_split["val"],
        include_short_history=include_short,
    )
    logger.info(
        "[%s] Datasets ready: train=%d windows (%d users), val=%d windows (%d users)",
        args.model,
        len(train_dataset),
        len(row_groups_by_split["train"]),
        len(val_dataset),
        len(row_groups_by_split["val"]),
    )

    model = create_model(config.model, config.training, config.output)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_dataset.build_batch_sampler(config.training.batch_size, shuffle=True),
        num_workers=config.training.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_dataset.build_batch_sampler(config.training.batch_size, shuffle=False),
        num_workers=config.training.num_workers,
    )

    t_fit0 = time.perf_counter()
    logger.info(
        "[%s] Training up to %d epochs (patience=%d, bs=%d, lr=%g) on %s",
        args.model,
        config.training.epochs,
        config.training.patience,
        config.training.batch_size,
        config.training.optimizer_lr,
        device,
    )
    import re
    epoch_history: list[dict] = []
    _ep_re = re.compile(
        r"Epoch\s+(\d+)\s*-\s*training loss[^:]*:\s*([0-9.eE+-]+)(?:,\s*(?:validating loss|validation[^:]*)[^:]*:\s*([0-9.eE+-]+))?"
    )

    class _PyPOTSLogCapture(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            m = _ep_re.search(msg)
            if m:
                row = {"epoch": int(m.group(1)), "train_loss": float(m.group(2))}
                if m.group(3) is not None:
                    row["val_loss"] = float(m.group(3))
                epoch_history.append(row)

    _cap = _PyPOTSLogCapture()
    logging.getLogger().addHandler(_cap)
    try:
        model._train_model(train_loader, val_loader)
    finally:
        logging.getLogger().removeHandler(_cap)
    model.model.load_state_dict(model.best_model_dict)
    model._auto_save_model_if_necessary(confirm_saving=True)
    fit_seconds = time.perf_counter() - t_fit0

    ckpt = _find_trained_checkpoint(config.output.saving_path)
    bundle = write_release(
        model_name=config.model.model_name,
        arch={
            "n_steps": config.model.n_steps,
            "n_pred_steps": config.model.n_pred_steps,
            "n_features": config.model.n_features,
        },
        training_config_json=asdict(config),
        release_dir=release_dir,
        pypots_checkpoint=ckpt,
        scaler_stats_path=cache_paths["scaler_stats"],
        provenance={
            "seed": config.seed,
            "model_name": config.model.model_name,
            "sample_index": idx_name,
            "train_windows": len(train_dataset),
            "val_windows": len(val_dataset),
            "best_val_loss": float(getattr(model, "best_loss", float("nan"))),
            "fit_seconds": float(fit_seconds),
            "device": device,
        },
    )
    summary = {
        "model": args.model,
        "seed": args.seed,
        "device": device,
        "sample_index": idx_name,
        "train_users": len(row_groups_by_split["train"]),
        "train_windows": len(train_dataset),
        "val_users": len(row_groups_by_split["val"]),
        "val_windows": len(val_dataset),
        "epochs_configured": config.training.epochs,
        "patience": config.training.patience,
        "batch_size": config.training.batch_size,
        "lr": config.training.optimizer_lr,
        "best_val_loss": float(getattr(model, "best_loss", float("nan"))),
        "best_epoch": int(getattr(model, "best_epoch", -1)),
        "epoch_history": epoch_history,
        "fit_seconds": float(fit_seconds),
        "total_seconds": float(time.perf_counter() - t0),
        "release_dir": str(bundle),
        "cache_dir": str(cache_dir),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("[%s] DONE! Summary: %s", args.model, json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
