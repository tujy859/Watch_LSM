"""LoRA fine-tuning of Amazon Chronos-2 on OpenMHC forecasting windows (Appendix G.2.4).

Follows the official OpenMHC research recipe (NarayanSchuetz/OpenMHC
``scripts/forecasting/run_foundational_model_finetuning.py`` + Table 48):
- Base checkpoint: ``amazon/chronos-2`` (pinned NeurIPS 2026 revision ``29ec3766d36d...``)
- LoRA config: ``r=16, lora_alpha=16, lora_dropout=0.0``, targeting
  ``self_attention.{q,k,v,o}`` and ``output_patch_embedding.output_layer``
- ``n_steps=336, prediction_length=24, min_past=168, lr=4.65e-5``
- Strict train/val isolation from official ``sharable_users_seed42_2026.json`` split
- Merges LoRA adapter back into base weights with numerical self-check and packages
  a standalone OpenMHC forecasting release bundle (``openmhc_manifest.json`` + ``checkpoint/``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENMHC_SRC = PROJECT_ROOT / "repos" / "openmhc" / "src"
if str(OPENMHC_SRC) not in sys.path:
    sys.path.insert(0, str(OPENMHC_SRC))

from forecasting_evaluation.config import DataConfig, FeaturesConfig
from forecasting_evaluation.data.cache_bundle import prepare_history_cf_cache_bundle
from forecasting_evaluation.data.data_loader import ForecastingDataLoader
from forecasting_evaluation.data.online_dataset import _resolve_window_hours
from forecasting_training.config import ModelConfig
from forecasting_training.seeding import seed_everything
from openmhc.forecasters import write_manifest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

LORA_TARGET_MODULES = [
    "self_attention.q",
    "self_attention.v",
    "self_attention.k",
    "self_attention.o",
    "output_patch_embedding.output_layer",
]


def load_chronos_windows(
    h5_path: Path,
    row_groups: list,
    n_steps: int,
    horizon: int,
    max_windows: int | None,
    seed: int,
) -> list[dict[str, np.ndarray]]:
    """Build Chronos-2 training/validation window dicts ``{"target": (19, L+H)}``."""
    # Collect all candidate (row_idx, h_end, p_end) first so subsampling is uniform across users/time
    candidates: list[tuple[int, int, int]] = []
    with h5py.File(h5_path, "r") as h5f:
        row_lengths = {
            int(rg.dataset_row_idx): int(h5f["history_cf_rows"][str(rg.dataset_row_idx)].shape[1])
            for rg in row_groups
        }
        for rg in row_groups:
            ridx = int(rg.dataset_row_idx)
            tlen = row_lengths[ridx]
            for w in rg.windows:
                h_end, p_end = _resolve_window_hours(
                    current_day=int(w.current_day),
                    horizon_length=horizon,
                    daily_start_hour_offset=0,
                )
                if h_end <= 0 or p_end > tlen:
                    continue
                # Chronos-2 min_past=168 requires at least 168+24 steps
                hist_len = min(h_end, n_steps)
                if hist_len < 168:
                    continue
                candidates.append((ridx, h_end, p_end))

        rng = np.random.default_rng(seed)
        if max_windows is not None and len(candidates) > max_windows:
            sel = rng.choice(len(candidates), size=max_windows, replace=False)
            sel.sort()
            candidates = [candidates[i] for i in sel]

        # Group by row_idx for fast sequential HDF5 reads
        by_row: dict[int, list[tuple[int, int]]] = {}
        for ridx, h_end, p_end in candidates:
            by_row.setdefault(ridx, []).append((h_end, p_end))

        inputs: list[dict[str, np.ndarray]] = []
        for ridx, spans in by_row.items():
            arr = np.asarray(h5f["history_cf_rows"][str(ridx)][...], dtype=np.float32)
            for h_end, p_end in spans:
                s_h = max(0, h_end - n_steps)
                seg = arr[:, s_h:p_end].copy()  # (19, hist+24)
                inputs.append({"target": seg})

    # Shuffle deterministically
    perm = rng.permutation(len(inputs))
    return [inputs[i] for i in perm]


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Chronos-2 on OpenMHC.")
    parser.add_argument(
        "--base-model",
        type=Path,
        default=PROJECT_ROOT / ".local" / "openmhc-repro" / "hf_releases" / "chronos-2",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--num-steps", type=int, default=400)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=152, help="Per-channel series batch size (152 = 8 x 19ch)")
    parser.add_argument("--grad-accum", type=int, default=5, help="5 x 152 = 760 effective paper batch size")
    parser.add_argument("--lr", type=float, default=4.65e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--max-train-windows", type=int, default=40000)
    parser.add_argument("--max-val-windows", type=int, default=1500)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--resume-lora-checkpoint",
        type=Path,
        default=None,
        help="Optional saved PEFT adapter checkpoint (e.g. checkpoint-250) to continue from to --num-steps.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    device = args.device
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        logger.warning("XPU unavailable; falling back to cpu")
        device = "cpu"

    seed_everything(args.seed)
    t0 = time.perf_counter()

    data_root = PROJECT_ROOT / "datasets" / "openmhc" / "data"
    cache_root = PROJECT_ROOT / ".local" / "openmhc-repro" / "cache" / "forecasting_train"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["MHC_DATA_DIR"] = str(data_root)

    data_cfg = DataConfig(
        trajectory_hf_dir=str(data_root / "hourly_trajectory"),
        split_file=str(data_root / "splits" / "sharable_users_seed42_2026.json"),
        day_remain_mask=str(data_root / "forecasting_sample_index" / "day_remain_mask.json"),
        sample_index_file=str(data_root / "forecasting_sample_index" / "sample_index_P_24_M_H_7_3.json"),
        num_workers=0,
    )
    model_cfg = ModelConfig(model_name="dlinear", n_steps=336, n_pred_steps=24, n_features=19)
    features_cfg = FeaturesConfig(channel="all")

    train_ds, val_ds, test_ds = ForecastingDataLoader(data_cfg).load_splits()
    _, cache_paths, row_groups_by_split, _ = prepare_history_cf_cache_bundle(
        split_datasets={"train": train_ds, "val": val_ds, "test": test_ds},
        data_config=data_cfg,
        model_config=model_cfg,
        features_config=features_cfg,
        h5_output_dir=cache_root,
        overwrite=False,
    )

    logger.info("Loading Chronos-2 train/val windows from raw history_cf cache...")
    train_inputs = load_chronos_windows(
        cache_paths["train"],
        row_groups_by_split["train"],
        n_steps=336,
        horizon=24,
        max_windows=args.max_train_windows,
        seed=args.seed,
    )
    val_inputs = load_chronos_windows(
        cache_paths["val"],
        row_groups_by_split["val"],
        n_steps=336,
        horizon=24,
        max_windows=args.max_val_windows,
        seed=args.seed + 1,
    )
    logger.info(
        "Chronos-2 inputs ready: train=%d windows (from %d train users), val=%d windows (from %d val users)",
        len(train_inputs),
        len(row_groups_by_split["train"]),
        len(val_inputs),
        len(row_groups_by_split["val"]),
    )

    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained(
        str(args.base_model),
        device_map=device,
        dtype=torch.float32,
    )

    lora_config = {
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": list(LORA_TARGET_MODULES),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trainer_dir = args.out_dir / "trainer_work"
    release_dir = args.out_dir / "release"
    merged_ckpt_dir = release_dir / "checkpoint"
    release_dir.mkdir(parents=True, exist_ok=True)

    t_fit0 = time.perf_counter()
    prev_log_history: list[dict] = []
    resumed_from_step = 0
    selected_best_step: int | None = None
    selected_best_eval_loss: float | None = None

    if args.resume_lora_checkpoint is not None:
        from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
        from chronos.chronos2.trainer import Chronos2Trainer, EvaluateAndSaveFinalStepCallback
        from peft import PeftModel
        from transformers.training_args import TrainingArguments

        resume_ckpt = args.resume_lora_checkpoint.resolve()
        prev_state_path = resume_ckpt / "trainer_state.json"
        prev_state = json.loads(prev_state_path.read_text(encoding="utf-8")) if prev_state_path.exists() else {}
        resumed_from_step = int(prev_state.get("global_step", 0))
        prev_best_metric = float(prev_state.get("best_metric", float("inf")))
        prev_log_history = list(prev_state.get("log_history", []))
        remaining_steps = max(0, args.num_steps - resumed_from_step)

        if remaining_steps == 0:
            logger.info("Resume checkpoint already at step %d >= num_steps %d; loading adapter for merge only.", resumed_from_step, args.num_steps)
            peft_model = PeftModel.from_pretrained(pipeline.model, str(resume_ckpt), is_trainable=False)
            ft_pipeline = Chronos2Pipeline(model=peft_model)
            selected_best_step = resumed_from_step
            selected_best_eval_loss = prev_best_metric
        else:
            resume_lr = args.lr * float(remaining_steps) / float(args.num_steps)
            windows_per_step = max(1, (args.batch_size * args.grad_accum) // 19)
            offset = (resumed_from_step * windows_per_step) % len(train_inputs)
            stage2_train_inputs = train_inputs[offset:] + train_inputs[:offset]
            logger.info(
                "Resuming Chronos-2 LoRA from %s (step=%d -> %d, rem=%d, resume_lr=%.3e, prev_best_eval=%.4f, data_offset=%d)",
                resume_ckpt,
                resumed_from_step,
                args.num_steps,
                remaining_steps,
                resume_lr,
                prev_best_metric,
                offset,
            )
            peft_model = PeftModel.from_pretrained(pipeline.model, str(resume_ckpt), is_trainable=True)
            train_ds = Chronos2Dataset(
                inputs=stage2_train_inputs,
                context_length=336,
                prediction_length=24,
                batch_size=args.batch_size,
                output_patch_size=pipeline.model_output_patch_size,
                min_past=168,
                mode=DatasetMode.TRAIN,
            )
            eval_ds = Chronos2Dataset(
                inputs=val_inputs,
                context_length=336,
                prediction_length=24,
                batch_size=args.batch_size,
                output_patch_size=pipeline.model_output_patch_size,
                mode=DatasetMode.VALIDATION,
            )
            stage2_dir = args.out_dir / f"trainer_work_resume{resumed_from_step}"
            use_cpu = str(peft_model.device) == "cpu"
            training_args = TrainingArguments(
                output_dir=str(stage2_dir),
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                learning_rate=resume_lr,
                lr_scheduler_type="linear",
                warmup_steps=0,
                optim="adamw_torch",
                logging_strategy="steps",
                logging_steps=25,
                disable_tqdm=False,
                report_to="none",
                max_steps=remaining_steps,
                gradient_accumulation_steps=args.grad_accum,
                dataloader_num_workers=0,
                tf32=False,
                bf16=bool(args.bf16) and not use_cpu,
                fp16=False,
                save_only_model=True,
                prediction_loss_only=True,
                save_total_limit=1,
                save_strategy="steps",
                save_steps=args.eval_steps,
                eval_strategy="steps",
                eval_steps=args.eval_steps,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                label_names=["future_target"],
                seed=args.seed + resumed_from_step,
                use_cpu=use_cpu,
            )
            if not use_cpu:
                training_args._n_gpu = 1
            trainer = Chronos2Trainer(
                model=peft_model,
                args=training_args,
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                callbacks=[EvaluateAndSaveFinalStepCallback()],
            )
            trainer.train()
            stage2_best_eval = float(trainer.state.best_metric) if trainer.state.best_metric is not None else float("inf")
            stage2_best_step = resumed_from_step + int(trainer.state.best_global_step or remaining_steps)
            for item in trainer.state.log_history:
                shifted = dict(item)
                if "step" in shifted:
                    shifted["step"] = int(shifted["step"]) + resumed_from_step
                prev_log_history.append(shifted)
            if stage2_best_eval < prev_best_metric:
                logger.info(
                    "Stage-2 improved best eval_loss: %.4f -> %.4f (@ global step %d)",
                    prev_best_metric,
                    stage2_best_eval,
                    stage2_best_step,
                )
                selected_best_step = stage2_best_step
                selected_best_eval_loss = stage2_best_eval
                ft_pipeline = Chronos2Pipeline(model=peft_model)
            else:
                logger.info(
                    "Stage-2 best eval_loss (%.4f) did not beat step-%d checkpoint (%.4f); retaining step-%d adapter.",
                    stage2_best_eval,
                    resumed_from_step,
                    prev_best_metric,
                    resumed_from_step,
                )
                fresh_base = Chronos2Pipeline.from_pretrained(str(args.base_model), device_map=device, dtype=torch.float32)
                retained_peft = PeftModel.from_pretrained(fresh_base.model, str(resume_ckpt), is_trainable=False)
                selected_best_step = resumed_from_step
                selected_best_eval_loss = prev_best_metric
                ft_pipeline = Chronos2Pipeline(model=retained_peft)
    else:
        logger.info(
            "Starting Chronos-2 LoRA fine-tuning: steps=%d, bs=%d x accum=%d (eff=%d series = %d multivar win), lr=%g, r=%d, alpha=%d, device=%s",
            args.num_steps,
            args.batch_size,
            args.grad_accum,
            args.batch_size * args.grad_accum,
            (args.batch_size * args.grad_accum) // 19,
            args.lr,
            args.lora_r,
            args.lora_alpha,
            device,
        )

        ft_pipeline = pipeline.fit(
            inputs=train_inputs,
            prediction_length=24,
            validation_inputs=val_inputs,
            finetune_mode="lora",
            lora_config=lora_config,
            context_length=336,
            min_past=168,
            learning_rate=args.lr,
            num_steps=args.num_steps,
            batch_size=args.batch_size,
            output_dir=trainer_dir,
            finetuned_ckpt_name="lora_adapter",
            disable_data_parallel=True,
            optim="adamw_torch",
            gradient_accumulation_steps=args.grad_accum,
            logging_steps=25,
            eval_steps=args.eval_steps,
            save_steps=args.eval_steps,
            seed=args.seed,
            report_to="none",
            bf16=bool(args.bf16),
            fp16=False,
            tf32=False,
        )
    fit_seconds = time.perf_counter() - t_fit0

    # Verify adapter prediction in clean CPU float32 before merging, then merge LoRA into base model cleanly
    probe_hist = val_inputs[0]["target"][:, :336]
    ft_pipeline.model.to("cpu").float().eval()
    with torch.no_grad():
        _, mean_before = ft_pipeline.predict_quantiles(inputs=[{"target": probe_hist}], prediction_length=24)
        pred_before = mean_before[0].detach().cpu().float().numpy()

    merged_model = ft_pipeline.model.merge_and_unload() if hasattr(ft_pipeline.model, "merge_and_unload") else ft_pipeline.model
    merged_model = merged_model.to("cpu").float().eval()
    merged_pipeline = Chronos2Pipeline(model=merged_model)
    merged_pipeline.save_pretrained(merged_ckpt_dir)

    # Reload merged pipeline and verify numerical parity (relative to channel scale)
    reloaded = Chronos2Pipeline.from_pretrained(str(merged_ckpt_dir), device_map="cpu", dtype=torch.float32)
    with torch.no_grad():
        _, mean_after = reloaded.predict_quantiles(inputs=[{"target": probe_hist}], prediction_length=24)
        pred_after = mean_after[0].detach().cpu().float().numpy()
    abs_diff = np.abs(pred_before - pred_after)
    rel_diff = abs_diff / np.maximum(1.0, np.abs(pred_before))
    merge_max_diff = float(np.max(abs_diff))
    merge_rel_max_diff = float(np.max(rel_diff))
    logger.info(
        "Merged Chronos-2 LoRA parity: max_abs_diff=%.3e, max_rel_diff=%.3e",
        merge_max_diff,
        merge_rel_max_diff,
    )
    if merge_rel_max_diff > 1e-3:
        raise RuntimeError(
            f"Chronos-2 LoRA merge parity check failed: abs={merge_max_diff}, rel={merge_rel_max_diff}"
        )

    write_manifest(
        release_dir,
        kind="chronos2",
        checkpoint="checkpoint",
        arch={"n_steps": 336, "n_pred_steps": 24, "n_features": 19},
        normalization_stats=None,
        provenance={
            "base_model": "amazon/chronos-2@29ec3766d36d6f73f0696f85560a422f50e8498c",
            "finetune_mode": "lora_merged",
            "lora_config": lora_config,
            "num_steps": args.num_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "lr": args.lr,
            "train_windows_pool": len(train_inputs),
            "val_windows_pool": len(val_inputs),
            "seed": args.seed,
            "device": device,
            "merge_max_abs_diff": merge_max_diff,
            "fit_seconds": float(fit_seconds),
        },
    )

    # Extract trainer state log history if available
    if prev_log_history:
        log_history = prev_log_history
    else:
        log_history = []
        for state_file in sorted(trainer_dir.rglob("trainer_state.json")):
            st = json.loads(state_file.read_text(encoding="utf-8"))
            if len(st.get("log_history", [])) > len(log_history):
                log_history = st["log_history"]

    summary = {
        "model": "chronos2_lora_retrained",
        "base_model": str(args.base_model),
        "seed": args.seed,
        "device": device,
        "num_steps": args.num_steps,
        "resumed_from_step": resumed_from_step,
        "selected_best_step": selected_best_step,
        "selected_best_eval_loss": selected_best_eval_loss,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "lora_config": lora_config,
        "train_windows_pool": len(train_inputs),
        "val_windows_pool": len(val_inputs),
        "merge_max_abs_diff": merge_max_diff,
        "merge_max_rel_diff": merge_rel_max_diff,
        "fit_seconds": float(fit_seconds),
        "total_seconds": float(time.perf_counter() - t0),
        "release_dir": str(release_dir),
        "log_history": log_history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Chronos-2 LoRA fine-tuning COMPLETE in %.1fs -> %s", fit_seconds, release_dir)


if __name__ == "__main__":
    main()
