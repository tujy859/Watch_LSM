"""Self-supervised pretraining of LSM-2 (ViT-1D MAE + AIM) on OpenMHC daily minute-level data.

Reproduces the exact OpenMHC LSM-2 daily architecture and training recipe
(Appendix F.7.1, Table 37, and ``openmhc-lsm2-daily/loss=0.2706.ckpt``):
- Input: 19 channels x 1440 minutes, patch_size=10 -> 2,736 tokens/day
- Encoder: 12-layer ViT-1D (d=384, 6 heads); Decoder: 4-layer ViT-1D (d=256, 4 heads)
- AIM masking: inherited NaN mask + artificial (random / temporal / sensor, r=0.5),
  physical dropout_removal_ratio=0.5
- Hybrid reconstruction loss: MSE on continuous channels 0-6 (non-zero minutes for HR ch 5),
  BCEWithLogits on binary channels 7-18, equal channel weighting
- Preprocessing: official ``ZeroToNaNTransform`` + train-only global z-score from
  ``processed/normalization_stats.json`` on channels 0-6
- Optimizer: AdamW (lr=2.447e-4, wd=1.5e-3, betas=(0.9, 0.95)), cosine schedule with 5% warmup
- Outputs a PyTorch Lightning-compatible ``.ckpt`` + ``normalization_stats.json`` +
  ``openmhc_manifest.json`` loadable directly via ``openmhc.imputers.LSM2Imputer.from_release(...)``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import time
from pathlib import Path

import datasets as hf_ds
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENMHC_SRC = PROJECT_ROOT / "repos" / "openmhc" / "src"
if str(OPENMHC_SRC) not in sys.path:
    sys.path.insert(0, str(OPENMHC_SRC))

from data.filters.daily_filters import LowChannelVarianceFilter, WearTimeFilter, apply_filters
from data.processing.hf_config import DEFAULT_VARIANCE_THRESHOLDS
from data.transforms.nan_transforms import ZeroToNaNTransform
from openmhc.imputers import write_manifest
from openmhc.models.lsm2 import create_inherited_mask
from openmhc.models.lsm2.modules import LSM2Module

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_or_build_retained_indices(data_root: Path, cache_path: Path) -> dict[str, list[int]]:
    """Compute (or load cached) retained daily_hf row indices for train/val/test splits."""
    if cache_path.exists():
        logger.info("Loading cached retained daily_hf indices from %s", cache_path)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    logger.info("Fast metadata-only QA filtering of daily_hf (2.82M rows)...")
    t0 = time.perf_counter()
    ds = hf_ds.load_from_disk(str(data_root / "processed" / "daily_hf"))
    splits = json.loads((data_root / "splits" / "sharable_users_seed42_2026.json").read_text(encoding="utf-8"))
    split_sets = {
        "train": set(map(str, splits["train"])),
        "val": set(map(str, splits["validation"])),
        "test": set(map(str, splits["test"])),
    }

    wf = WearTimeFilter(min_wear_fraction=0.5)
    vf = LowChannelVarianceFilter(thresholds=DEFAULT_VARIANCE_THRESHOLDS)
    meta_ds = ds.select_columns(["user_id", "total_nonwear_minutes", "channel_variance"])
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    chunk_sz = 100000
    for s0 in range(0, len(meta_ds), chunk_sz):
        s1 = min(s0 + chunk_sz, len(meta_ds))
        batch = meta_ds[s0:s1]
        m1 = wf(batch)
        m2 = vf(batch)
        uids = batch["user_id"]
        for j, (ok1, ok2, uid) in enumerate(zip(m1, m2, uids)):
            if not (ok1 and ok2):
                continue
            u = str(uid)
            row_idx = s0 + j
            if u in split_sets["train"]:
                out["train"].append(row_idx)
            elif u in split_sets["val"]:
                out["val"].append(row_idx)
            elif u in split_sets["test"]:
                out["test"].append(row_idx)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out), encoding="utf-8")
    logger.info(
        "Built retained daily_hf indices in %.1fs: train=%d, val=%d, test=%d",
        time.perf_counter() - t0,
        len(out["train"]),
        len(out["val"]),
        len(out["test"]),
    )
    return out


class OpenMHCDailyMAEDataset(Dataset):
    """Streaming daily minute-level dataset matching official LSM-2 preprocessing."""

    def __init__(
        self,
        hf_dataset: hf_ds.Dataset,
        indices: list[int],
        means: np.ndarray,
        stds: np.ndarray,
        channels: tuple[int, ...],
        epsilon: float = 1e-8,
    ) -> None:
        self.ds = hf_dataset
        self.indices = indices
        self.means = means.astype(np.float32)
        self.stds = stds.astype(np.float32)
        self.channels = channels
        self.eps = float(epsilon)
        self.zero_to_nan = ZeroToNaNTransform()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> torch.Tensor:
        row = self.ds[self.indices[i]]
        x = np.asarray(row["values"], dtype=np.float32)  # (19, 1440)
        x_t = torch.from_numpy(x.copy())
        x_t = self.zero_to_nan(x_t)
        for ch in self.channels:
            x_t[ch] = (x_t[ch] - self.means[ch]) / (self.stds[ch] + self.eps)
        return x_t


@torch.no_grad()
def evaluate_val_loss(
    module: LSM2Module,
    val_loader: DataLoader,
    device: torch.device,
    seed: int = 42,
    use_bf16: bool = False,
) -> float:
    """Compute deterministic validation AIM reconstruction loss."""
    module.eval()
    rng_state = torch.get_rng_state()
    torch.manual_seed(seed)
    losses = []
    amp = use_bf16 and device.type in ("xpu", "cuda")
    for xb in val_loader:
        xb = xb.to(device)
        im = create_inherited_mask(xb, module.patch_size)
        x_filled = torch.nan_to_num(xb, nan=0.0)
        if amp:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss, _, _ = module(x_filled, im)
        else:
            loss, _, _ = module(x_filled, im)
        if torch.isfinite(loss):
            losses.append(float(loss.item()))
    torch.set_rng_state(rng_state)
    module.train()
    return float(np.mean(losses)) if losses else float("nan")


def save_lightning_compatible_ckpt(module: LSM2Module, ckpt_path: Path, step: int, val_loss: float) -> None:
    """Save a checkpoint directly loadable by ``LSM2Module.load_from_checkpoint``."""
    ckpt = {
        "epoch": 0,
        "global_step": int(step),
        "pytorch-lightning_version": "2.6.6",
        "state_dict": {k: v.detach().cpu() for k, v in module.state_dict().items()},
        "hparams_name": "kwargs",
        "hyper_parameters": dict(module.hparams),
        "val_loss": float(val_loss),
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, ckpt_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain LSM-2 (ViT-1D MAE + AIM) on OpenMHC.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--opt-steps", type=int, default=300, help="Number of AdamW optimizer updates")
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4, help="4 x 4 = 16 (paper Table 37 batch_size=16)")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2.447e-4)
    parser.add_argument("--weight-decay", type=float, default=1.5e-3)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast on XPU/CUDA")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    device_str = args.device
    if device_str == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        logger.warning("XPU unavailable; falling back to cpu")
        device_str = "cpu"
    device = torch.device(device_str)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.perf_counter()

    data_root = PROJECT_ROOT / "datasets" / "openmhc" / "data"
    os.environ["MHC_DATA_DIR"] = str(data_root)
    idx_cache = PROJECT_ROOT / ".local" / "openmhc-repro" / "cache" / "daily_hf_retained_indices.json"
    retained = load_or_build_retained_indices(data_root, idx_cache)

    stats_path = data_root / "processed" / "normalization_stats.json"
    stats_raw = json.loads(stats_path.read_text(encoding="utf-8"))
    means = np.asarray(stats_raw["means"], dtype=np.float32)
    stds = np.asarray(stats_raw["stds"], dtype=np.float32)
    channels = tuple(int(c) for c in stats_raw["channels"])
    eps = float(stats_raw.get("epsilon", 1e-8))

    hf_dataset = hf_ds.load_from_disk(str(data_root / "processed" / "daily_hf"))

    rng = np.random.default_rng(args.seed)
    train_indices = list(retained["train"])
    val_indices_all = list(retained["val"])
    rng.shuffle(train_indices)
    val_sel = rng.choice(len(val_indices_all), size=min(args.val_samples, len(val_indices_all)), replace=False)
    val_indices = [val_indices_all[i] for i in sorted(val_sel)]

    eff_bs = args.micro_batch_size * args.grad_accum
    needed_train = args.opt_steps * eff_bs
    # Cycle cleanly if opt_steps * eff_bs exceeds pool
    chosen_train = [train_indices[i % len(train_indices)] for i in range(needed_train)]

    train_ds = OpenMHCDailyMAEDataset(hf_dataset, chosen_train, means, stds, channels, eps)
    val_ds = OpenMHCDailyMAEDataset(hf_dataset, val_indices, means, stds, channels, eps)

    train_loader = DataLoader(train_ds, batch_size=args.micro_batch_size, shuffle=False, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.micro_batch_size, shuffle=False, num_workers=0)

    module = LSM2Module(
        seq_length=1440,
        patch_size=10,
        in_channels=19,
        embed_dim=384,
        depth=12,
        num_heads=6,
        decoder_embed_dim=256,
        decoder_depth=4,
        decoder_num_heads=4,
        mlp_ratio=4.0,
        qkv_bias=True,
        norm_pix_loss=False,
        dropout_removal_ratio=0.5,
        mask_ratio=0.5,
        use_hybrid_loss=True,
        continuous_channels=(0, 1, 2, 3, 4, 5, 6),
        channel_weights=None,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        scheduler="cosine",
        warmup_ratio=args.warmup_ratio,
        eta_min=0.0,
        betas=(0.9, 0.95),
    ).to(device)

    n_params = sum(p.numel() for p in module.parameters())
    logger.info(
        "LSM-2 initialized: %.2fM params | train_pool=%d, val_eval=%d | steps=%d (eff_bs=%d, samples=%d) on %s",
        n_params / 1e6,
        len(train_indices),
        len(val_indices),
        args.opt_steps,
        eff_bs,
        needed_train,
        device,
    )

    optimizer = torch.optim.AdamW(
        module.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    warmup_steps = max(1, int(args.warmup_ratio * args.opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, args.opt_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    release_dir = args.out_dir / "release"
    release_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = release_dir / "lsm2_retrained.ckpt"

    init_val_loss = evaluate_val_loss(module, val_loader, device, seed=args.seed, use_bf16=args.bf16)
    logger.info("Step 0 (random init) val_loss = %.4f", init_val_loss)

    history: list[dict] = [{"step": 0, "val_loss": init_val_loss, "train_loss": None, "lr": 0.0, "elapsed_s": 0.0}]
    best_val_loss = init_val_loss
    best_step = 0
    save_lightning_compatible_ckpt(module, best_ckpt_path, step=0, val_loss=init_val_loss)

    module.train()
    optimizer.zero_grad()
    t_fit0 = time.perf_counter()
    step = 0
    accum_loss = 0.0
    micro_in_step = 0
    window_losses: list[float] = []

    amp_train = args.bf16 and device.type in ("xpu", "cuda")
    for xb in train_loader:
        xb = xb.to(device)
        im = create_inherited_mask(xb, module.patch_size)
        x_filled = torch.nan_to_num(xb, nan=0.0)
        if amp_train:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss, _, _ = module(x_filled, im)
        else:
            loss, _, _ = module(x_filled, im)
        scaled = loss / float(args.grad_accum)
        scaled.backward()
        accum_loss += float(loss.item())
        micro_in_step += 1

        if micro_in_step == args.grad_accum:
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            step_loss = accum_loss / float(args.grad_accum)
            window_losses.append(step_loss)
            accum_loss = 0.0
            micro_in_step = 0

            if step % 10 == 0 or step == args.opt_steps:
                elapsed = time.perf_counter() - t_fit0
                avg_l = float(np.mean(window_losses[-10:]))
                cur_lr = float(optimizer.param_groups[0]["lr"])
                eta = elapsed / step * (args.opt_steps - step)
                logger.info(
                    "Step %d/%d | train_loss=%.4f | lr=%.2e | elapsed=%.1fs | ETA=%.1fs",
                    step,
                    args.opt_steps,
                    avg_l,
                    cur_lr,
                    elapsed,
                    eta,
                )

            if step % args.eval_every == 0 or step == args.opt_steps:
                val_loss = evaluate_val_loss(module, val_loader, device, seed=args.seed, use_bf16=args.bf16)
                elapsed = time.perf_counter() - t_fit0
                avg_l = float(np.mean(window_losses[-args.eval_every :]))
                history.append(
                    {
                        "step": step,
                        "train_loss": avg_l,
                        "val_loss": val_loss,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "elapsed_s": float(elapsed),
                    }
                )
                logger.info("Step %d eval: val_loss=%.4f (best=%.4f @ step %d)", step, val_loss, best_val_loss, best_step)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_step = step
                    save_lightning_compatible_ckpt(module, best_ckpt_path, step=step, val_loss=val_loss)

            if step >= args.opt_steps:
                break

    fit_seconds = time.perf_counter() - t_fit0
    shutil.copy2(stats_path, release_dir / "normalization_stats.json")
    write_manifest(
        release_dir,
        kind="lsm2",
        arch={
            "seq_length": 1440,
            "patch_size": 10,
            "in_channels": 19,
            "embed_dim": 384,
            "depth": 12,
            "num_heads": 6,
            "decoder_embed_dim": 256,
            "decoder_depth": 4,
            "decoder_num_heads": 4,
            "mlp_ratio": 4.0,
            "mask_ratio": 0.5,
        },
        checkpoint="lsm2_retrained.ckpt",
        normalization_stats="normalization_stats.json",
        provenance={
            "seed": args.seed,
            "device": device_str,
            "opt_steps": args.opt_steps,
            "effective_batch_size": eff_bs,
            "samples_seen": needed_train,
            "init_val_loss": init_val_loss,
            "best_val_loss": best_val_loss,
            "best_step": best_step,
            "fit_seconds": float(fit_seconds),
            "paper_budget_note": "Reduced-budget laptop XPU pretraining vs paper 1,040,875 steps (45 A100 GPU-h)",
        },
    )

    # Verify reload via official LSM2Imputer.from_release
    from openmhc.imputers import LSM2Imputer

    imp = LSM2Imputer.from_release(release_dir, version="full", data_dir=data_root, device=device_str, inference_batch_size=4)
    dummy_x = np.zeros((1, 19, 1440), dtype=np.float32)
    dummy_obs = np.ones((1, 19, 1440), dtype=np.float32)
    dummy_tgt = np.zeros((1, 19, 1440), dtype=np.float32)
    dummy_tgt[:, :, :60] = 1.0
    out_imp = imp.impute(dummy_x, dummy_obs, dummy_tgt)
    assert out_imp.shape == (1, 19, 1440) and np.isfinite(out_imp).all()

    summary = {
        "model": "lsm2_daily_retrained",
        "n_params": n_params,
        "seed": args.seed,
        "device": device_str,
        "opt_steps": args.opt_steps,
        "effective_batch_size": eff_bs,
        "samples_seen": needed_train,
        "total_retained_train_days": len(train_indices),
        "val_eval_days": len(val_indices),
        "init_val_loss": init_val_loss,
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "fit_seconds": float(fit_seconds),
        "total_seconds": float(time.perf_counter() - t0),
        "release_dir": str(release_dir),
        "reload_smoke_ok": True,
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("LSM-2 pretraining COMPLETE: val_loss %.4f -> %.4f in %.1fs", init_val_loss, best_val_loss, fit_seconds)


if __name__ == "__main__":
    main()
