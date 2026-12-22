"""Generate publication-grade figures for OpenMHC TSFM reproduction report.

Reads ONLY the compact audited CSV/JSON outputs in `docs/results/openmhc_repro/` and
optional training histories from `.local/openmhc-repro/trained_releases/`, saving crisp
300-DPI PNG + SVG figures into `docs/results/openmhc_repro/figures/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    }
)

MODEL_DISPLAY = {
    "seasonal_naive": "Seasonal Naive (Ref)",
    "dlinear_official": "DLinear (Official Rel.)",
    "dlinear_retrained": "DLinear (Self-Trained, Full)",
    "mixlinear_official": "MixLinear (Official Rel.)",
    "mixlinear_retrained": "MixLinear (Self-Trained, Full)",
    "segrnn_official": "SegRNN (Official Rel.)",
    "segrnn_retrained": "SegRNN (Self-Trained, Full)",
    "chronos2_zeroshot_ctx336": "Chronos-2 Zero-Shot (ctx=336)",
    "chronos2_official_ft_ctx336": "Chronos-2 Official FT (ctx=336)",
    "chronos2_lora_retrained_ctx336": "Chronos-2 Self-LoRA (ctx=336)",
    "hfref_chronos2_zeroshot": "HF Ref: Chronos-2 ZS (ctx=8192)",
    "hfref_chronos2_finetuned": "HF Ref: Chronos-2 FT (ctx=8192)",
    "hfref_toto_zeroshot_ctx4096": "HF Ref: Toto ZS (ctx=4096)",
    "hfref_toto_finetuned_ctx4096": "HF Ref: Toto FT (ctx=4096)",
    "locf": "LOCF (Ref)",
    "mean": "Global Mean",
    "linear": "Linear Interp / Baseline",
    "dlinear_imp_official": "DLinear Imp (Official Rel.)",
    "lsm2_official": "LSM-2 Daily (Official Rel.)",
    "lsm2_retrained": "LSM-2 Daily (Self-Pretrained)",
    "hfref_dlinear": "HF Ref: DLinear Imp (Full)",
    "hfref_lsm2": "HF Ref: LSM-2 Daily (Full)",
    "multirocket": "MultiRocket (Repro)",
    "hfref_multirocket": "HF Ref: MultiRocket",
    "hfref_xgboost": "HF Ref: XGBoost (Tabular)",
    "hfref_chronos2": "HF Ref: Chronos-2 FT (ctx=8192)",
    "chronos2_zeroshot": "Chronos-2 Zero-Shot (ctx=336)",
    "chronos2_official_ft": "Chronos-2 Official FT (ctx=336)",
    "chronos2_lora_retrained": "Chronos-2 Self-LoRA (ctx=336)",
}

TRACK1_DISPLAY_OVERRIDES = {
    "lsm2_official": "LSM-2 Official (k<=5d/user)",
    "lsm2_retrained": "LSM-2 Self-Pretrained (k<=5d/user)",
}


def _label(name: str, overrides: dict[str, str] | None = None) -> str:
    if overrides and name in overrides:
        return overrides[name]
    return MODEL_DISPLAY.get(name, name)


def _color_for_model(name: str) -> str:
    if name.startswith("hfref_"):
        return "#7F8C8D"
    if "retrained" in name or "lora" in name:
        return "#D95F02"
    if "official" in name:
        return "#1B9E77"
    if "zeroshot" in name:
        return "#7570B3"
    if name in ("seasonal_naive", "locf", "linear", "mean"):
        return "#4C566A"
    return "#377EB8"


def plot_track2b_overview(results_dir: Path, fig_dir: Path) -> None:
    fc_dir = results_dir / "track2b_forecasting"
    skill_path = fc_dir / "skill_scores_with_hfref.csv"
    if not skill_path.exists():
        return
    skill = pd.read_csv(skill_path)

    # Panel A: Overall Skill Score with 95% cluster bootstrap CI
    ov = skill[skill["scope"] == "overall_score"].copy()
    ov["val"] = ov["point"].fillna(ov["mean"])
    ov = ov.sort_values("val", ascending=True)

    # Panel B: 4-category breakdown for local + key HF ref models
    cats = ["activity_score", "physiology_score", "sleep_score", "workout_score"]
    cat_labels = ["Activity (5ch)", "Physiology (2ch)", "Sleep (2ch)", "Workout (10ch)"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    ax = axes[0]
    y = np.arange(len(ov))
    colors = [_color_for_model(m) for m in ov["model"]]
    vals = ov["val"].to_numpy()
    err_lo = np.maximum(0.0, vals - ov["ci_lo"].to_numpy())
    err_hi = np.maximum(0.0, ov["ci_hi"].to_numpy() - vals)
    ax.barh(y, vals, color=colors, alpha=0.88, height=0.68, edgecolor="white")
    ax.errorbar(vals, y, xerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([_label(m) for m in ov["model"]])
    ax.set_xlabel("Category-Balanced Skill Score vs. Seasonal Naive (95% Cluster Bootstrap CI)")
    ax.set_title("A. Track 2B Forecasting: Overall Skill Score (827 Users, 43,563 Windows)")
    ci_lo = ov["ci_lo"].to_numpy()
    ci_hi = ov["ci_hi"].to_numpy()
    for yi, v, lo, hi in zip(y, vals, ci_lo, ci_hi):
        if v >= 0:
            x_txt = max(v, hi) + 0.008
            ha = "left"
        else:
            x_txt = min(v, lo) - 0.008
            ha = "right"
        ax.text(x_txt, yi, f"{v:+.3f}", va="center", ha=ha, fontsize=8)
    ax.set_xlim(min(-0.06, ci_lo.min() - 0.06), max(ci_hi.max(), vals.max()) + 0.095)

    # Panel B: Category heatmap ordered by overall skill (top to bottom)
    ax2 = axes[1]
    ordered_models = list(ov["model"])[::-1]
    mat = np.full((len(ordered_models), len(cats)), np.nan)
    for i, m in enumerate(ordered_models):
        for j, c in enumerate(cats):
            sub = skill[(skill["model"] == m) & (skill["scope"] == c)]
            if not sub.empty:
                val = sub["point"].iloc[0]
                mat[i, j] = float(val) if pd.notna(val) else float(sub["mean"].iloc[0])
    im = ax2.imshow(mat, cmap="RdYlGn", vmin=-0.10, vmax=0.45, aspect="auto")
    ax2.set_xticks(range(len(cats)))
    ax2.set_xticklabels(cat_labels, rotation=15, ha="right")
    ax2.set_yticks(range(len(ordered_models)))
    ax2.set_yticklabels([_label(m) for m in ordered_models])
    ax2.set_title("B. Sensor-Category Skill Score Breakdown")
    ax2.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                txt_col = "white" if mat[i, j] < 0.02 or mat[i, j] > 0.36 else "#111111"
                ax2.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=8, color=txt_col)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Skill Score")

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig1_track2b_forecasting_overview.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(trained_root: Path, fig_dir: Path) -> None:
    """Plot validation/training loss trajectories for all locally trained models."""
    panels = []
    for name, title in [
        ("dlinear_retrained_seed42", "DLinear (Full 596k Win, MAE)"),
        ("mixlinear_retrained_seed42", "MixLinear (Full 596k Win, MAE)"),
        ("segrnn_retrained_seed42", "SegRNN (Full 596k Win, MAE)"),
        ("chronos2_lora_retrained", "Chronos-2 LoRA FT (r=16, XPU)"),
        ("lsm2_daily_retrained", "LSM-2 ViT-1D MAE Pretraining (XPU)"),
    ]:
        sp = trained_root / name / "train_summary.json"
        if not sp.exists():
            sp = trained_root / name / "train_summary_partial.json"
            if sp.exists():
                title = f"{title} [Paused @ Step 250]"
        if sp.exists():
            panels.append((name, title, json.loads(sp.read_text(encoding="utf-8"))))
    if not panels:
        return

    n = len(panels)
    ncols = 2 if n == 4 else min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, (name, title, data) in enumerate(panels):
        ax = axes_arr[idx]
        hist = data.get("history") or data.get("log_history") or data.get("epoch_history") or []
        if "lsm2" in name and isinstance(hist, list) and hist:
            steps = [h.get("step", h.get("opt_step", i + 1)) for i, h in enumerate(hist)]
            tr = [h.get("train_loss") for h in hist]
            va = [h.get("val_loss") for h in hist]
            tr_pts = [(s, v) for s, v in zip(steps, tr) if v is not None and np.isfinite(v)]
            va_pts = [(s, v) for s, v in zip(steps, va) if v is not None and np.isfinite(v)]
            if tr_pts:
                ax.plot([p[0] for p in tr_pts], [p[1] for p in tr_pts], "s-", label="Train Hybrid Loss", color="#377EB8", linewidth=1.8, markersize=4)
            if va_pts:
                ax.plot([p[0] for p in va_pts], [p[1] for p in va_pts], "o-", label="Val Hybrid Loss", color="#D95F02", linewidth=1.8, markersize=4.5)
            ax.set_xlabel("Optimizer Step (Effective BS=16)")
            ax.set_ylabel("AIM Hybrid Loss (MSE + BCE)")
        elif "chronos2" in name and isinstance(hist, list) and hist:
            tr_pts = [(h["step"], h["loss"]) for h in hist if "loss" in h and "step" in h]
            ev_pts = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h and "step" in h]
            if tr_pts:
                ax.plot([p[0] for p in tr_pts], [p[1] for p in tr_pts], label="Train Quantile Loss", color="#377EB8", linewidth=1.8)
            if ev_pts:
                ax.plot([p[0] for p in ev_pts], [p[1] for p in ev_pts], "s-", label="Val Quantile Loss", color="#D95F02", linewidth=1.8, markersize=4.5)
            ax.set_xlabel("Optimizer Step (Effective BS=760)")
            ax.set_ylabel("Chronos-2 Quantile Loss")
        elif isinstance(hist, list) and hist:
            eps = [h.get("epoch", i + 1) for i, h in enumerate(hist)]
            tr = [h.get("train_loss") for h in hist]
            va = [h.get("val_loss") for h in hist]
            if any(v is not None for v in tr):
                ax.plot(eps, tr, "o-", label="Train MAE", color="#377EB8", linewidth=1.8, markersize=3.5)
            if any(v is not None for v in va):
                ax.plot(eps, va, "s-", label="Val MAE", color="#D95F02", linewidth=1.8, markersize=3.5)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Scaled MAE Loss")
        else:
            tr_v = data.get("best_val_loss", data.get("final_val_loss"))
            ax.text(0.5, 0.5, f"Best/Final Val Loss:\n{tr_v}", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.legend(frameon=False)

    for j in range(len(panels), len(axes_arr)):
        axes_arr[j].axis("off")

    fig.suptitle("Self-Training Convergence Diagnostics on OpenMHC Full (Intel Arc XPU / CPU)", fontsize=12.5, y=1.02)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig2_training_convergence.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_track2a_imputation(results_dir: Path, fig_dir: Path) -> None:
    imp_dir = results_dir / "track2a_imputation"
    skill_path = imp_dir / "matched_cohort_skill_scores.csv"
    cohort_label = "Matched Cohort"
    sum_path = imp_dir / "summary.json"
    if skill_path.exists() and sum_path.exists():
        n_m = json.loads(sum_path.read_text(encoding="utf-8")).get("matched_cohort_all_local", {}).get("n_users")
        if n_m:
            cohort_label = f"Matched Cohort ({n_m} Unbiased Users)"
    if not skill_path.exists():
        skill_path = imp_dir / "full_cohort_skill_scores.csv"
        cohort_label = "Full Test Cohort (1,777 Users)"
    if not skill_path.exists():
        return
    df = pd.read_csv(skill_path)
    scenarios = ["random_noise", "temporal_slice", "signal_slice", "sleep_gap", "workout_gap", "intensity_failure"]
    sc_labels = ["Random\nNoise", "Temporal\nSlice", "Signal\nSlice", "Sleep\nGap", "Workout\nGap", "Intensity\nFailure"]

    ov = df[df["scope"] == "overall"].copy()
    ov["val"] = ov["point"].fillna(ov["mean"])
    ov = ov.sort_values("val", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    ax = axes[0]
    y = np.arange(len(ov))
    vals = ov["val"].to_numpy()
    err_lo = np.maximum(0.0, vals - ov["ci_lo"].to_numpy())
    err_hi = np.maximum(0.0, ov["ci_hi"].to_numpy() - vals)
    ax.barh(y, vals, color=[_color_for_model(m) for m in ov["method"]], alpha=0.88, height=0.62)
    ax.errorbar(vals, y, xerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([_label(m) for m in ov["method"]])
    ax.set_xlabel("Overall Skill Score vs. LOCF (95% Cluster Bootstrap CI)")
    ax.set_title(f"A. Track 2A Imputation: {cohort_label} Overall Skill")
    ci_lo = ov["ci_lo"].to_numpy()
    ci_hi = ov["ci_hi"].to_numpy()
    for yi, v, lo, hi in zip(y, vals, ci_lo, ci_hi):
        x_txt = (max(v, hi) + 0.025) if v >= 0 else (min(v, lo) - 0.025)
        ax.text(x_txt, yi, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlim(min(ci_lo.min(), vals.min()) - 0.42, max(ci_hi.max(), vals.max()) + 0.28)

    ax2 = axes[1]
    ordered = list(ov["method"])[::-1]
    mat = np.full((len(ordered), len(scenarios)), np.nan)
    for i, m in enumerate(ordered):
        for j, sc in enumerate(scenarios):
            sub = df[(df["method"] == m) & (df["scope"] == sc)]
            if not sub.empty:
                val = sub["point"].iloc[0]
                mat[i, j] = float(val) if pd.notna(val) else float(sub["mean"].iloc[0])
    im = ax2.imshow(mat, cmap="RdYlGn", vmin=-0.60, vmax=0.75, aspect="auto")
    ax2.set_xticks(range(len(scenarios)))
    ax2.set_xticklabels(sc_labels)
    ax2.set_yticks(range(len(ordered)))
    ax2.set_yticklabels([_label(m) for m in ordered])
    ax2.set_title("B. Per-Scenario Imputation Skill Score (6 Official Masks)")
    ax2.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                txt_col = "white" if mat[i, j] < -0.30 or mat[i, j] > 0.50 else "#111111"
                ax2.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=txt_col)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04).set_label("Skill Score")

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig3_track2a_imputation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_track1_downstream(results_dir: Path, fig_dir: Path) -> None:
    ds_dir = results_dir / "track1_downstream"
    sp = ds_dir / "skill_scores_with_hfref.csv"
    if not sp.exists():
        return
    df = pd.read_csv(sp)
    ov = df[df["scope"] == "Overall"].copy()
    ov["val"] = ov["point"].fillna(ov["mean"])
    ov = ov.sort_values("val", ascending=True)
    domains = sorted(s for s in df["scope"].unique() if s != "Overall")

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.4), gridspec_kw={"width_ratios": [1.08, 1.25]})
    ax = axes[0]
    y = np.arange(len(ov))
    vals = ov["val"].to_numpy()
    err_lo = np.maximum(0.0, vals - ov["ci_lo"].to_numpy())
    err_hi = np.maximum(0.0, ov["ci_hi"].to_numpy() - vals)
    ax.barh(y, vals, color=[_color_for_model(m) for m in ov["method"]], alpha=0.88, height=0.64)
    ax.errorbar(vals, y, xerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([_label(m, TRACK1_DISPLAY_OVERRIDES) for m in ov["method"]])
    ax.set_xlabel("Domain-Balanced Skill Score vs. Linear (95% Cluster Bootstrap CI)")
    ax.set_title("A. Track 1 Downstream (32 Tasks, 1,762 Users): Overall Skill")
    ci_lo = ov["ci_lo"].to_numpy()
    ci_hi = ov["ci_hi"].to_numpy()
    for yi, v, lo, hi in zip(y, vals, ci_lo, ci_hi):
        x_txt = (max(v, hi) + 0.006) if v >= 0 else (min(v, lo) - 0.006)
        ax.text(x_txt, yi, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlim(min(ci_lo.min(), vals.min()) - 0.080, max(ci_hi.max(), vals.max()) + 0.060)

    ax2 = axes[1]
    ordered = list(ov["method"])[::-1]
    mat = np.full((len(ordered), len(domains)), np.nan)
    for i, m in enumerate(ordered):
        for j, d in enumerate(domains):
            sub = df[(df["method"] == m) & (df["scope"] == d)]
            if not sub.empty:
                val = sub["point"].iloc[0]
                mat[i, j] = float(val) if pd.notna(val) else float(sub["mean"].iloc[0])
    im = ax2.imshow(mat, cmap="RdYlGn", vmin=-0.16, vmax=0.40, aspect="auto")
    ax2.set_xticks(range(len(domains)))
    ax2.set_xticklabels([d.replace("_", "\n") for d in domains], rotation=12, ha="right")
    ax2.set_yticks(range(len(ordered)))
    ax2.set_yticklabels([_label(m, TRACK1_DISPLAY_OVERRIDES) for m in ordered])
    ax2.set_title("B. 5-Domain Downstream Skill Score Breakdown")
    ax2.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                txt_col = "white" if mat[i, j] < -0.10 or mat[i, j] > 0.28 else "#111111"
                ax2.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=8, color=txt_col)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04).set_label("Skill Score")

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig4_track1_downstream.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_subgroup_fairness(results_dir: Path, fig_dir: Path) -> None:
    """Plot subgroup fairness (<40, >=40, Male, Female, S_worst) across tracks."""
    imp_sg = results_dir / "track2a_imputation" / "matched_cohort_subgroup_fairness.csv"
    imp_title = "Track 2A: Imputation (Matched)"
    sum_path = results_dir / "track2a_imputation" / "summary.json"
    if imp_sg.exists() and sum_path.exists():
        n_m = json.loads(sum_path.read_text(encoding="utf-8")).get("matched_cohort_all_local", {}).get("n_users")
        if n_m:
            imp_title = f"Track 2A: Imputation ({n_m}-User Matched)"
    if not imp_sg.exists():
        imp_sg = results_dir / "track2a_imputation" / "full_cohort_subgroup_fairness.csv"
        imp_title = "Track 2A: Imputation (Full 1,777 Users)"
    tracks = [
        ("Track 2B: Forecasting", results_dir / "track2b_forecasting" / "subgroup_fairness.csv", "model", None),
        (imp_title, imp_sg, "method", None),
        ("Track 1: Downstream (32 Tasks)", results_dir / "track1_downstream" / "subgroup_fairness.csv", "method", TRACK1_DISPLAY_OVERRIDES),
    ]
    avail = [(t, p, col, ov) for t, p, col, ov in tracks if p.exists()]
    if not avail:
        return

    fig, axes = plt.subplots(1, len(avail), figsize=(6.0 * len(avail), 6.0))
    axes_arr = np.atleast_1d(axes).ravel()
    sg_cols = ["age_lt_40", "age_ge_40", "male", "female", "S_worst"]
    sg_labels = ["Age <40", "Age >=40", "Male", "Female", "Worst (S_worst)"]
    markers = ["o", "s", "^", "D", "X"]
    colors = ["#1B9E77", "#377EB8", "#7570B3", "#E7298A", "#D95F02"]

    for ax, (title, path, mcol, ov_map) in zip(axes_arr, avail):
        df = pd.read_csv(path).sort_values("S_worst", ascending=True)
        y = np.arange(len(df))
        for c, lab, mk, col in zip(sg_cols, sg_labels, markers, colors):
            if c not in df.columns:
                continue
            ms = 7.5 if c == "S_worst" else 5.5
            ax.scatter(df[c], y, label=lab, marker=mk, color=col, s=ms ** 2, zorder=4 if c == "S_worst" else 3)
        ax.axvline(0.0, color="#333333", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([_label(m, ov_map) for m in df[mcol]])
        ax.set_xlabel("Subgroup Overall Skill Score")
        ax.set_title(title)
        leg_loc = "upper left" if "Forecasting" in title else "lower right"
        ax.legend(frameon=False, loc=leg_loc, fontsize=8)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig5_subgroup_fairness.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate OpenMHC reproduction figures")
    ap.add_argument("--results-dir", default=str(REPO_ROOT / "docs" / "results" / "openmhc_repro"))
    ap.add_argument("--trained-root", default=str(REPO_ROOT / ".local" / "openmhc-repro" / "trained_releases"))
    args = ap.parse_args()

    results_dir = Path(args.results_dir).resolve()
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    trained_root = Path(args.trained_root).resolve()

    plot_track2b_overview(results_dir, fig_dir)
    plot_training_curves(trained_root, fig_dir)
    plot_track2a_imputation(results_dir, fig_dir)
    plot_track1_downstream(results_dir, fig_dir)
    plot_subgroup_fairness(results_dir, fig_dir)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
