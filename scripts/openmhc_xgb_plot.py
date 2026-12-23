"""Generate publication-grade figures for OpenMHC Track 1 XGBoost optimization report.

Reads audited B=1,000 CSV/JSON outputs from `docs/results/openmhc_xgb_opt/` and
writes crisp 300-DPI PNG + SVG figures to `docs/results/openmhc_xgb_opt/figures/`.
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
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    }
)

DISPLAY = {
    "linear": "Linear (+Demo, Official Ref)",
    "linear_nodemo": "Linear (No-Demo)",
    "multirocket": "MultiRocket (Repro)",
    "hfref_xgboost": "HF Ref: XGBoost (495)",
    "hfref_lsm2": "HF Ref: LSM-2 (Full History)",
    "lsm2_official": "LSM-2 Official (k<=5d, Lin.)",
    "lsm2_official_demo": "LSM-2 Official (k<=5d, Lin.) + Demo",
    "lsm2_xgb_pca50": "Stage 4: LSM-2 (PCA-50 -> XGB)",
    "lsm2_xgb_raw384": "Stage 4: LSM-2 (Raw 384 -> XGB)",
    "lsm2_xgb_pca50_demo": "Stage 4: LSM-2 (PCA-50 -> XGB) + Demo",
    "xgb_official_495": "XGBoost Official (495, Repro)",
    "xgb_tuned_495": "Stage 1: Tuned CV-XGB (495)",
    "xgb_tuned_no_arima_cc": "Stage 1: Tuned CV-XGB (No ARIMA/CC)",
    "xgb_v2_m1": "Stage 2: +M1 (Phys. Coupling)",
    "xgb_v2_m12": "Stage 2: +M1+M2 (Wear/States)",
    "xgb_v2_full": "Stage 2: +M1+M2+M3 (V2 Full)",
    "xgb_v2_full_no_n": "Stage 4: V2 Full (No sp_stat_N)",
    "xgb_v2_plus_all_off": "Stage 2: V2 + All 495 Off.",
    "fusion_late_lsm2_xgb_v2": "Stage 3: Late Fusion (LSM-2 + V2)",
    "fusion_feat_lsm2_xgb_v2": "Stage 3: Feat Fusion (LSM-2 + V2)",
    "xgb_official_495_demo": "XGBoost Official (495) + Demo",
    "xgb_tuned_495_demo": "Tuned CV-XGB (495) + Demo",
    "xgb_v2_full_demo": "Optimized XGB (V2) + Demo",
    "fusion_late_lsm2_xgb_v2_demo": "Late Fusion (LSM-2 + V2) + Demo",
    "fusion_feat_lsm2_xgb_v2_demo": "Feat Fusion (LSM-2 + V2) + Demo",
}

DOMAINS = [
    ("Demographics", "Demo (2)"),
    ("Body metrics and biomarkers", "Body/Bio (8)"),
    ("Sleep and lifestyle", "Sleep/Life (5)"),
    ("Mental well-being", "Mental (5)"),
    ("Medical conditions", "Medical (12)"),
]


def _lbl(m: str) -> str:
    return DISPLAY.get(m, m)


def _color(m: str) -> str:
    if m.startswith("hfref_"):
        return "#7F8C8D"
    if "fusion" in m:
        return "#7570B3"
    if m.startswith("lsm2_xgb"):
        return "#009E73"
    if "lsm2" in m:
        return "#1B9E77"
    if m == "xgb_v2_full_no_n":
        return "#C84B31"
    if "v2" in m:
        return "#D95F02"
    if "tuned" in m:
        return "#E6AB02"
    if "xgb_official" in m:
        return "#377EB8"
    return "#4C566A"


def _skill_lookup(skill_df: pd.DataFrame, method: str, scope: str) -> tuple[float, float, float]:
    sub = skill_df[(skill_df["method"] == method) & (skill_df["scope"] == scope)]
    if sub.empty:
        return np.nan, np.nan, np.nan
    r = sub.iloc[0]
    pt = float(r["point"]) if pd.notna(r["point"]) else float(r["mean"])
    return pt, float(r["ci_lo"]), float(r["ci_hi"])


def plot_fig1_ablation(res_dir: Path, fig_dir: Path) -> None:
    skill = pd.read_csv(res_dir / "skill_scores_vs_linear.csv")
    order = [
        "linear_nodemo",
        "linear",
        "multirocket",
        "hfref_xgboost",
        "xgb_official_495",
        "xgb_tuned_495",
        "xgb_tuned_no_arima_cc",
        "xgb_v2_m1",
        "xgb_v2_m12",
        "xgb_v2_full",
        "xgb_v2_plus_all_off",
        "lsm2_official",
        "hfref_lsm2",
        "fusion_feat_lsm2_xgb_v2",
        "fusion_late_lsm2_xgb_v2",
    ]
    present = [m for m in order if m in set(skill["method"])]
    pts, los, his = [], [], []
    for m in present:
        p, lo, hi = _skill_lookup(skill, m, "Overall")
        pts.append(p)
        los.append(lo)
        his.append(hi)

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    ax = axes[0]
    y = np.arange(len(present))
    vals = np.array(pts)
    ci_lo = np.array(los)
    ci_hi = np.array(his)
    ax.barh(y, vals, color=[_color(m) for m in present], alpha=0.88, height=0.68, edgecolor="white")
    ax.errorbar(
        vals,
        y,
        xerr=[np.maximum(0.0, vals - ci_lo), np.maximum(0.0, ci_hi - vals)],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.2,
        capsize=3,
    )
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    if "hfref_lsm2" in present:
        lsm_v = vals[present.index("hfref_lsm2")]
        ax.axvline(lsm_v, color="#1B9E77", linestyle=":", linewidth=1.3, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([_lbl(m) for m in present])
    ax.set_xlabel("Overall Skill Score vs. Official Linear (+Demo) [95% Bootstrap CI, B=1,000]")
    ax.set_title("A. Pure Wearable Progression: Stage 0 -> Stage 1 -> Stage 2 -> Fusion")
    for yi, v, lo, hi in zip(y, vals, ci_lo, ci_hi):
        if v >= 0:
            ax.text(max(v, hi) + 0.006, yi, f"{v:+.3f}", va="center", ha="left", fontsize=8)
        else:
            ax.text(min(v, lo) - 0.006, yi, f"{v:+.3f}", va="center", ha="right", fontsize=8)
    ax.set_xlim(min(-0.18, np.nanmin(ci_lo) - 0.06), max(np.nanmax(ci_hi), np.nanmax(vals)) + 0.06)

    # Panel B: 5-Domain Heatmap (top-to-bottom matching Panel A inverted)
    ax2 = axes[1]
    rev = present[::-1]
    mat = np.full((len(rev), len(DOMAINS)), np.nan)
    for i, m in enumerate(rev):
        for j, (d_key, _) in enumerate(DOMAINS):
            mat[i, j], _, _ = _skill_lookup(skill, m, d_key)
    im = ax2.imshow(mat, cmap="RdYlGn", vmin=-0.15, vmax=0.45, aspect="auto")
    ax2.set_xticks(range(len(DOMAINS)))
    ax2.set_xticklabels([lbl for _, lbl in DOMAINS], rotation=15, ha="right")
    ax2.set_yticks(range(len(rev)))
    ax2.set_yticklabels([_lbl(m) for m in rev])
    ax2.set_title("B. 5-Domain Skill Score Breakdown (32 Tasks)")
    ax2.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                col = "white" if mat[i, j] < -0.04 or mat[i, j] > 0.34 else "#111111"
                ax2.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=8, color=col)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Domain Skill Score")

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig1_xgb_ablation_progression.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_demo_2x2(res_dir: Path, fig_dir: Path) -> None:
    skill = pd.read_csv(res_dir / "skill_scores_vs_linear.csv")
    pairs = [
        ("Linear (38-d)", "linear_nodemo", "linear"),
        ("Official XGB (495)", "xgb_official_495", "xgb_official_495_demo"),
        ("Tuned CV-XGB (495)", "xgb_tuned_495", "xgb_tuned_495_demo"),
        ("LSM-2 (Linear Probe)", "lsm2_official", "lsm2_official_demo"),
        ("LSM-2 (XGB Head)", "lsm2_xgb_pca50", "lsm2_xgb_pca50_demo"),
        ("Optimized XGB (V2)", "xgb_v2_full", "xgb_v2_full_demo"),
        ("Late Fusion (LSM-2+V2)", "fusion_late_lsm2_xgb_v2", "fusion_late_lsm2_xgb_v2_demo"),
    ]
    present = [(lbl, a, b) for lbl, a, b in pairs if a in set(skill["method"]) and b in set(skill["method"])]
    if not present:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4))
    x = np.arange(len(present))
    w = 0.36

    for ax, scope, title in [
        (axes[0], "Overall", "A. Overall Skill Score (32 Tasks): No-Demo vs. +Demo"),
        (axes[1], "Medical conditions", "B. Medical Conditions (12 Tasks): No-Demo vs. +Demo"),
    ]:
        v_no, lo_no, hi_no = [], [], []
        v_dm, lo_dm, hi_dm = [], [], []
        for _, a, b in present:
            p1, l1, h1 = _skill_lookup(skill, a, scope)
            p2, l2, h2 = _skill_lookup(skill, b, scope)
            v_no.append(p1); lo_no.append(l1); hi_no.append(h1)
            v_dm.append(p2); lo_dm.append(l2); hi_dm.append(h2)
        v_no, lo_no, hi_no = np.array(v_no), np.array(lo_no), np.array(hi_no)
        v_dm, lo_dm, hi_dm = np.array(v_dm), np.array(lo_dm), np.array(hi_dm)

        b1 = ax.bar(x - w / 2, v_no, width=w, color="#4C78A8", alpha=0.88, label="Wearable Only (No Demo)")
        b2 = ax.bar(x + w / 2, v_dm, width=w, color="#D95F02", alpha=0.88, label="Wearable + Demographics (Aligned)")
        ax.errorbar(
            x - w / 2, v_no,
            yerr=[np.maximum(0.0, v_no - lo_no), np.maximum(0.0, hi_no - v_no)],
            fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.5,
        )
        ax.errorbar(
            x + w / 2, v_dm,
            yerr=[np.maximum(0.0, v_dm - lo_dm), np.maximum(0.0, hi_dm - v_dm)],
            fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.5,
        )
        ax.axhline(0.0, color="#333333", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([p[0] for p in present], rotation=18, ha="right")
        ax.set_ylabel("Skill Score vs. Official Linear (+Demo)")
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper left")
        for xi, v1, h1, l1, v2, h2, l2 in zip(x, v_no, hi_no, lo_no, v_dm, hi_dm, lo_dm):
            ax.text(xi - w / 2, (max(v1, h1) + 0.006) if v1 >= 0 else (min(v1, l1) - 0.006), f"{v1:+.3f}", ha="center", va="bottom" if v1 >= 0 else "top", fontsize=7.5)
            ax.text(xi + w / 2, (max(v2, h2) + 0.006) if v2 >= 0 else (min(v2, l2) - 0.006), f"{v2:+.3f}", ha="center", va="bottom" if v2 >= 0 else "top", fontsize=7.5)
        y_lo = min(np.nanmin(lo_no), np.nanmin(lo_dm), 0.0)
        y_hi = max(np.nanmax(hi_no), np.nanmax(hi_dm), 0.0)
        pad = (y_hi - y_lo) * 0.14
        ax.set_ylim(y_lo - pad * 0.7, y_hi + pad)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig2_demographics_2x2.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_per_task_gains(res_dir: Path, fig_dir: Path) -> None:
    pt = pd.read_csv(res_dir / "per_task_metrics.csv")
    piv = pt.pivot(index=["domain", "task", "task_type"], columns="method", values="metric_value").reset_index()
    req = ["hfref_xgboost", "xgb_v2_full", "hfref_lsm2"]
    if not all(c in piv.columns for c in req):
        return
    piv["delta_v2_vs_off"] = piv["xgb_v2_full"] - piv["hfref_xgboost"]
    dom_order = {d: i for i, (d, _) in enumerate(DOMAINS)}
    piv["d_ord"] = piv["domain"].map(dom_order)
    piv = piv.sort_values(["d_ord", "delta_v2_vs_off"], ascending=[True, True]).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 10.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Dot comparison (HF XGB 495 -> V2 XGB vs HF LSM-2 & Late Fusion)
    ax = axes[0]
    y = np.arange(len(piv))
    for yi, r in piv.iterrows():
        x0, x1 = r["hfref_xgboost"], r["xgb_v2_full"]
        col = "#1B9E77" if x1 >= x0 else "#D62728"
        ax.plot([x0, x1], [yi, yi], color=col, linewidth=1.8, alpha=0.8, zorder=1)
    ax.scatter(piv["hfref_xgboost"], y, color="#7F8C8D", s=38, label="HF Ref: XGBoost (495)", zorder=3)
    ax.scatter(piv["xgb_v2_full"], y, color="#D95F02", marker="^", s=48, label="Optimized XGB (V2, No-Demo)", zorder=4)
    ax.scatter(piv["hfref_lsm2"], y, color="#1B9E77", marker="s", s=34, alpha=0.85, label="HF Ref: LSM-2 (Full)", zorder=3)
    if "fusion_late_lsm2_xgb_v2" in piv.columns:
        ax.scatter(piv["fusion_late_lsm2_xgb_v2"], y, color="#7570B3", marker="D", s=30, alpha=0.9, label="Late Fusion (LSM-2 + V2)", zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"[{r['domain'][:4]}] {r['task']}" for _, r in piv.iterrows()], fontsize=8)
    ax.set_xlabel("Primary Task Metric (Binary: AUPRC | Ordinal: Spearman rho | Regression: Pearson r)")
    ax.set_title("A. Per-Task Metric Shift: Official XGBoost (495) -> Optimized XGB (V2) vs. LSM-2")
    ax.legend(frameon=False, loc="lower right")

    # Panel B: Delta bar chart (xgb_v2_full - hfref_xgboost)
    ax2 = axes[1]
    deltas = piv["delta_v2_vs_off"].to_numpy()
    cols = ["#1B9E77" if d >= 0 else "#D62728" for d in deltas]
    ax2.barh(y, deltas, color=cols, alpha=0.85, height=0.68)
    ax2.axvline(0.0, color="#222222", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Metric Gain (Optimized XGB V2 - Official XGBoost 495)")
    ax2.set_title(f"B. Per-Task Gain ({int((deltas > 0).sum())}/32 Improved)")
    for yi, d in zip(y, deltas):
        ax2.text(d + (0.004 if d >= 0 else -0.004), yi, f"{d:+.3f}", va="center", ha="left" if d >= 0 else "right", fontsize=7.5)
    ax2.set_xlim(min(-0.08, deltas.min() - 0.03), max(0.14, deltas.max() + 0.035))

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig3_per_task_gains.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_fairness_diagnostics(res_dir: Path, fig_dir: Path) -> None:
    sg_path = res_dir / "subgroup_fairness.csv"
    sum_path = res_dir / "summary.json"
    if not sg_path.exists() or not sum_path.exists():
        return
    sg = pd.read_csv(sg_path)
    summary = json.loads(sum_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: S_worst subgroup fairness
    keep = [
        "linear_nodemo",
        "hfref_xgboost",
        "xgb_official_495",
        "xgb_tuned_495",
        "xgb_v2_full",
        "lsm2_official",
        "hfref_lsm2",
        "fusion_late_lsm2_xgb_v2",
        "xgb_v2_full_demo",
        "lsm2_official_demo",
        "fusion_late_lsm2_xgb_v2_demo",
    ]
    sub = sg[sg["method"].isin(keep)].copy()
    sub = sub.sort_values("S_worst", ascending=True)
    ax = axes[0]
    y = np.arange(len(sub))
    ax.barh(y, sub["S_worst"], color=[_color(m) for m in sub["method"]], alpha=0.88, height=0.68)
    for col_sg, mk, c_sg, lbl_sg in [
        ("age_lt_40", "o", "#1F77B4", "Age <40"),
        ("age_ge_40", "s", "#FF7F0E", "Age >=40"),
        ("male", "^", "#2CA02C", "Male"),
        ("female", "v", "#9467BD", "Female"),
    ]:
        if col_sg in sub.columns:
            ax.scatter(sub[col_sg], y, marker=mk, s=26, color=c_sg, alpha=0.85, label=lbl_sg, zorder=4)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([_lbl(m) for m in sub["method"]])
    ax.set_xlabel("Subgroup Skill Score vs. Official Linear (Bar = Worst Subgroup S_worst)")
    ax.set_title("A. Subgroup Fairness Across Age & Sex")
    ax.legend(frameon=False, loc="lower right", ncol=2)

    # Panel B: Early-stopped average tree count for xgb_v2_full across 32 tasks
    ax2 = axes[1]
    diag = summary.get("run_metadata", {}).get("xgb_v2_full", {}).get("diagnostics") or {}
    if diag:
        d_rows = [(k, v["avg_best_trees"], v["task_type"], v["selected_cfg"]) for k, v in diag.items()]
        d_df = pd.DataFrame(d_rows, columns=["task", "trees", "task_type", "cfg"]).sort_values("trees", ascending=True)
        y2 = np.arange(len(d_df))
        t_colors = {"binary": "#377EB8", "ordinal": "#E6AB02", "regression": "#D95F02"}
        from matplotlib.patches import Patch

        ax2.barh(y2, d_df["trees"], color=[t_colors.get(t, "#666") for t in d_df["task_type"]], alpha=0.85, height=0.72)
        ax2.axvline(1000, color="#D62728", linestyle="--", linewidth=1.2)
        ax2.set_yticks(y2)
        ax2.set_yticklabels([f"{r['task']} ({r['cfg']})" for _, r in d_df.iterrows()], fontsize=7.2)
        ax2.set_xlabel("Mean Early-Stopped Trees (5-Fold CV, lr=0.05)")
        ax2.set_title("B. Task-Adaptive Early Stopping (xgb_v2_full)")
        handles = [
            Patch(facecolor="#377EB8", alpha=0.85, label="Binary"),
            Patch(facecolor="#E6AB02", alpha=0.85, label="Ordinal"),
            Patch(facecolor="#D95F02", alpha=0.85, label="Regression"),
            plt.Line2D([0], [0], color="#D62728", linestyle="--", linewidth=1.2, label="Official Fixed (1,000)"),
        ]
        ax2.legend(handles=handles, frameon=False, loc="lower right", fontsize=8)
    else:
        ax2.text(0.5, 0.5, "No diagnostics available", ha="center", va="center", transform=ax2.transAxes)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig4_fairness_and_diagnostics.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_stage4_controls(res_dir: Path, fig_dir: Path) -> None:
    skill = pd.read_csv(res_dir / "skill_scores_vs_linear.csv")
    paired_path = res_dir / "paired_comparisons.csv"
    if not paired_path.exists():
        return
    paired = pd.read_csv(paired_path)
    p_ov = paired[paired["scope"] == "Overall"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Controlled comparison (Linear Probe vs Nonlinear XGB Head vs V2 No-N vs Fusion)
    ax = axes[0]
    order = [
        "lsm2_official",
        "hfref_lsm2",
        "lsm2_xgb_pca50",
        "lsm2_xgb_raw384",
        "xgb_v2_full_no_n",
        "xgb_v2_full",
        "fusion_feat_lsm2_xgb_v2",
        "lsm2_official_demo",
        "lsm2_xgb_pca50_demo",
        "xgb_v2_full_demo",
        "fusion_late_lsm2_xgb_v2_demo",
    ]
    present = [m for m in order if m in set(skill["method"])]
    pts, los, his = [], [], []
    for m in present:
        p, lo, hi = _skill_lookup(skill, m, "Overall")
        pts.append(p)
        los.append(lo)
        his.append(hi)
    y = np.arange(len(present), dtype=float)
    sep_idx = present.index("lsm2_official_demo") if "lsm2_official_demo" in present else None
    if sep_idx is not None:
        y[sep_idx:] += 0.65
    vals, ci_lo, ci_hi = np.array(pts), np.array(los), np.array(his)
    ax.barh(y, vals, color=[_color(m) for m in present], alpha=0.88, height=0.64, edgecolor="white")
    ax.errorbar(
        vals,
        y,
        xerr=[np.maximum(0.0, vals - ci_lo), np.maximum(0.0, ci_hi - vals)],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.1,
        capsize=2.8,
    )
    xmax = max(np.nanmax(ci_hi), np.nanmax(vals)) + 0.055
    if sep_idx is not None:
        sep_y = (y[sep_idx - 1] + y[sep_idx]) / 2.0
        ax.axhline(sep_y, color="#555555", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.text(xmax - 0.005, sep_y - 0.12, "Wearable Only (No-Demo)", fontsize=8.0, color="#333333", va="top", ha="right", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
        ax.text(xmax - 0.005, sep_y + 0.12, "Aligned +Demo", fontsize=8.0, color="#333333", va="bottom", ha="right", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
    ax.set_yticks(y)
    ax.set_yticklabels([_lbl(m) for m in present], fontsize=8.4)
    ax.set_xlabel("Overall Skill Score vs. Official Linear (+Demo) [95% CI]")
    ax.set_title("A. Disentangling Classifier Head, Day-Count Proxy & Fusion")
    for yi, v, hi in zip(y, vals, ci_hi):
        ax.text(max(v, hi) + 0.005, yi, f"{v:+.4f}", va="center", ha="left", fontsize=7.8)
    ax.set_xlim(0.0, xmax)

    # Panel B: Direct Paired Cluster Bootstrap Forest Plot (B=1,000, 95% CI)
    ax2 = axes[1]
    forest_specs = [
        ("xgb_v2_full_no_n", "xgb_v2_full", "Day-count removal: V2 (No-N) vs V2 Full"),
        ("lsm2_xgb_pca50", "lsm2_official", "Head effect: LSM-2 (PCA50->XGB) vs Lin."),
        ("lsm2_xgb_raw384", "lsm2_official", "Head effect: LSM-2 (Raw384->XGB) vs Lin."),
        ("lsm2_xgb_pca50_demo", "lsm2_official_demo", "Head effect (+Demo): LSM-2 XGB vs Lin."),
        ("fusion_late_lsm2_xgb_v2", "xgb_v2_full", "Fusion > V2 (No-Demo): Late vs V2 Full"),
        ("fusion_feat_lsm2_xgb_v2", "xgb_v2_full", "Fusion > V2 (No-Demo): Feat vs V2 Full"),
        ("fusion_late_lsm2_xgb_v2_demo", "xgb_v2_full_demo", "Fusion > V2 (+Demo): Late vs V2+Demo"),
        ("fusion_feat_lsm2_xgb_v2_demo", "xgb_v2_full_demo", "Fusion > V2 (+Demo): Feat vs V2+Demo"),
        ("xgb_v2_full_demo", "lsm2_xgb_pca50_demo", "Same XGB head (+Demo): V2 vs LSM-2"),
        ("xgb_v2_full_no_n", "lsm2_xgb_raw384", "Same XGB head (No-N): V2 vs LSM-2 Raw384"),
        ("xgb_v2_full_no_n", "hfref_lsm2", "No-N V2 vs Full-History LSM-2"),
        ("fusion_feat_lsm2_xgb_v2", "lsm2_xgb_raw384", "Fusion > LSM-2 (Same XGB): Feat vs Raw384"),
        ("fusion_late_lsm2_xgb_v2", "hfref_lsm2", "Fusion > Full LSM-2 (No-Demo): Late"),
        ("fusion_late_lsm2_xgb_v2_demo", "lsm2_official_demo", "Fusion > LSM-2 (+Demo): Late"),
    ]
    rows_f = []
    for ma, mb, label in forest_specs:
        sub = p_ov[(p_ov["method"] == ma) & (p_ov["baseline"] == mb)]
        if not sub.empty:
            r = sub.iloc[0]
            rows_f.append((label, float(r["point"]), float(r["ci_lo"]), float(r["ci_hi"]), bool(r["strictly_pos_95ci"]), int(r["tasks_win"]), int(r["tasks_loss"])))

    y2 = np.arange(len(rows_f))
    pts2 = np.array([r[1] for r in rows_f])
    lo2 = np.array([r[2] for r in rows_f])
    hi2 = np.array([r[3] for r in rows_f])
    cols2 = ["#1B9E77" if r[4] else "#7F8C8D" for r in rows_f]
    ax2.axvline(0.0, color="#D62728", linestyle="--", linewidth=1.2, alpha=0.9)
    ax2.errorbar(
        pts2,
        y2,
        xerr=[np.maximum(0.0, pts2 - lo2), np.maximum(0.0, hi2 - pts2)],
        fmt="o",
        color="#222222",
        ecolor="#444444",
        elinewidth=1.4,
        capsize=3.0,
        markersize=4.5,
        zorder=3,
    )
    ax2.scatter(pts2, y2, color=cols2, s=46, zorder=4)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in rows_f], fontsize=8.2)
    ax2.set_xlabel("Paired Skill Score (Method vs. Reference) [95% Cluster Bootstrap CI, B=1,000]")
    ax2.set_title("B. Direct Paired Bootstrap Significance Tests (Green = 95% CI > 0)")
    for yi, (_, p, lo, hi, _, w_c, l_c) in enumerate(rows_f):
        ax2.text(max(p, hi) + 0.004, yi, f"{p:+.4f} ({w_c}W/{l_c}L)", va="center", ha="left", fontsize=7.6)
    ax2.set_xlim(min(-0.025, np.nanmin(lo2) - 0.01), max(np.nanmax(hi2), np.nanmax(pts2)) + 0.052)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"fig5_stage4_controls_and_paired_ci.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot OpenMHC Track 1 XGBoost optimization figures")
    ap.add_argument("--results-dir", default=str(REPO_ROOT / "docs" / "results" / "openmhc_xgb_opt"))
    args = ap.parse_args()
    res_dir = Path(args.results_dir).resolve()
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_ablation(res_dir, fig_dir)
    plot_fig2_demo_2x2(res_dir, fig_dir)
    plot_fig3_per_task_gains(res_dir, fig_dir)
    plot_fig4_fairness_diagnostics(res_dir, fig_dir)
    plot_fig5_stage4_controls(res_dir, fig_dir)
    print(f"Saved 5 figures (PNG+SVG) -> {fig_dir}")


if __name__ == "__main__":
    main()
