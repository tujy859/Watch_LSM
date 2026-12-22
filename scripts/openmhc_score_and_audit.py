"""Unified 3-track scoring, 1,000-draw cluster bootstrap, fairness & independent audit for OpenMHC reproduction.

Runs the exact official OpenMHC statistical engines across all three benchmark tracks:
- Track 2B (Forecasting): `forecasting_evaluation.metrics.bootstrap_skill_rank`
- Track 2A (Imputation): `imputation_evaluation.evaluation.bootstrap_skill_rank`
- Track 1 (Downstream, 32 tasks): `downstream_evaluation.evaluation.bootstrap_skill_rank`

Produces compact, reproducible CSV/JSON summaries under `docs/results/openmhc_repro/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from downstream_evaluation.evaluation.bootstrap_skill_rank import (
    aggregate_skill_rank as ds_aggregate_skill_rank,
    align_across_methods as ds_align_across_methods,
    compute_per_draw_errors as ds_compute_per_draw_errors,
    load_bootstrap_test_users as ds_load_test_users,
    reduce_substrate_to_point as ds_reduce_point,
)
from forecasting_evaluation.metrics import metric_spec as fc_spec
from forecasting_evaluation.metrics.bootstrap_skill_rank import (
    bootstrap_skill_rank as fc_bootstrap_skill_rank,
    compute_point_skill_rank as fc_compute_point_skill_rank,
)
from imputation_evaluation.evaluation.bootstrap_skill_rank import (
    aggregate_skill_rank as imp_aggregate_skill_rank,
    compute_per_draw_errors_from_per_user_errors as imp_compute_draws_from_pue,
    compute_point_skill_rank as imp_compute_point_skill_rank,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_demographics_groups(demo_parquet: Path) -> dict[str, set[str]]:
    """Build OpenMHC headline subgroup membership sets (<40, >=40, Male, Female)."""
    df = pd.read_parquet(demo_parquet)
    df["user_id"] = df["user_id"].astype(str)
    df["age_group"] = df["age_group"].astype(str)
    df["sex"] = df["sex"].astype(str).str.lower()
    return {
        "age_lt_40": set(df.loc[df["age_group"].isin(["18-29", "30-39"]), "user_id"]),
        "age_ge_40": set(df.loc[df["age_group"].isin(["40-49", "50-59", "60+"]), "user_id"]),
        "male": set(df.loc[df["sex"] == "male", "user_id"]),
        "female": set(df.loc[df["sex"] == "female", "user_id"]),
    }


def _load_forecasting_substrates(
    local_dir: Path,
    ref_dir: Path,
    include_ref_models: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    frames: list[pd.DataFrame] = []
    models: dict[str, dict[str, str]] = {}
    for p in sorted(local_dir.glob("*.parquet")):
        if p.stem.endswith("_with_auprc"):
            continue
        name = p.stem
        df = pd.read_parquet(p)
        df["model"] = name
        frames.append(df)
        models[name] = {"path": str(p), "display_name": name}
    if include_ref_models:
        for ref_stem in include_ref_models:
            rp = ref_dir / f"{ref_stem}.parquet"
            if not rp.exists():
                continue
            rname = f"hfref_{ref_stem}"
            df = pd.read_parquet(rp)
            df["model"] = rname
            frames.append(df)
            models[rname] = {"path": str(rp), "display_name": rname}
    if not frames:
        return pd.DataFrame(), {}
    return pd.concat(frames, ignore_index=True), models


def score_forecasting_track(
    local_dir: Path,
    ref_dir: Path,
    demo_groups: dict[str, set[str]],
    out_dir: Path,
    n_boot: int,
    seed: int,
) -> dict:
    """Score Track 2B forecasting (local models + optional HF ctx=8192/4096 references)."""
    logger.info("=== Scoring Track 2B (Forecasting) ===")
    # 1. Local-only pool (deterministic point estimates — <1s)
    local_df, local_models = _load_forecasting_substrates(local_dir, ref_dir, include_ref_models=None)
    if local_df.empty or "seasonal_naive" not in local_models:
        logger.warning("Forecasting substrates missing or no seasonal_naive; skipping Track 2B.")
        return {"status": "skipped"}

    fc_out = out_dir / "track2b_forecasting"
    fc_out.mkdir(parents=True, exist_ok=True)

    pt_local = fc_compute_point_skill_rank(
        models=local_models,
        baseline_model=fc_spec.PAPER_BASELINE,
        binary_groups=list(fc_spec.BINARY_GROUPS),
        per_user_metrics=local_df,
        clip_lower=fc_spec.PAPER_CLIP_LOWER,
        clip_upper=fc_spec.PAPER_CLIP_UPPER,
        min_pairs=fc_spec.PAPER_MIN_PAIRS,
    )
    pt_local["skill_scores"].to_csv(fc_out / "skill_scores_local_pool.csv", index=False)
    pt_local["avg_rankings"].to_csv(fc_out / "avg_rankings_local_pool.csv", index=False)

    # 2. Extended pool including official HF ctx=8192 Chronos-2 & ctx=4096 Toto references (point + bootstrap)
    ext_df, ext_models = _load_forecasting_substrates(
        local_dir,
        ref_dir,
        include_ref_models=[
            "chronos2_zeroshot",
            "chronos2_finetuned",
            "toto_zeroshot_ctx4096",
            "toto_finetuned_ctx4096",
        ],
    )
    pt_ext = fc_compute_point_skill_rank(
        models=ext_models,
        baseline_model=fc_spec.PAPER_BASELINE,
        binary_groups=list(fc_spec.BINARY_GROUPS),
        per_user_metrics=ext_df,
        clip_lower=fc_spec.PAPER_CLIP_LOWER,
        clip_upper=fc_spec.PAPER_CLIP_UPPER,
        min_pairs=fc_spec.PAPER_MIN_PAIRS,
    )
    skill_ext_path = fc_out / "skill_scores_with_hfref.csv"
    rank_ext_path = fc_out / "avg_rankings_with_hfref.csv"
    if skill_ext_path.exists() and rank_ext_path.exists():
        _cached_s = pd.read_csv(skill_ext_path)
        _cached_r = pd.read_csv(rank_ext_path)
        if (
            not _cached_s.empty
            and int(_cached_s["n_boot"].max()) == n_boot
            and set(_cached_s["model"].unique()) == set(ext_models.keys())
        ):
            logger.info("Reusing existing Track 2B bootstrap CSVs (n_boot=%d)", n_boot)
            skill_ext = _cached_s
            rank_ext = _cached_r
        else:
            boot_ext = fc_bootstrap_skill_rank(
                models=ext_models,
                baseline_model=fc_spec.PAPER_BASELINE,
                continuous_metrics=list(fc_spec.PAPER_CONTINUOUS_METRICS),
                binary_metrics=list(fc_spec.PAPER_BINARY_METRICS),
                continuous_channel_indices=fc_spec.CONTINUOUS_CHANNELS,
                binary_channel_indices=fc_spec.BINARY_CHANNELS,
                binary_groups=list(fc_spec.BINARY_GROUPS),
                n_boot=n_boot,
                seed=seed,
                per_user_metrics=ext_df,
            )
            skill_ext = boot_ext["skill_scores"].merge(
                pt_ext["skill_scores"], on=["model", "scope"], how="left"
            )
            rank_ext = boot_ext["avg_rankings"].merge(
                pt_ext["avg_rankings"], on=["model", "scope", "metric"], how="left"
            )
            skill_ext.to_csv(skill_ext_path, index=False)
            rank_ext.to_csv(rank_ext_path, index=False)
    else:
        boot_ext = fc_bootstrap_skill_rank(
            models=ext_models,
            baseline_model=fc_spec.PAPER_BASELINE,
            continuous_metrics=list(fc_spec.PAPER_CONTINUOUS_METRICS),
            binary_metrics=list(fc_spec.PAPER_BINARY_METRICS),
            continuous_channel_indices=fc_spec.CONTINUOUS_CHANNELS,
            binary_channel_indices=fc_spec.BINARY_CHANNELS,
            binary_groups=list(fc_spec.BINARY_GROUPS),
            n_boot=n_boot,
            seed=seed,
            per_user_metrics=ext_df,
        )
        skill_ext = boot_ext["skill_scores"].merge(
            pt_ext["skill_scores"], on=["model", "scope"], how="left"
        )
        rank_ext = boot_ext["avg_rankings"].merge(
            pt_ext["avg_rankings"], on=["model", "scope", "metric"], how="left"
        )
        skill_ext.to_csv(skill_ext_path, index=False)
        rank_ext.to_csv(rank_ext_path, index=False)
    skill_local = skill_ext[skill_ext["model"].isin(local_models)].copy()
    rank_local = pt_local["avg_rankings"].copy()

    # 3. Subgroup fairness (point overall_score on each subgroup + S_worst)
    sg_rows = []
    for sg_name, sg_users in demo_groups.items():
        sub = ext_df[ext_df["user_id"].astype(str).isin(sg_users)]
        if sub.empty:
            continue
        pt_sg = fc_compute_point_skill_rank(
            models=ext_models,
            baseline_model=fc_spec.PAPER_BASELINE,
            binary_groups=list(fc_spec.BINARY_GROUPS),
            per_user_metrics=sub,
            clip_lower=fc_spec.PAPER_CLIP_LOWER,
            clip_upper=fc_spec.PAPER_CLIP_UPPER,
            min_pairs=fc_spec.PAPER_MIN_PAIRS,
        )["skill_scores"]
        ov = pt_sg[pt_sg["scope"] == "overall_score"]
        for _, r in ov.iterrows():
            sg_rows.append(
                {
                    "model": r["model"],
                    "subgroup": sg_name,
                    "n_users": int(sub["user_id"].nunique()),
                    "overall_skill": float(r["point"]),
                }
            )
    sg_df = pd.DataFrame(sg_rows)
    if not sg_df.empty:
        piv = sg_df.pivot(index="model", columns="subgroup", values="overall_skill").reset_index()
        sg_cols = [c for c in ["age_lt_40", "age_ge_40", "male", "female"] if c in piv.columns]
        piv["S_worst"] = piv[sg_cols].min(axis=1)
        piv.to_csv(fc_out / "subgroup_fairness.csv", index=False)

    # 4. Per-channel macro mean metric across users
    ch_summary = (
        ext_df.groupby(["model", "channel_idx", "channel_name", "metric"], as_index=False, observed=True)
        .agg(mean_metric=("metric_value", "mean"), n_users=("user_id", "nunique"))
    )
    ch_summary.to_csv(fc_out / "per_channel_metrics.csv", index=False)

    # 5. Collect .run.json parity & fallback summaries
    run_summaries = {}
    for jf in sorted(local_dir.glob("*.run.json")):
        run_summaries[jf.stem.replace(".run", "")] = json.loads(jf.read_text(encoding="utf-8"))
    probes_dir = local_dir.parent / "probes"
    probe_summaries = {}
    if probes_dir.exists():
        for jf in sorted(probes_dir.glob("*.run.json")):
            probe_summaries[jf.stem.replace(".run", "")] = json.loads(jf.read_text(encoding="utf-8"))

    # Headline summary dict
    ov_local = skill_local[skill_local["scope"] == "overall_score"].sort_values("point", ascending=False)
    ov_rank = rank_local[(rank_local["scope"] == "overall") & (rank_local["metric"] == "overall")].sort_values("point", ascending=True)
    summary = {
        "n_models_local": len(local_models),
        "n_models_with_hfref": len(ext_models),
        "n_users": int(local_df["user_id"].nunique()),
        "n_boot": n_boot,
        "local_overall_skill": ov_local.to_dict(orient="records"),
        "local_overall_rank": ov_rank.to_dict(orient="records"),
        "run_metadata": {
            k: {
                "device": v.get("device"),
                "torch_dtype": v.get("torch_dtype"),
                "context_length": v.get("context_length"),
                "n_users": v.get("n_users_evaluated", v.get("n_users")),
                "n_windows": v.get("n_windows_evaluated", v.get("n_windows")),
                "fallback_rate": v.get("overall_fallback_rate"),
                "eval_seconds": v.get("eval_seconds", v.get("elapsed_sec")),
                "windows_per_sec": v.get("windows_per_sec"),
                "parity_vs_hf_ref": v.get("reference_parity", v.get("parity_vs_hf_ref")),
            }
            for k, v in run_summaries.items()
        },
        "probes": {
            k: {
                "device": v.get("device"),
                "torch_dtype": v.get("torch_dtype"),
                "n_users": v.get("n_users_evaluated", v.get("n_users")),
                "n_windows": v.get("n_windows_evaluated", v.get("n_windows")),
                "context_length": v.get("context_length"),
                "eval_seconds": v.get("eval_seconds"),
                "parity_vs_hf_ref": v.get("reference_parity", v.get("parity_vs_hf_ref")),
            }
            for k, v in probe_summaries.items()
        },
    }
    (fc_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Track 2B scored: %d local models, %d extended models -> %s", len(local_models), len(ext_models), fc_out)
    return summary


def _score_imputation_pool(
    pue_frames: dict[str, pd.DataFrame],
    baseline_method: str,
    demo_groups: dict[str, set[str]],
    out_prefix: Path,
    n_boot: int,
    seed: int,
    restrict_users: set[str] | None = None,
) -> dict:
    """Run exact official Track 2A point + bootstrap + fairness scoring on a model pool."""
    cleaned = []
    manifests: dict[str, pa.Table] = {}
    for m_name, raw_df in pue_frames.items():
        df = raw_df.copy()
        for c in ("method", "scenario", "split", "channel", "channel_type", "subgroup_attr", "subgroup_value", "user_id"):
            df[c] = df[c].astype(str)
        df = df[(df["subgroup_attr"] == "all") & (df["subgroup_value"] == "all") & (df["split"] == "test")]
        if restrict_users is not None:
            df = df[df["user_id"].isin(restrict_users)]
        df["method"] = m_name
        cleaned.append(df)
        u_sorted = sorted(df["user_id"].unique())
        manifests[m_name] = pa.table({"user_id": pa.array(u_sorted, type=pa.string())})

    comb = pd.concat(cleaned, ignore_index=True)
    # Point estimates
    pt_input = comb.rename(columns={"E_per_user": "E"})
    pt = imp_compute_point_skill_rank(pt_input, baseline_method=baseline_method)

    # Paired participant bootstrap (official Phase 1 + Phase 2)
    draws = imp_compute_draws_from_pue(
        comb,
        {"test": manifests},
        n_boot=n_boot,
        seed=seed,
        baseline_method=baseline_method,
    )
    boot = imp_aggregate_skill_rank(draws, baseline_method=baseline_method)

    skill_df = boot["skill_scores"].merge(pt["skill_scores"], on=["method", "scope"], how="left")
    rank_df = boot["avg_rankings"].merge(pt["avg_rankings"], on=["method", "scope"], how="left")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    skill_df.to_csv(f"{out_prefix}_skill_scores.csv", index=False)
    rank_df.to_csv(f"{out_prefix}_avg_rankings.csv", index=False)

    # Subgroup fairness
    sg_rows = []
    for sg_name, sg_users in demo_groups.items():
        sub = pt_input[pt_input["user_id"].isin(sg_users)]
        if sub.empty:
            continue
        pt_sg = imp_compute_point_skill_rank(sub, baseline_method=baseline_method)["skill_scores"]
        ov = pt_sg[pt_sg["scope"] == "overall"]
        for _, r in ov.iterrows():
            sg_rows.append(
                {
                    "method": r["method"],
                    "subgroup": sg_name,
                    "n_users": int(sub["user_id"].nunique()),
                    "overall_skill": float(r["point"]),
                }
            )
    sg_df = pd.DataFrame(sg_rows)
    if not sg_df.empty:
        piv = sg_df.pivot(index="method", columns="subgroup", values="overall_skill").reset_index()
        sg_cols = [c for c in ["age_lt_40", "age_ge_40", "male", "female"] if c in piv.columns]
        piv["S_worst"] = piv[sg_cols].min(axis=1)
        piv.to_csv(f"{out_prefix}_subgroup_fairness.csv", index=False)

    return {
        "n_methods": len(pue_frames),
        "methods": list(pue_frames.keys()),
        "n_users": int(comb["user_id"].nunique()),
        "overall_skill": skill_df[skill_df["scope"] == "overall"].sort_values("point", ascending=False).to_dict(orient="records"),
        "overall_rank": rank_df[rank_df["scope"] == "overall"].sort_values("point", ascending=True).to_dict(orient="records"),
    }


def score_imputation_track(
    local_dir: Path,
    ref_dir: Path,
    demo_groups: dict[str, set[str]],
    out_dir: Path,
    n_boot: int,
    seed: int,
) -> dict:
    """Score Track 2A imputation across full test pool and matched participant cohort."""
    logger.info("=== Scoring Track 2A (Imputation) ===")
    if not local_dir.exists():
        return {"status": "skipped"}
    parquets = sorted(local_dir.glob("*.parquet"))
    if not parquets:
        return {"status": "skipped"}

    imp_out = out_dir / "track2a_imputation"
    imp_out.mkdir(parents=True, exist_ok=True)

    local_frames: dict[str, pd.DataFrame] = {}
    user_sets: dict[str, set[str]] = {}
    run_meta: dict[str, dict] = {}
    for p in parquets:
        name = p.stem
        df = pd.read_parquet(p)
        local_frames[name] = df
        user_sets[name] = set(df["user_id"].astype(str).unique())
        jf = local_dir / f"{name}.run.json"
        if jf.exists():
            run_meta[name] = json.loads(jf.read_text(encoding="utf-8"))

    result: dict = {"run_metadata": {}}
    for k, v in run_meta.items():
        result["run_metadata"][k] = {
            "n_users_evaluated": v.get("n_users_evaluated"),
            "n_applicable_test_days": v.get("n_applicable_test_days"),
            "eval_sec": v.get("eval_sec"),
            "parity_vs_hf_ref": v.get("parity_vs_hf_ref"),
        }

    # Pool A: Full-test models (>= 1,500 users) + HF reference dlinear & lsm2
    full_models = {k: df for k, df in local_frames.items() if len(user_sets[k]) >= 1500}
    if "locf" in full_models and len(full_models) >= 2:
        full_with_ref = dict(full_models)
        for rnm in ("dlinear", "lsm2"):
            rp = ref_dir / f"{rnm}.parquet"
            if rp.exists():
                full_with_ref[f"hfref_{rnm}"] = pd.read_parquet(rp)
        result["full_test_cohort"] = _score_imputation_pool(
            full_with_ref,
            baseline_method="locf",
            demo_groups=demo_groups,
            out_prefix=imp_out / "full_cohort",
            n_boot=n_boot,
            seed=seed,
            restrict_users=None,
        )

    # Pool B: Only run separate matched cohort if some local model evaluated a strict subset (< 1,500 users)
    common_users = set.intersection(*user_sets.values()) if user_sets else set()
    if "locf" in local_frames and 0 < len(common_users) < 1500 and len(local_frames) >= 2:
        matched_pool = dict(local_frames)
        hf_lsm2 = ref_dir / "lsm2.parquet"
        if hf_lsm2.exists():
            matched_pool["hfref_lsm2"] = pd.read_parquet(hf_lsm2)
        result["matched_cohort_all_local"] = _score_imputation_pool(
            matched_pool,
            baseline_method="locf",
            demo_groups=demo_groups,
            out_prefix=imp_out / "matched_cohort",
            n_boot=n_boot,
            seed=seed,
            restrict_users=common_users,
        )

    (imp_out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Track 2A scored -> %s", imp_out)
    return result


def score_downstream_track(
    local_dir: Path,
    ref_dir: Path,
    data_dir: Path,
    demo_groups: dict[str, set[str]],
    out_dir: Path,
    n_boot: int,
    seed: int,
) -> dict:
    """Score Track 1 downstream prediction across all 32 tasks & 5 domains."""
    logger.info("=== Scoring Track 1 (Downstream Health Prediction, 32 tasks) ===")
    if not local_dir.exists():
        return {"status": "skipped"}
    parquets = [p for p in sorted(local_dir.glob("*.parquet")) if not p.name.startswith("_")]
    if not parquets:
        return {"status": "skipped"}

    ds_out = out_dir / "track1_downstream"
    ds_out.mkdir(parents=True, exist_ok=True)

    test_uids, split_prov = ds_load_test_users(data_dir=data_dir, version="full")

    def _to_method_tasks(df: pd.DataFrame) -> dict[str, dict]:
        sub = df[df["subgroup_attr"].astype(str) == "all"].copy()
        tasks_map: dict[str, dict] = {}
        for task, g in sub.groupby("task", observed=True):
            g = g.sort_values("user_id")
            tasks_map[str(task)] = {
                "uids": g["user_id"].astype(str).to_numpy(),
                "y_true": g["y_true"].to_numpy(np.float64),
                "y_pred": g["y_pred"].to_numpy(np.float64),
                "y_proba": g["y_proba"].to_numpy(np.float64),
                "task_type": str(g["task_type"].iloc[0]),
            }
        return tasks_map

    local_tasks: dict[str, dict[str, dict]] = {}
    local_dfs: list[pd.DataFrame] = []
    run_meta: dict[str, dict] = {}
    for p in parquets:
        name = p.stem
        df = pd.read_parquet(p)
        df["method"] = name
        local_dfs.append(df)
        local_tasks[name] = _to_method_tasks(df)
        jf = local_dir / f"{name}.run.json"
        if jf.exists():
            run_meta[name] = json.loads(jf.read_text(encoding="utf-8"))

    if "linear" not in local_tasks:
        logger.warning("Downstream linear baseline missing; skipping Track 1 scoring.")
        return {"status": "skipped"}

    # 1. Extended pool (local + official HF references) — single paired bootstrap pass
    ext_tasks = dict(local_tasks)
    ext_dfs = list(local_dfs)
    for ref_name in ["xgboost", "lsm2", "chronos2", "multirocket"]:
        rp = ref_dir / f"{ref_name}.parquet"
        if rp.exists():
            rname = f"hfref_{ref_name}"
            rdf = pd.read_parquet(rp)
            rdf["method"] = rname
            ext_dfs.append(rdf)
            ext_tasks[rname] = _to_method_tasks(rdf)

    aligned_ext = ds_align_across_methods(ext_tasks)
    draws_ext = ds_compute_per_draw_errors(
        aligned_ext, n_bootstrap=n_boot, seed=seed, test_uids=test_uids
    )
    res_ext = ds_aggregate_skill_rank(draws_ext, baseline="linear")
    res_ext["skill_scores"].to_csv(ds_out / "skill_scores_with_hfref.csv", index=False)
    res_ext["avg_rankings"].to_csv(ds_out / "avg_rankings_with_hfref.csv", index=False)
    res_local = {
        "skill_scores": res_ext["skill_scores"][res_ext["skill_scores"]["method"].isin(local_tasks)].copy(),
        "avg_rankings": res_ext["avg_rankings"][res_ext["avg_rankings"]["method"].isin(local_tasks)].copy(),
    }
    res_local["skill_scores"].to_csv(ds_out / "skill_scores_local_pool.csv", index=False)
    res_local["avg_rankings"].to_csv(ds_out / "avg_rankings_local_pool.csv", index=False)
    aligned_local = aligned_ext

    # 3. Per-task point metrics (draw == -1 -> metric = 1 - E)
    pt_draws = draws_ext[draws_ext["draw"] == -1].copy()
    pt_draws["metric_value"] = 1.0 - pt_draws["E"].astype(np.float64)
    pt_draws[["method", "task", "task_type", "domain", "metric_value"]].to_csv(
        ds_out / "per_task_metrics.csv", index=False
    )

    # 4. Subgroup fairness (point Overall Skill Score on each subgroup + S_worst)
    comb_ext = pd.concat(ext_dfs, ignore_index=True)
    sg_rows = []
    for sg_name, sg_users in demo_groups.items():
        sub = comb_ext[comb_ext["user_id"].astype(str).isin(sg_users)]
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
        piv.to_csv(ds_out / "subgroup_fairness.csv", index=False)

    summary = {
        "n_models_local": len(local_tasks),
        "n_models_with_hfref": len(ext_tasks),
        "n_tasks_aligned": len(aligned_local["linear"]),
        "n_boot": n_boot,
        "split_provenance": split_prov,
        "local_overall_skill": res_local["skill_scores"][res_local["skill_scores"]["scope"] == "Overall"]
        .sort_values("point", ascending=False)
        .to_dict(orient="records"),
        "local_overall_rank": res_local["avg_rankings"][res_local["avg_rankings"]["scope"] == "Overall"]
        .sort_values("point", ascending=True)
        .to_dict(orient="records"),
        "run_metadata": {
            k: {
                "n_users": v.get("n_users"),
                "n_tasks": v.get("n_tasks"),
                "fallback_rate": v.get("overall_fallback_rate"),
                "window_hours": v.get("window_hours"),
                "max_days_per_user": v.get("max_days_per_user"),
                "elapsed_sec": v.get("elapsed_sec"),
                "parity_vs_hf_ref": v.get("parity_vs_hf_ref"),
            }
            for k, v in run_meta.items()
        },
    }
    (ds_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Track 1 scored: %d local models, %d extended -> %s", len(local_tasks), len(ext_tasks), ds_out)
    return summary


def run_independent_integrity_audit(data_dir: Path, repro_root: Path, out_dir: Path) -> dict:
    """Verify split disjointness, sample-index integrity, release hashes, and training summaries."""
    logger.info("=== Running Independent Leakage & Integrity Audit ===")
    splits_path = data_dir / "splits" / "sharable_users_seed42_2026.json"
    splits_bytes = splits_path.read_bytes()
    splits = json.loads(splits_bytes.decode("utf-8"))
    tr, va, te = set(map(str, splits["train"])), set(map(str, splits["validation"])), set(map(str, splits["test"]))

    # Check forecasting sample index disjointness
    fc_idx_dir = data_dir / "forecasting_sample_index"
    fc_idx_audit = {}
    for fname in ["sample_index_P_24_M_H_7_3.json", "sample_index_P_24_M_H_7_3_S_100.json"]:
        p = fc_idx_dir / fname
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        if "train" in raw and isinstance(raw["train"], dict):
            tr_map = {str(k): v for k, v in raw.get("train", {}).items()}
            va_map = {str(k): v for k, v in raw.get("validation", {}).items()}
            te_map = {str(k): v for k, v in raw.get("test", {}).items()}
            unmatched_users = 0
        else:
            tr_map = {str(k): v for k, v in raw.items() if str(k) in tr}
            va_map = {str(k): v for k, v in raw.items() if str(k) in va}
            te_map = {str(k): v for k, v in raw.items() if str(k) in te}
            unmatched_users = len(set(map(str, raw.keys())) - (tr | va | te))
        u_tr, u_va, u_te = set(tr_map.keys()), set(va_map.keys()), set(te_map.keys())
        fc_idx_audit[fname] = {
            "total_users_in_index": len(raw) if "train" not in raw else len(u_tr | u_va | u_te),
            "train_users": len(u_tr),
            "val_users": len(u_va),
            "test_users": len(u_te),
            "unmatched_users": unmatched_users,
            "train_windows": sum(len(v) for v in tr_map.values()),
            "val_windows": sum(len(v) for v in va_map.values()),
            "test_windows": sum(len(v) for v in te_map.values()),
            "overlap_tr_va": len(u_tr & u_va),
            "overlap_tr_te": len(u_tr & u_te),
            "overlap_va_te": len(u_va & u_te),
            "all_tr_in_official_train": u_tr.issubset(tr),
            "all_va_in_official_val": u_va.issubset(va),
            "all_te_in_official_test": u_te.issubset(te),
        }

    # Collect training summaries (including paused partial summaries)
    train_summaries = {}
    tr_root = repro_root / "trained_releases"
    if tr_root.exists():
        for jf in sorted(tr_root.rglob("train_summary.json")):
            key = jf.parent.name
            train_summaries[key] = json.loads(jf.read_text(encoding="utf-8"))
        for jf in sorted(tr_root.rglob("train_summary_partial.json")):
            key = jf.parent.name
            if key not in train_summaries:
                train_summaries[key] = json.loads(jf.read_text(encoding="utf-8"))

    # Release manifest verification
    mf_path = repro_root / "hf_releases" / "manifest_verified.json"
    manifest_verified = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else None

    audit = {
        "official_split": {
            "file": str(splits_path.relative_to(REPO_ROOT)),
            "sha256": hashlib.sha256(splits_bytes).hexdigest(),
            "n_train": len(tr),
            "n_val": len(va),
            "n_test": len(te),
            "n_total": len(tr) + len(va) + len(te),
            "overlap_train_val": len(tr & va),
            "overlap_train_test": len(tr & te),
            "overlap_val_test": len(va & te),
            "zero_leakage_verified": (len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0),
        },
        "forecasting_sample_indices": fc_idx_audit,
        "trained_models": train_summaries,
        "hf_releases_verified": manifest_verified,
    }
    (out_dir / "integrity_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info("Integrity audit saved to %s", out_dir / "integrity_audit.json")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified 3-track scoring and independent audit for OpenMHC")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "datasets" / "openmhc" / "data"))
    ap.add_argument("--repro-root", default=str(REPO_ROOT / ".local" / "openmhc-repro"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "docs" / "results" / "openmhc_repro"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir).resolve()
    repro_root = Path(args.repro_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_root = repro_root / "hf_leaderboard_ref"
    demo_groups = load_demographics_groups(ref_root / "demographics.parquet")

    master = {
        "n_boot": args.n_boot,
        "seed": args.seed,
        "track2b_forecasting": score_forecasting_track(
            repro_root / "forecasting" / "test_substrates",
            ref_root / "forecasting",
            demo_groups,
            out_dir,
            args.n_boot,
            args.seed,
        ),
        "track2a_imputation": score_imputation_track(
            repro_root / "imputation" / "test_substrates",
            ref_root / "imputation",
            demo_groups,
            out_dir,
            args.n_boot,
            args.seed,
        ),
        "track1_downstream": score_downstream_track(
            repro_root / "downstream" / "test_substrates",
            ref_root / "downstream",
            data_dir,
            demo_groups,
            out_dir,
            args.n_boot,
            args.seed,
        ),
        "integrity_audit": run_independent_integrity_audit(data_dir, repro_root, out_dir),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "master_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    logger.info("All tracks scored and audited in %.1fs -> %s", time.time() - t0, out_dir)


if __name__ == "__main__":
    main()
