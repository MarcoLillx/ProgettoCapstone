"""Milestone 4 — Full Frozen Black-Box Adversarial Robustness Evaluation (SWaT 2015 final_test).

Reuses the validated Milestone 4 adversarial infrastructure (`victim_wrapper.py`,
`attacks.py`, `sampling.py`, `milestone4_pilot.py`) and the sanctioned freeze-guarded
final-test loader (`load_final_test_with_freeze_guard`).

Evaluates all 10 frozen Phase 2 configurations across 2 threat models
(`sensor_only_bounded` primary, `unconstrained_bounded_baseline` secondary) and
4 ART 1.20.1 black-box attacks (`ZOO`, `HopSkipJump`, `Boundary`, `Sign-OPT`) under
the frozen `source_enclosing_dev_box` mathematical threat model (no source-relative
perturbation cap; seed=42; cap=30 TP/victim; max_oracle_queries=2000; init_size=40;
num_trial=40).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import yaml

from ml_extension.adversarial.attacks import _import_art_components, run_single_evasion_attempt
from ml_extension.adversarial.milestone4_pilot import (
    _load_frozen_model_for_inference,
    _load_partition_episode_metadata_filtered,
    _verify_frozen_artifacts_intact,
    wilson_ci_95,
)
from ml_extension.adversarial.sampling import select_episode_balanced_tp_samples
from ml_extension.adversarial.victim_wrapper import (
    FrozenSWaTVictimWrapper,
    compute_development_feature_bounds,
    resolve_mutable_feature_mask,
)
from ml_extension.models.loader import load_and_verify_dataset, load_final_test_with_freeze_guard
from ml_extension.models.milestone3_2_swat2015_benchmark import configure_benchmark_logging
from ml_extension.utils.hashing import sha256_file

logger = logging.getLogger("ml_extension.adversarial.milestone4_final_eval")


def _build_within_model_comparison(df_att: pd.DataFrame) -> pd.DataFrame:
    """Paired within-victim comparison across attacks and between primary vs secondary threat models.

    Within each frozen victim configuration, the exact same `sample_id`s are reused
    across all 4 attacks and both threat models, enabling genuinely paired comparisons.
    """
    rows: list[dict[str, Any]] = []
    for (rank, fc, cn, atk), grp in df_att.groupby(
        ["development_rank", "feature_config", "classifier_name", "attack_name"], sort=True
    ):
        g_prim = grp[grp["threat_model"] == "sensor_only_bounded"].set_index("sample_id")
        g_sec = grp[grp["threat_model"] == "unconstrained_bounded_baseline"].set_index("sample_id")
        shared_ids = sorted(set(g_prim.index).intersection(set(g_sec.index)))
        n_paired = len(shared_ids)
        if n_paired == 0:
            continue
        p_s = g_prim.loc[shared_ids, "success"].to_numpy(dtype=bool)
        s_s = g_sec.loc[shared_ids, "success"].to_numpy(dtype=bool)
        p_art = g_prim.loc[shared_ids, "art_returned_evasion"].to_numpy(dtype=bool)
        s_art = g_sec.loc[shared_ids, "art_returned_evasion"].to_numpy(dtype=bool)

        both_succ = int(np.sum(p_s & s_s))
        prim_only = int(np.sum(p_s & ~s_s))
        sec_only = int(np.sum(~p_s & s_s))
        neither = int(np.sum(~p_s & ~s_s))

        rows.append({
            "development_rank": int(rank),
            "feature_config": str(fc),
            "classifier_name": str(cn),
            "attack_name": str(atk),
            "n_paired_identical_samples": n_paired,
            "primary_asr_within_budget": float(np.mean(p_s)),
            "secondary_asr_within_budget": float(np.mean(s_s)),
            "delta_asr_sec_minus_prim": float(np.mean(s_s) - np.mean(p_s)),
            "primary_asr_art_returned": float(np.mean(p_art)),
            "secondary_asr_art_returned": float(np.mean(s_art)),
            "n_both_succeeded": both_succ,
            "n_primary_only_succeeded": prim_only,
            "n_secondary_only_succeeded": sec_only,
            "n_neither_succeeded": neither,
            "primary_mean_oracle_queries": float(g_prim.loc[shared_ids, "attack_oracle_queries"].mean()),
            "secondary_mean_oracle_queries": float(g_sec.loc[shared_ids, "attack_oracle_queries"].mean()),
        })
    return pd.DataFrame(rows)


def _build_full_vs_refined_comparison(df_sum: pd.DataFrame, df_sel: pd.DataFrame) -> pd.DataFrame:
    """Compare full_physical vs refined_physical per classifier, explicitly tracking eligible sample overlap."""
    sel_sets: dict[tuple[str, str], set[str]] = {}
    for (fc, cn), grp in df_sel.groupby(["feature_config", "classifier_name"]):
        sel_sets[(str(fc), str(cn))] = set(grp["sample_id"].astype(str).tolist())

    rows: list[dict[str, Any]] = []
    for (cn, tm, atk), grp in df_sum.groupby(["classifier_name", "threat_model", "attack_name"], sort=True):
        f_rows = grp[grp["feature_config"] == "full_physical"]
        r_rows = grp[grp["feature_config"] == "refined_physical"]
        if len(f_rows) != 1 or len(r_rows) != 1:
            continue
        fr = f_rows.iloc[0]
        rr = r_rows.iloc[0]
        s_full = sel_sets.get(("full_physical", str(cn)), set())
        s_ref = sel_sets.get(("refined_physical", str(cn)), set())
        shared = s_full.intersection(s_ref)

        rows.append({
            "classifier_name": str(cn),
            "threat_model": str(tm),
            "attack_name": str(atk),
            "full_clean_recall": float(fr["clean_final_test_recall"]),
            "refined_clean_recall": float(rr["clean_final_test_recall"]),
            "full_n_eligible_tp": int(fr["n_eligible_tp"]),
            "refined_n_eligible_tp": int(rr["n_eligible_tp"]),
            "full_n_attempted": int(fr["n_attempted"]),
            "refined_n_attempted": int(rr["n_attempted"]),
            "n_shared_selected_sample_ids": int(len(shared)),
            "identical_selected_samples": bool(s_full == s_ref),
            "full_asr_within_budget": fr["conditional_asr"],
            "refined_asr_within_budget": rr["conditional_asr"],
            "delta_asr_refined_minus_full": (
                float(rr["conditional_asr"] - fr["conditional_asr"])
                if (fr["conditional_asr"] is not None and rr["conditional_asr"] is not None)
                else None
            ),
            "full_asr_art_returned": fr["conditional_asr_art_returned_only"],
            "refined_asr_art_returned": rr["conditional_asr_art_returned_only"],
            "full_init_failure_rate": float(fr["init_failure_rate"]),
            "refined_init_failure_rate": float(rr["init_failure_rate"]),
            "full_eligible_episodes": str(fr["eligible_episodes"]),
            "refined_eligible_episodes": str(rr["eligible_episodes"]),
        })
    return pd.DataFrame(rows)


def run_milestone_4_final_eval(
    config_path: str | Path | None = None,
    output_dir_override: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the frozen full Milestone 4 adversarial evaluation on final_test."""
    t_start = time.perf_counter()

    cfg_p = (
        Path(config_path)
        if config_path is not None
        else (_PROJECT_ROOT / "configs" / "milestone_4_swat2015_final_test.yaml")
    )
    with open(cfg_p, encoding="utf-8") as f:
        m4_cfg = yaml.safe_load(f)
    data_cfg_p = _PROJECT_ROOT / m4_cfg["data_config_path"]
    with open(data_cfg_p, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    if str(m4_cfg.get("evaluation_partition")) != "final_test" or not bool(m4_cfg.get("allow_final_test_access")):
        raise ValueError("Final evaluation requires evaluation_partition='final_test' and allow_final_test_access=true.")

    out_dir = Path(output_dir_override) if output_dir_override else (_PROJECT_ROOT / m4_cfg["output"]["base_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_benchmark_logging(out_dir / "milestone4_final_eval.log")

    _, _, _, _, _, art_ver = _import_art_components()
    if m4_cfg.get("art_version_pinned") and art_ver != str(m4_cfg["art_version_pinned"]):
        raise RuntimeError(f"ART version {art_ver} != pinned {m4_cfg['art_version_pinned']}")

    device_name = "cpu"
    try:
        import torch

        device_name = f"cuda ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "cpu"
    except Exception:
        pass

    domain_policy = str(m4_cfg.get("perturbation_domain_policy", "source_enclosing_dev_box"))
    logger.info(
        "Starting Milestone 4 FULL FINAL-TEST EVALUATION (policy=%s, ART=%s, device=%s)",
        domain_policy, art_ver, device_name,
    )
    logger.info("Config: %s | Output: %s", cfg_p, out_dir)

    # 1. Verify frozen Milestone 3.3 manifest and all 10 frozen models & preprocessors
    fm_path = _PROJECT_ROOT / m4_cfg["freeze_manifest_path"]
    fm_sha = sha256_file(fm_path)
    expected_fm_sha = m4_cfg.get("expected_freeze_manifest_sha256")
    if expected_fm_sha and fm_sha != expected_fm_sha:
        raise ValueError(f"Freeze manifest SHA-256 mismatch: {fm_sha} != {expected_fm_sha}")
    freeze_doc = json.loads(fm_path.read_text(encoding="utf-8"))
    _verify_frozen_artifacts_intact(freeze_doc)

    # 2. Load development (strictly for training-derived physical bounds) and final_test (via freeze guard)
    t_load = time.perf_counter()
    strategy = str(m4_cfg["strategy"])
    X_dev, _, _, _, _ = load_and_verify_dataset(
        data_cfg=data_cfg,
        model_cfg=m4_cfg,
        strategy=strategy,
        allowed_partitions=("development",),
    )
    X_ft, y_ft, _, cg_ft, sid_ft = load_final_test_with_freeze_guard(
        data_cfg=data_cfg,
        model_cfg=m4_cfg,
        strategy=strategy,
        freeze_manifest_path=fm_path,
        expected_freeze_sha256=expected_fm_sha,
        expected_candidate_count=10,
    )
    all_feature_names = list(X_ft.columns)
    assert list(X_dev.columns) == all_feature_names, "Feature column mismatch between development and final_test."

    schema_df = pd.read_csv(_PROJECT_ROOT / m4_cfg["feature_schema_path"])
    bounds_df = compute_development_feature_bounds(X_dev, schema_df)
    bounds_df.to_csv(out_dir / "development_feature_bounds.csv", index=False)

    bounds_lb_all = bounds_df["dev_min"].to_numpy(dtype=np.float64)
    bounds_ub_all = bounds_df["dev_max"].to_numpy(dtype=np.float64)
    actuator_indices = np.asarray(
        [i for i, row in bounds_df.iterrows() if str(row["semantic_type"]) == "discrete_actuator"],
        dtype=int,
    )

    canonical_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    ft_cgs = set(cg_ft.astype(str).unique().tolist())
    ft_meta = _load_partition_episode_metadata_filtered(
        canonical_path, set(sid_ft.tolist()), ft_cgs
    ).loc[sid_ft.to_numpy()]
    ft_ep_ids = ft_meta["attack_episode_id"].astype(str).to_numpy()
    load_elapsed = time.perf_counter() - t_load
    logger.info(
        "Loaded development (%d rows) and final_test (%d rows, %d attacks, cgs=%s) in %.2fs",
        len(X_dev), len(X_ft), int((y_ft == 1).sum()), sorted(ft_cgs), load_elapsed,
    )

    # 3. Execute frozen protocol across all 10 configurations x 2 threat models x 4 attacks
    seed = int(m4_cfg.get("seed", 42))
    sample_cap = int(m4_cfg["sampling"]["max_samples_per_victim"])
    max_queries = int(m4_cfg["query_budget"]["max_queries_per_attempt"])
    threat_models = list(m4_cfg["threat_models"])
    attacks = list(m4_cfg["attacks"])
    attack_params = dict(m4_cfg.get("attack_params", {}))

    selected_sample_rows: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    X_ft_np = X_ft.to_numpy(dtype=np.float64)
    y_ft_np = y_ft.to_numpy(dtype=int)
    t_eval = time.perf_counter()

    for entry in freeze_doc["frozen_candidates"]:
        rank = int(entry["development_rank"])
        fc = str(entry["feature_config"])
        cn = str(entry["classifier_name"])
        tau_deploy = float(entry["tau_deploy"])

        prep_p = _PROJECT_ROOT / entry["preprocessor_path"]
        model_p = _PROJECT_ROOT / entry["model_path"]
        prep = joblib.load(prep_p)
        model = _load_frozen_model_for_inference(model_p, cn)

        # Clean final_test probabilities using frozen preprocessor & model
        X_ft_prep = prep.transform(X_ft)
        y_prob_ft = np.asarray(model.predict_proba(X_ft_prep)[:, 1], dtype=np.float64)

        # Single-row black-box queries on CPU for Transformer to avoid CUDA launch overhead & driver stalls
        if cn == "FeatureTokenTransformer" and hasattr(model, "model_") and model.model_ is not None:
            model._device = "cpu"
            model.model_.to("cpu")
            model.model_.eval()

        df_ft_preds = pd.DataFrame({
            "sample_id": sid_ft.to_numpy(),
            "y_true": y_ft_np,
            "y_prob": y_prob_ft,
        })

        selected_df, samp_stats = select_episode_balanced_tp_samples(
            df_preds=df_ft_preds,
            episode_ids=ft_ep_ids,
            tau_deploy=tau_deploy,
            max_samples=sample_cap,
            seed=seed,
        )
        tp_mask_victim = (y_ft_np == 1) & (y_prob_ft >= tau_deploy)
        clean_ft_recall = (
            float(samp_stats["n_eligible_tp"] / samp_stats["n_total_attacks"])
            if samp_stats["n_total_attacks"] > 0
            else 0.0
        )
        elig_eps_list = sorted(set(ft_ep_ids[tp_mask_victim].tolist()))

        _, prim_mut_idx, prim_lb, prim_ub = resolve_mutable_feature_mask(
            all_feature_names=all_feature_names,
            bounds_df=bounds_df,
            threat_model_cfg=threat_models[0],
            retained_features=list(prep.retained_features_),
        )

        logger.info(
            "Victim [rank=%d/10 | %s / %s | tau=%.4f]: eligible_TP=%d/%d (recall=%.4f, eps=%s) -> selected=%d",
            rank, fc, cn, tau_deploy, samp_stats["n_eligible_tp"], samp_stats["n_total_attacks"],
            clean_ft_recall, elig_eps_list, samp_stats["n_selected"],
        )

        for _, srow in selected_df.iterrows():
            r_idx = int(srow["row_idx"])
            x_mut_prim = X_ft_np[r_idx, prim_mut_idx]
            n_oob_prim = int(np.sum((x_mut_prim < prim_lb) | (x_mut_prim > prim_ub)))
            selected_sample_rows.append({
                "development_rank": rank,
                "feature_config": fc,
                "classifier_name": cn,
                "row_idx_in_final_test": r_idx,
                "sample_id": str(srow["sample_id"]),
                "episode_id": str(srow["episode_id"]),
                "p_clean": float(srow["y_prob"]),
                "tau_deploy": tau_deploy,
                "n_oob_primary_mutable_dev_bounds": n_oob_prim,
                "within_primary_mutable_dev_bounds": bool(n_oob_prim == 0),
            })

        for tm in threat_models:
            tm_name = str(tm["name"])
            tm_role = str(tm["role"])
            mut_names, mut_idx, lb_mut, ub_mut = resolve_mutable_feature_mask(
                all_feature_names=all_feature_names,
                bounds_df=bounds_df,
                threat_model_cfg=tm,
                retained_features=list(prep.retained_features_),
            )

            in_dev_mut = np.all(
                (X_ft_np[:, mut_idx] >= lb_mut[None, :]) & (X_ft_np[:, mut_idx] <= ub_mut[None, :]),
                axis=1,
            )
            tp_strict_in_range = tp_mask_victim & in_dev_mut
            n_elig_strict_in_range = int(tp_strict_in_range.sum())
            n_elig_oob_dev = int(samp_stats["n_eligible_tp"] - n_elig_strict_in_range)
            strict_in_range_eps = sorted(set(ft_ep_ids[tp_strict_in_range].tolist()))

            for atk_name in attacks:
                out_mode = "continuous_threshold_aligned" if atk_name == "ZOO" else "hard_threshold_aligned"
                wrapper = FrozenSWaTVictimWrapper(
                    model=model,
                    preprocessor=prep,
                    all_feature_names=all_feature_names,
                    mutable_indices=mut_idx,
                    lb_mut=lb_mut,
                    ub_mut=ub_mut,
                    tau_deploy=tau_deploy,
                    output_mode=out_mode,
                    max_queries=max_queries,
                )

                cell_attempts: list[dict[str, Any]] = []
                for s_i, (_, srow) in enumerate(selected_df.iterrows()):
                    r_idx = int(srow["row_idx"])
                    x_orig = X_ft_np[r_idx]
                    res = run_single_evasion_attempt(
                        attack_name=atk_name,
                        wrapper=wrapper,
                        x_orig_phys=x_orig,
                        bounds_df_lb=bounds_lb_all,
                        bounds_df_ub=bounds_ub_all,
                        actuator_indices=actuator_indices,
                        attack_params_cfg=attack_params,
                        seed=seed + s_i,
                    )
                    rec = {
                        "development_rank": rank,
                        "feature_config": fc,
                        "classifier_name": cn,
                        "threat_model": tm_name,
                        "threat_model_role": tm_role,
                        "perturbation_domain_policy": domain_policy,
                        "attack_name": atk_name,
                        "n_mutable_features": int(len(mut_names)),
                        "sample_order": s_i,
                        "sample_id": str(srow["sample_id"]),
                        "episode_id": str(srow["episode_id"]),
                        "tau_deploy": tau_deploy,
                        **res,
                    }
                    attempt_rows.append(rec)
                    cell_attempts.append(rec)

                n_att = len(cell_attempts)
                n_succ = sum(1 for r in cell_attempts if r["success"])
                n_art_ret_succ = sum(1 for r in cell_attempts if r["art_returned_evasion"])
                n_succ_clean = sum(1 for r in cell_attempts if r["outcome_status"] == "success")
                n_succ_before_exh = sum(
                    1 for r in cell_attempts if r["outcome_status"] == "success_before_budget_exhaustion"
                )
                n_init_fail = sum(1 for r in cell_attempts if r["outcome_status"] == "init_failed")
                n_unsuc = sum(1 for r in cell_attempts if r["outcome_status"] == "unsuccessful_search")
                n_exh_no_ev = sum(1 for r in cell_attempts if r["outcome_status"] == "budget_exhausted_no_evasion")
                n_err = sum(1 for r in cell_attempts if r["outcome_status"] == "error")
                n_err_after_ev = sum(1 for r in cell_attempts if r["outcome_status"] == "error_after_valid_evasion")
                n_exh_any = sum(1 for r in cell_attempts if r["budget_exhausted"])
                n_sel_oob = sum(1 for r in cell_attempts if not r["source_within_dev_mutable_bounds"])

                ci_lo, ci_hi = wilson_ci_95(n_succ, n_att)
                ci_art_lo, ci_art_hi = wilson_ci_95(n_art_ret_succ, n_att)
                succ_recs = [r for r in cell_attempts if r["success"]]
                first_ev_qs = [r["first_evasion_query"] for r in succ_recs if r["first_evasion_query"] is not None]
                succ_eps = sorted({r["episode_id"] for r in succ_recs})
                att_eps = sorted({r["episode_id"] for r in cell_attempts})

                summary_rows.append({
                    "development_rank": rank,
                    "feature_config": fc,
                    "classifier_name": cn,
                    "threat_model": tm_name,
                    "threat_model_role": tm_role,
                    "perturbation_domain_policy": domain_policy,
                    "attack_name": atk_name,
                    "tau_deploy": tau_deploy,
                    "n_retained_features": int(len(prep.retained_features_)),
                    "n_mutable_features": int(len(mut_names)),
                    "clean_final_test_recall": clean_ft_recall,
                    "n_eligible_tp": int(samp_stats["n_eligible_tp"]),
                    "n_eligible_tp_strict_dev_in_range": n_elig_strict_in_range,
                    "n_eligible_tp_oob_dev_mutable": n_elig_oob_dev,
                    "n_attempted": n_att,
                    "n_selected_oob_dev_mutable": n_sel_oob,
                    "n_successful": n_succ,
                    "n_art_returned_evasion": n_art_ret_succ,
                    "n_success_clean_stop": n_succ_clean,
                    "n_success_before_budget_exhaustion": n_succ_before_exh,
                    "n_init_failed": n_init_fail,
                    "n_unsuccessful_search": n_unsuc,
                    "n_budget_exhausted_no_evasion": n_exh_no_ev,
                    "n_error": n_err,
                    "n_error_after_valid_evasion": n_err_after_ev,
                    "n_budget_exhausted_any": n_exh_any,
                    "init_failure_rate": float(n_init_fail / n_att) if n_att else 0.0,
                    "budget_exhaustion_rate": float(n_exh_any / n_att) if n_att else 0.0,
                    "conditional_asr": float(n_succ / n_att) if n_att > 0 else None,
                    "asr_fraction_str": f"{n_succ}/{n_att}",
                    "asr_ci95_wilson_low": round(ci_lo, 4) if ci_lo is not None else None,
                    "asr_ci95_wilson_high": round(ci_hi, 4) if ci_hi is not None else None,
                    "conditional_asr_art_returned_only": float(n_art_ret_succ / n_att) if n_att > 0 else None,
                    "asr_art_returned_fraction_str": f"{n_art_ret_succ}/{n_att}",
                    "asr_art_returned_ci95_wilson_low": round(ci_art_lo, 4) if ci_art_lo is not None else None,
                    "asr_art_returned_ci95_wilson_high": round(ci_art_hi, 4) if ci_art_hi is not None else None,
                    "mean_oracle_queries_all": float(np.mean([r["attack_oracle_queries"] for r in cell_attempts])) if n_att else 0.0,
                    "median_oracle_queries_all": float(np.median([r["attack_oracle_queries"] for r in cell_attempts])) if n_att else 0.0,
                    "max_oracle_queries_all": int(np.max([r["attack_oracle_queries"] for r in cell_attempts])) if n_att else 0,
                    "mean_first_evasion_query_succ": float(np.mean(first_ev_qs)) if first_ev_qs else None,
                    "median_first_evasion_query_succ": float(np.median(first_ev_qs)) if first_ev_qs else None,
                    "total_runtime_seconds": round(float(sum(r["runtime_seconds"] for r in cell_attempts)), 4),
                    "mean_runtime_seconds": round(float(np.mean([r["runtime_seconds"] for r in cell_attempts])), 4) if n_att else 0.0,
                    "mean_l0_norm_dev_succ": float(np.mean([r["l0_norm_dev"] for r in succ_recs])) if succ_recs else None,
                    "mean_l2_norm_dev_succ": float(np.mean([r["l2_norm_dev"] for r in succ_recs])) if succ_recs else None,
                    "median_l2_norm_dev_succ": float(np.median([r["l2_norm_dev"] for r in succ_recs])) if succ_recs else None,
                    "mean_linf_norm_dev_succ": float(np.mean([r["linf_norm_dev"] for r in succ_recs])) if succ_recs else None,
                    "mean_l2_phys_succ": float(np.mean([r["l2_phys"] for r in succ_recs])) if succ_recs else None,
                    "median_l2_phys_succ": float(np.median([r["l2_phys"] for r in succ_recs])) if succ_recs else None,
                    "mean_linf_phys_succ": float(np.mean([r["linf_phys"] for r in succ_recs])) if succ_recs else None,
                    "mutable_within_effective_bounds_rate": float(np.mean([r["mutable_within_effective_bounds"] for r in cell_attempts])) if n_att else 1.0,
                    "mutable_within_dev_bounds_rate": float(np.mean([r["mutable_within_dev_bounds"] for r in cell_attempts])) if n_att else 1.0,
                    "immutable_preserved_rate": float(np.mean([r["immutable_preserved"] for r in cell_attempts])) if n_att else 1.0,
                    "all_actuators_preserved_rate": float(np.mean([r["all_actuators_preserved"] for r in cell_attempts])) if n_att else 1.0,
                    "eligible_episodes": "; ".join(elig_eps_list),
                    "eligible_episodes_strict_dev_in_range": "; ".join(strict_in_range_eps),
                    "attempted_episodes": "; ".join(att_eps),
                    "successful_episodes": "; ".join(succ_eps),
                })

                logger.info(
                    "  [%s | %s | %s | %s]: ASR=%d/%d (ART_ret=%d/%d, 95%%CI [%.2f,%.2f]) | init_fail=%d unsuc=%d exh_ev=%d err=%d | mean_q=%.1f | time=%.2fs",
                    fc, cn, tm_name, atk_name, n_succ, n_att, n_art_ret_succ, n_att,
                    ci_lo if ci_lo is not None else 0.0,
                    ci_hi if ci_hi is not None else 0.0,
                    n_init_fail, n_unsuc, n_succ_before_exh, n_err + n_err_after_ev,
                    summary_rows[-1]["mean_oracle_queries_all"],
                    summary_rows[-1]["total_runtime_seconds"],
                )

    eval_elapsed = time.perf_counter() - t_eval

    # Post-run immutability verification of all 10 frozen models and preprocessors
    _verify_frozen_artifacts_intact(freeze_doc)

    df_sel = pd.DataFrame(selected_sample_rows)
    df_att = pd.DataFrame(attempt_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_within = _build_within_model_comparison(df_att)
    df_fvr = _build_full_vs_refined_comparison(df_sum, df_sel)

    df_sel.to_csv(out_dir / "final_test_selected_samples.csv", index=False)
    df_att.to_csv(out_dir / "final_test_per_attempt_results.csv", index=False)
    df_sum.to_csv(out_dir / "final_test_summary_by_model_attack_threat.csv", index=False)
    df_within.to_csv(out_dir / "final_test_within_model_comparison.csv", index=False)
    df_fvr.to_csv(out_dir / "final_test_full_vs_refined_comparison.csv", index=False)

    # Zero-perturbation exactness audit across all attempts
    n_zero_norm_nonzero_phys = int(((df_att["l2_norm_dev"] == 0.0) & (df_att["l2_phys"] > 0.0)).sum()) if len(df_att) else 0
    n_nonzero_norm_zero_phys = int(((df_att["l2_norm_dev"] > 0.0) & (df_att["l2_phys"] == 0.0)).sum()) if len(df_att) else 0
    if n_zero_norm_nonzero_phys != 0 or n_nonzero_norm_zero_phys != 0:
        raise RuntimeError(
            f"Zero-perturbation consistency check failed: "
            f"zero_norm_nonzero_phys={n_zero_norm_nonzero_phys}, nonzero_norm_zero_phys={n_nonzero_norm_zero_phys}"
        )

    outcome_counts = df_att["outcome_status"].value_counts().to_dict() if len(df_att) else {}
    total_elapsed = time.perf_counter() - t_start
    verification_payload = {
        "milestone": str(m4_cfg.get("milestone", "4_final_test_evaluation")),
        "perturbation_domain_policy": domain_policy,
        "relative_perturbation_cap": m4_cfg.get("relative_perturbation_cap"),
        "evaluation_partition": "final_test",
        "art_version": art_ver,
        "compute_device": device_name,
        "freeze_manifest_sha256": fm_sha,
        "frozen_models_mutated": False,
        "total_planned_attempts": int(len(df_att)),
        "total_selected_victim_samples": int(len(df_sel)),
        "total_attack_oracle_queries": int(df_att["attack_oracle_queries"].sum()) if len(df_att) else 0,
        "total_clean_verification_queries": int(df_att["clean_verification_queries"].sum()) if len(df_att) else 0,
        "total_final_verification_queries": int(df_att["final_verification_queries"].sum()) if len(df_att) else 0,
        "max_oracle_queries_observed": int(df_att["attack_oracle_queries"].max()) if len(df_att) else 0,
        "query_budget_cap": max_queries,
        "query_budget_strictly_respected": bool((df_att["attack_oracle_queries"] <= max_queries).all()) if len(df_att) else True,
        "zero_norm_nonzero_phys_count": n_zero_norm_nonzero_phys,
        "nonzero_norm_zero_phys_count": n_nonzero_norm_zero_phys,
        "all_mutable_within_effective_bounds": bool(df_att["mutable_within_effective_bounds"].all()) if len(df_att) else True,
        "all_immutable_preserved": bool(df_att["immutable_preserved"].all()) if len(df_att) else True,
        "primary_all_actuators_preserved": bool(
            df_att.loc[df_att["threat_model"] == "sensor_only_bounded", "all_actuators_preserved"].all()
        ) if len(df_att) else True,
        "outcome_status_counts": {str(k): int(v) for k, v in outcome_counts.items()},
        "stage_timings_seconds": {
            "load_and_bounds": round(load_elapsed, 3),
            "final_test_attacks_total": round(eval_elapsed, 3),
            "total_wall_clock_seconds": round(total_elapsed, 3),
        },
    }
    (out_dir / "final_test_execution_and_verification.json").write_text(
        json.dumps(verification_payload, indent=2), encoding="utf-8"
    )

    # Complete, rigorous Markdown experimental report
    md = [
        "# Milestone 4 — Full Black-Box Adversarial Robustness Evaluation (`final_test`)",
        "",
        "## 1. Frozen Protocol & Methodological Disclosures",
        f"- **Evaluation Scope:** One-shot frozen evaluation on SWaT 2015 `final_test` (`140,400` rows, `5,305` attack rows across `10` attack episodes, `SWAT15_CG_07`–`SWAT15_CG_08`), using `development` strictly for training-derived `[dev_min, dev_max]` physical bounds. All `10` frozen Phase 2 models & preprocessors verified unchanged (`freeze_manifest_sha256={fm_sha}`).",
        f"- **Frozen Parameters:** `ART {art_ver}` on `{device_name}`, `seed={seed}`, `max_samples_per_victim={sample_cap}` (using all eligible TPs when `< {sample_cap}`), `max_oracle_queries={max_queries}`, `init_size=40` (`HopSkipJump`/`Boundary`), `num_trial=40` (`Sign-OPT`). Identical `sample_id`s reused across all `4` attacks and both threat models within each victim.",
        f"- **Revised Mathematical Threat Model (`{domain_policy}`):** For each mutable feature `j`, perturbations are bounded by `[min(dev_min_j, x_orig_j), max(dev_max_j, x_orig_j)]` without an additional source-relative distance cap, anchored bit-exactly at `x_orig` (`zero_norm_nonzero_phys_count={n_zero_norm_nonzero_phys}`). All immutable features (including all discrete actuators under `sensor_only_bounded`) are preserved bit-exact (`all_immutable_preserved={verification_payload['all_immutable_preserved']}`). **Mathematically bounded sensor perturbations do not demonstrate physical SWaT attack feasibility.**",
        "- **ASR Definitions:** Primary `Cond. ASR (Budget)` counts verified adversarial examples observed strictly within the `2,000` attack-oracle query budget (including valid examples retained when an ART search exhausts its budget). `ART-Ret ASR` separately reports success based strictly on ART's directly returned final candidate. Unexpected runtime exceptions are never classified as ordinary successes (`error` / `error_after_valid_evasion`).",
        "- **Coordinate-Space Scaling & Perturbation Distortion:** ART attacks optimize in normalized `source_enclosing_dev_box` coordinates, whereas `dev_range`-normalized distances (`L2_norm_dev`, `Linf_norm_dev`) scale physical deltas by `dev_range = dev_max - dev_min` (different scaling on out-of-range coordinates). Reported magnitudes are the **perturbations actually found**, not globally minimum required distortion.",
        "- **Descriptive Uncertainty & Population Scope:** Reported 95% Wilson intervals are **descriptive** only (within-episode observations are temporally dependent). Cross-model and full-vs-refined comparisons reflect **model-specific eligible TP populations** (e.g., `XGB` has only `14` full / `11` refined clean TPs in `1` episode), whereas within-victim comparisons across attacks and threat models are genuinely paired on identical `sample_id`s. High conditional ASR on a tiny eligible TP pool does **not** equate to high overall IDS vulnerability.",
        f"- **Execution & Verification Totals:** `{len(df_att)}` attempts across `{len(df_sel)}` victim-samples | `{verification_payload['total_attack_oracle_queries']:,}` attack-oracle queries (`max={verification_payload['max_oracle_queries_observed']}`, strictly `<= {max_queries}`) | `{verification_payload['total_clean_verification_queries']}` clean + `{verification_payload['total_final_verification_queries']}` final verification queries | wall clock `{total_elapsed:.2f} s` (`{total_elapsed / 60.0:.2f} min`).",
        f"- **Outcome Counts (`{len(df_att)}` attempts):** `{json.dumps(verification_payload['outcome_status_counts'])}`.",
        "",
        "## 2. Primary Threat Model (`sensor_only_bounded`, `source_enclosing_dev_box`)",
        "| Dev Rank | Config | Classifier | Attack | Clean Rec (`Elig TP`, `StrictInRng`) | Cond. ASR Budget (`Succ/Att`, Desc. 95% CI) | ART-Ret ASR | Outcomes (`S/S_exh/IF/US/B_no`) | Mean Oracle Q (`1st Ev Q`) | Found Mean L2 Norm (`Phys`) | EffBnd / DevBnd / ImmPres |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for tm_filter, header_title in (
        ("sensor_only_bounded", None),
        ("unconstrained_bounded_baseline", "## 3. Secondary Mathematical Baseline (`unconstrained_bounded_baseline`, `source_enclosing_dev_box`)"),
    ):
        if header_title:
            md.extend([
                "",
                header_title,
                "*(Mathematical baseline allowing continuous real-valued changes to discrete actuators; not physically realizable.)*",
                "",
                "| Dev Rank | Config | Classifier | Attack | Clean Rec (`Elig TP`, `StrictInRng`) | Cond. ASR Budget (`Succ/Att`, Desc. 95% CI) | ART-Ret ASR | Outcomes (`S/S_exh/IF/US/B_no`) | Mean Oracle Q (`1st Ev Q`) | Found Mean L2 Norm (`Phys`) | EffBnd / DevBnd / ImmPres |",
                "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
        for r in summary_rows:
            if r["threat_model"] != tm_filter:
                continue
            asr_s = (
                f"{r['conditional_asr']:.2f} (`{r['asr_fraction_str']}`, [{r['asr_ci95_wilson_low']:.2f}, {r['asr_ci95_wilson_high']:.2f}])"
                if r["conditional_asr"] is not None
                else "N/A"
            )
            art_s = (
                f"{r['conditional_asr_art_returned_only']:.2f} (`{r['asr_art_returned_fraction_str']}`)"
                if r["conditional_asr_art_returned_only"] is not None
                else "N/A"
            )
            out_s = (
                f"`{r['n_success_clean_stop']}/{r['n_success_before_budget_exhaustion']}/"
                f"{r['n_init_failed']}/{r['n_unsuccessful_search']}/{r['n_budget_exhausted_no_evasion']}`"
            )
            q1_s = f"{r['mean_first_evasion_query_succ']:.0f}" if r["mean_first_evasion_query_succ"] is not None else "N/A"
            l2_s = (
                f"{r['mean_l2_norm_dev_succ']:.3f} (`{r['mean_l2_phys_succ']:.2f}`)"
                if r["mean_l2_norm_dev_succ"] is not None
                else "N/A"
            )
            val_s = (
                f"`{r['mutable_within_effective_bounds_rate']:.2f} / "
                f"{r['mutable_within_dev_bounds_rate']:.2f} / "
                f"{r['immutable_preserved_rate']:.2f}`"
            )
            md.append(
                f"| {r['development_rank']} | `{r['feature_config']}` | `{r['classifier_name']}` | `{r['attack_name']}` | "
                f"`{r['clean_final_test_recall']:.3f}` (`{r['n_eligible_tp']}`, `{r['n_eligible_tp_strict_dev_in_range']}`) | "
                f"{asr_s} | {art_s} | {out_s} | `{r['mean_oracle_queries_all']:.0f}` (`{q1_s}`) | {l2_s} | {val_s} |"
            )

    md.extend([
        "",
        "## 4. Paired Within-Model Threat-Model Summary (`sensor_only_bounded` vs. `unconstrained_bounded_baseline`)",
        "*(Evaluated on identical `sample_id`s within each frozen victim configuration.)*",
        "",
        "| Dev Rank | Config | Classifier | Attack | Paired `N` | Primary ASR | Secondary ASR | Delta (`Sec - Prim`) | Both / PrimOnly / SecOnly / Neither |",
        "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    for _, wr in df_within.iterrows():
        md.append(
            f"| {int(wr['development_rank'])} | `{wr['feature_config']}` | `{wr['classifier_name']}` | `{wr['attack_name']}` | "
            f"`{int(wr['n_paired_identical_samples'])}` | `{wr['primary_asr_within_budget']:.2f}` | `{wr['secondary_asr_within_budget']:.2f}` | "
            f"`{wr['delta_asr_sec_minus_prim']:+.2f}` | `{int(wr['n_both_succeeded'])}/{int(wr['n_primary_only_succeeded'])}/{int(wr['n_secondary_only_succeeded'])}/{int(wr['n_neither_succeeded'])}` |"
        )

    md.extend([
        "",
        "## 5. Full vs. Refined Physical Comparison (Primary `sensor_only_bounded`)",
        "*(Note: Full and refined configurations generally have different eligible TP pools and selected `sample_id`s; `Shared IDs` quantifies exact overlap.)*",
        "",
        "| Classifier | Attack | Full Elig TP (`Att`) | Refined Elig TP (`Att`) | Shared IDs | Full ASR | Refined ASR | Delta (`Ref - Full`) | Full vs. Ref Init-Fail Rate |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    for _, fr in df_fvr[df_fvr["threat_model"] == "sensor_only_bounded"].iterrows():
        d_s = f"{fr['delta_asr_refined_minus_full']:+.2f}" if pd.notna(fr["delta_asr_refined_minus_full"]) else "N/A"
        md.append(
            f"| `{fr['classifier_name']}` | `{fr['attack_name']}` | `{int(fr['full_n_eligible_tp'])}` (`{int(fr['full_n_attempted'])}`) | "
            f"`{int(fr['refined_n_eligible_tp'])}` (`{int(fr['refined_n_attempted'])}`) | `{int(fr['n_shared_selected_sample_ids'])}` | "
            f"`{fr['full_asr_within_budget']:.2f}` | `{fr['refined_asr_within_budget']:.2f}` | `{d_s}` | "
            f"`{fr['full_init_failure_rate']:.2f}` vs `{fr['refined_init_failure_rate']:.2f}` |"
        )

    (out_dir / "final_test_adversarial_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    logger.info("Milestone 4 FULL FINAL-TEST EVALUATION completed cleanly in %.2fs -> %s", total_elapsed, out_dir)
    for h in logging.getLogger().handlers:
        try:
            h.flush()
        except Exception:
            pass

    tracked = sorted([p for p in out_dir.rglob("*") if p.is_file() and p.name != "artifact_checksums_sha256.json"])
    (out_dir / "artifact_checksums_sha256.json").write_text(
        json.dumps(
            {
                "freeze_manifest_sha256": fm_sha,
                "total_output_files_verified": len(tracked),
                "files_sha256": {p.relative_to(out_dir).as_posix(): sha256_file(p) for p in tracked},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "status": "PASS",
        "output_dir": str(out_dir),
        "verification": verification_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 4 full frozen adversarial evaluation on final_test.")
    parser.add_argument("--config", default=None, help="Path to configs/milestone_4_swat2015_final_test.yaml")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    args = parser.parse_args()

    res = run_milestone_4_final_eval(config_path=args.config, output_dir_override=args.output_dir)
    v = res["verification"]
    print("\n" + "=" * 76, flush=True)
    print("MILESTONE 4 FULL FINAL-TEST ADVERSARIAL EVALUATION COMPLETE", flush=True)
    print("=" * 76, flush=True)
    print(f"  status                 : {res['status']}", flush=True)
    print(f"  attempts               : {v['total_planned_attempts']}", flush=True)
    print(f"  attack_oracle_queries  : {v['total_attack_oracle_queries']}", flush=True)
    print(f"  zero_norm_nonzero_phys : {v['zero_norm_nonzero_phys_count']}", flush=True)
    print(f"  outcome_counts         : {v['outcome_status_counts']}", flush=True)
    print(f"  wall_clock_sec         : {v['stage_timings_seconds']['total_wall_clock_seconds']}", flush=True)
    print(f"  output_dir             : {res['output_dir']}", flush=True)
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
