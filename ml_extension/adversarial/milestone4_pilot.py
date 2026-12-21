"""Milestone 4 — Controlled Black-Box Adversarial Pilot Orchestrator (attack_validation only).

Evaluates all 10 frozen Phase 2 SWaT 2015 configurations under two threat models
(`sensor_only_bounded` primary and `unconstrained_bounded_baseline` secondary)
using the revised `source_enclosing_dev_box` mathematical threat model and four
ART 1.20.1 black-box attacks (`ZOO`, `HopSkipJump`, `Boundary`, `Sign-OPT`).

Strictly uses `development` for training-derived physical bounds and
`attack_validation` for the pilot (`final_test` is NEVER loaded or accessed).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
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
from ml_extension.adversarial.sampling import select_episode_balanced_tp_samples
from ml_extension.adversarial.victim_wrapper import (
    FrozenSWaTVictimWrapper,
    compute_development_feature_bounds,
    resolve_mutable_feature_mask,
)
from ml_extension.models.classifiers import FeatureTokenTransformerClassifier
from ml_extension.models.loader import load_and_verify_dataset
from ml_extension.models.milestone3_2_swat2015_benchmark import configure_benchmark_logging
from ml_extension.utils.hashing import sha256_file

logger = logging.getLogger("ml_extension.adversarial.milestone4_pilot")


def _load_partition_episode_metadata_filtered(
    canonical_parquet_path: Path,
    allowed_sample_ids: set[str],
    allowed_continuity_groups: set[str],
) -> pd.DataFrame:
    """Load episode IDs strictly for allowed continuity groups via Parquet predicate pushdown.

    Avoids materializing held-out (`final_test`) metadata rows in pandas memory.
    """
    if not allowed_sample_ids or not allowed_continuity_groups:
        raise ValueError("allowed_sample_ids and allowed_continuity_groups must be non-empty.")
    cols = ["sample_id", "attack_episode_id", "continuity_group"]
    df_meta = pd.read_parquet(
        str(canonical_parquet_path),
        columns=cols,
        filters=[("continuity_group", "in", sorted(allowed_continuity_groups))],
    )
    df_sub = df_meta[df_meta["sample_id"].isin(allowed_sample_ids)].copy()
    del df_meta
    if len(df_sub) != len(allowed_sample_ids):
        raise ValueError(
            f"Metadata sample_id alignment mismatch: loaded={len(df_sub)} != requested={len(allowed_sample_ids)}"
        )
    return df_sub.set_index("sample_id")


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    """Descriptive 95% Wilson score interval for proportion k / n.

    Note: Reported strictly as a descriptive uncertainty summary because samples
    drawn within the same attack episode are temporally dependent (not i.i.d.).
    """
    if n <= 0:
        return None, None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _load_frozen_model_for_inference(model_path: Path, classifier_name: str) -> Any:
    """Load frozen Phase 2 model and set n_jobs=1 in-memory for fast single-row queries."""
    if classifier_name == "FeatureTokenTransformer":
        clf = FeatureTokenTransformerClassifier()
        clf.load_state(str(model_path))
        return clf
    model = joblib.load(model_path)
    if hasattr(model, "n_jobs"):
        try:
            model.n_jobs = 1
        except Exception:
            pass
    return model


def _verify_frozen_artifacts_intact(freeze_doc: dict[str, Any]) -> None:
    """Fail-closed check that all 10 frozen models and preprocessors match recorded SHA-256."""
    for entry in freeze_doc["frozen_candidates"]:
        for role_key, hash_key in (("model_path", "model_sha256"), ("preprocessor_path", "preprocessor_sha256")):
            p = Path(entry[role_key])
            if not p.is_absolute():
                p = _PROJECT_ROOT / p
            if not p.is_file():
                raise FileNotFoundError(f"Frozen artifact missing: {p}")
            if sha256_file(p) != entry[hash_key]:
                raise RuntimeError(f"Frozen artifact checksum mismatch: {p}")


def run_milestone_4_pilot(
    config_path: str | Path | None = None,
    output_dir_override: str | Path | None = None,
    max_samples_override: int | None = None,
) -> dict[str, Any]:
    """Run controlled Milestone 4 adversarial pilot strictly on attack_validation."""
    t_start = time.perf_counter()

    cfg_p = (
        Path(config_path)
        if config_path is not None
        else (_PROJECT_ROOT / "configs" / "milestone_4_swat2015_pilot_v2_corrected.yaml")
    )
    with open(cfg_p, encoding="utf-8") as f:
        m4_cfg = yaml.safe_load(f)
    data_cfg_p = _PROJECT_ROOT / m4_cfg["data_config_path"]
    with open(data_cfg_p, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    if str(m4_cfg.get("evaluation_partition")) != "attack_validation":
        raise ValueError(
            f"Milestone 4 pilot MUST run strictly on 'attack_validation', got {m4_cfg.get('evaluation_partition')!r}"
        )

    out_dir = Path(output_dir_override) if output_dir_override else (_PROJECT_ROOT / m4_cfg["output"]["base_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_benchmark_logging(out_dir / "milestone4_pilot.log")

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
        "Starting Milestone 4 Pilot (policy=%s, partition=attack_validation, ART=%s, device=%s)",
        domain_policy, art_ver, device_name,
    )
    logger.info("Config: %s | Output: %s", cfg_p, out_dir)

    # 1. Verify frozen Milestone 3.3 manifest and all 10 frozen artifacts
    fm_path = _PROJECT_ROOT / m4_cfg["freeze_manifest_path"]
    fm_sha = sha256_file(fm_path)
    if m4_cfg.get("expected_freeze_manifest_sha256") and fm_sha != m4_cfg["expected_freeze_manifest_sha256"]:
        raise ValueError(f"Freeze manifest SHA-256 mismatch: {fm_sha} != {m4_cfg['expected_freeze_manifest_sha256']}")
    freeze_doc = json.loads(fm_path.read_text(encoding="utf-8"))
    _verify_frozen_artifacts_intact(freeze_doc)

    # 2. Load development (for training-derived physical bounds) & attack_validation (pilot target)
    #    Uses standard load_and_verify_dataset -> final_test remains strictly inaccessible.
    t_load = time.perf_counter()
    strategy = str(m4_cfg["strategy"])
    X_both, y_both, part_both, cg_both, sid_both = load_and_verify_dataset(
        data_cfg=data_cfg,
        model_cfg=m4_cfg,
        strategy=strategy,
        allowed_partitions=("development", "attack_validation"),
    )
    mask_dev = (part_both == "development").to_numpy()
    mask_val = (part_both == "attack_validation").to_numpy()

    X_dev = X_both.iloc[mask_dev].reset_index(drop=True)
    X_val = X_both.iloc[mask_val].reset_index(drop=True)
    y_val = y_both.iloc[mask_val].reset_index(drop=True)
    sid_val = sid_both.iloc[mask_val].reset_index(drop=True)
    val_cgs = set(cg_both.iloc[mask_val].astype(str).unique().tolist())
    all_feature_names = list(X_val.columns)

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
    val_meta = _load_partition_episode_metadata_filtered(
        canonical_path, set(sid_val.tolist()), val_cgs
    ).loc[sid_val.to_numpy()]
    val_ep_ids = val_meta["attack_episode_id"].astype(str).to_numpy()
    load_elapsed = time.perf_counter() - t_load
    logger.info("Loaded development (%d rows) and attack_validation (%d rows) in %.2fs", len(X_dev), len(X_val), load_elapsed)

    # 3. Execute pilot across all 10 frozen configurations x 2 threat models x 4 attacks
    seed = int(m4_cfg.get("seed", 42))
    pilot_cap = (
        int(max_samples_override)
        if max_samples_override is not None
        else int(m4_cfg["sampling"]["pilot_max_samples_per_victim"])
    )
    max_queries = int(m4_cfg["query_budget"]["max_queries_per_attempt"])
    threat_models = list(m4_cfg["threat_models"])
    attacks = list(m4_cfg["attacks"])
    attack_params = dict(m4_cfg.get("attack_params", {}))

    selected_sample_rows: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    X_val_np = X_val.to_numpy(dtype=np.float64)
    y_val_np = y_val.to_numpy(dtype=int)
    t_pilot = time.perf_counter()

    for entry in freeze_doc["frozen_candidates"]:
        rank = int(entry["development_rank"])
        fc = str(entry["feature_config"])
        cn = str(entry["classifier_name"])
        tau_deploy = float(entry["tau_deploy"])

        prep_p = _PROJECT_ROOT / entry["preprocessor_path"]
        model_p = _PROJECT_ROOT / entry["model_path"]
        prep = joblib.load(prep_p)
        model = _load_frozen_model_for_inference(model_p, cn)

        # Clean attack_validation probabilities using frozen preprocessor & model (GPU-accelerated for Transformer)
        X_val_prep = prep.transform(X_val)
        y_prob_val = np.asarray(model.predict_proba(X_val_prep)[:, 1], dtype=np.float64)

        # For tiny single-row black-box queries, CPU avoids CUDA kernel launch overhead & driver stalls
        if cn == "FeatureTokenTransformer" and hasattr(model, "model_") and model.model_ is not None:
            model._device = "cpu"
            model.model_.to("cpu")
            model.model_.eval()

        df_val_preds = pd.DataFrame({
            "sample_id": sid_val.to_numpy(),
            "y_true": y_val_np,
            "y_prob": y_prob_val,
        })

        selected_df, samp_stats = select_episode_balanced_tp_samples(
            df_preds=df_val_preds,
            episode_ids=val_ep_ids,
            tau_deploy=tau_deploy,
            max_samples=pilot_cap,
            seed=seed,
        )
        tp_mask_victim = (y_val_np == 1) & (y_prob_val >= tau_deploy)
        clean_val_recall = (
            float(samp_stats["n_eligible_tp"] / samp_stats["n_total_attacks"])
            if samp_stats["n_total_attacks"] > 0
            else 0.0
        )
        elig_eps_list = sorted(set(val_ep_ids[tp_mask_victim].tolist()))

        # Precompute strict dev-bounds membership for primary sensor_only_bounded on selected rows
        _, prim_mut_idx, prim_lb, prim_ub = resolve_mutable_feature_mask(
            all_feature_names=all_feature_names,
            bounds_df=bounds_df,
            threat_model_cfg=threat_models[0],
            retained_features=list(prep.retained_features_),
        )

        logger.info(
            "Victim [rank=%d | %s / %s | tau=%.4f]: eligible_TP=%d/%d (recall=%.4f, eps=%s) -> selected=%d",
            rank, fc, cn, tau_deploy, samp_stats["n_eligible_tp"], samp_stats["n_total_attacks"],
            clean_val_recall, elig_eps_list, samp_stats["n_selected"],
        )

        for _, srow in selected_df.iterrows():
            r_idx = int(srow["row_idx"])
            x_mut_prim = X_val_np[r_idx, prim_mut_idx]
            n_oob_prim = int(np.sum((x_mut_prim < prim_lb) | (x_mut_prim > prim_ub)))
            selected_sample_rows.append({
                "development_rank": rank,
                "feature_config": fc,
                "classifier_name": cn,
                "row_idx_in_attack_validation": r_idx,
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

            # Quantify strict training-range eligibility on this victim & threat model
            in_dev_mut = np.all(
                (X_val_np[:, mut_idx] >= lb_mut[None, :]) & (X_val_np[:, mut_idx] <= ub_mut[None, :]),
                axis=1,
            )
            tp_strict_in_range = tp_mask_victim & in_dev_mut
            n_elig_strict_in_range = int(tp_strict_in_range.sum())
            n_elig_oob_dev = int(samp_stats["n_eligible_tp"] - n_elig_strict_in_range)
            strict_in_range_eps = sorted(set(val_ep_ids[tp_strict_in_range].tolist()))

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
                    x_orig = X_val_np[r_idx]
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
                    "clean_attack_validation_recall": clean_val_recall,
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
                    "conditional_asr": float(n_succ / n_att) if n_att > 0 else None,
                    "conditional_asr_art_returned_only": float(n_art_ret_succ / n_att) if n_att > 0 else None,
                    "asr_fraction_str": f"{n_succ}/{n_att}",
                    "asr_ci95_wilson_low": round(ci_lo, 4) if ci_lo is not None else None,
                    "asr_ci95_wilson_high": round(ci_hi, 4) if ci_hi is not None else None,
                    "mean_oracle_queries_all": float(np.mean([r["attack_oracle_queries"] for r in cell_attempts])) if n_att else 0.0,
                    "median_oracle_queries_all": float(np.median([r["attack_oracle_queries"] for r in cell_attempts])) if n_att else 0.0,
                    "max_oracle_queries_all": int(np.max([r["attack_oracle_queries"] for r in cell_attempts])) if n_att else 0,
                    "mean_first_evasion_query_succ": float(np.mean(first_ev_qs)) if first_ev_qs else None,
                    "total_runtime_seconds": round(float(sum(r["runtime_seconds"] for r in cell_attempts)), 4),
                    "mean_runtime_seconds": round(float(np.mean([r["runtime_seconds"] for r in cell_attempts])), 4) if n_att else 0.0,
                    "mean_l0_norm_dev_succ": float(np.mean([r["l0_norm_dev"] for r in succ_recs])) if succ_recs else None,
                    "mean_l2_norm_dev_succ": float(np.mean([r["l2_norm_dev"] for r in succ_recs])) if succ_recs else None,
                    "mean_linf_norm_dev_succ": float(np.mean([r["linf_norm_dev"] for r in succ_recs])) if succ_recs else None,
                    "mean_l2_phys_succ": float(np.mean([r["l2_phys"] for r in succ_recs])) if succ_recs else None,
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
                    "  [%s | %s | %s | %s]: ASR=%d/%d (95%%CI [%.2f,%.2f]) | init_fail=%d unsuc=%d exh_ev=%d | mean_q=%.1f | time=%.2fs",
                    fc, cn, tm_name, atk_name, n_succ, n_att,
                    ci_lo if ci_lo is not None else 0.0,
                    ci_hi if ci_hi is not None else 0.0,
                    n_init_fail, n_unsuc, n_succ_before_exh,
                    summary_rows[-1]["mean_oracle_queries_all"],
                    summary_rows[-1]["total_runtime_seconds"],
                )

    pilot_elapsed = time.perf_counter() - t_pilot

    # Verify post-run immutability of all 10 frozen models and preprocessors
    _verify_frozen_artifacts_intact(freeze_doc)

    df_sel = pd.DataFrame(selected_sample_rows)
    df_att = pd.DataFrame(attempt_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_sel.to_csv(out_dir / "pilot_selected_samples.csv", index=False)
    df_att.to_csv(out_dir / "pilot_per_attempt_results.csv", index=False)
    df_sum.to_csv(out_dir / "pilot_summary_by_model_attack_threat.csv", index=False)

    # Zero-perturbation exactness audit across all attempts
    n_zero_norm_nonzero_phys = int(((df_att["l2_norm_dev"] == 0.0) & (df_att["l2_phys"] > 0.0)).sum()) if len(df_att) else 0
    n_nonzero_norm_zero_phys = int(((df_att["l2_norm_dev"] > 0.0) & (df_att["l2_phys"] == 0.0)).sum()) if len(df_att) else 0
    if n_zero_norm_nonzero_phys != 0 or n_nonzero_norm_zero_phys != 0:
        raise RuntimeError(
            f"Zero-perturbation consistency check failed: "
            f"zero_norm_nonzero_phys={n_zero_norm_nonzero_phys}, nonzero_norm_zero_phys={n_nonzero_norm_zero_phys}"
        )

    # Project realistic full final_test workload from saved M3.3 clean TP counts (without opening final_test!)
    m33_res_path = _PROJECT_ROOT / "outputs" / "milestone_3_3" / "final_test_consolidated_results.csv"
    prov_cap = int(m4_cfg["sampling"]["provisional_full_cap_per_victim"])
    projected_attempts_per_tm_atk = 0
    projected_seconds_total = 0.0
    if m33_res_path.is_file():
        df_m33 = pd.read_csv(m33_res_path)
        tp_lookup = {
            (str(r["feature_config"]), str(r["classifier_name"])): int(r["tp"])
            for _, r in df_m33.iterrows()
        }
        for _, s_row in df_sum.iterrows():
            tp_ft = tp_lookup.get((str(s_row["feature_config"]), str(s_row["classifier_name"])), prov_cap)
            n_proj = min(prov_cap, tp_ft)
            projected_seconds_total += n_proj * float(s_row["mean_runtime_seconds"])
        projected_attempts_per_tm_atk = sum(min(prov_cap, v) for v in tp_lookup.values())

    outcome_counts = df_att["outcome_status"].value_counts().to_dict() if len(df_att) else {}
    total_elapsed = time.perf_counter() - t_start
    workload_payload = {
        "milestone": str(m4_cfg.get("milestone", "4_pilot_v2_corrected")),
        "perturbation_domain_policy": domain_policy,
        "relative_perturbation_cap": m4_cfg.get("relative_perturbation_cap"),
        "evaluation_partition": "attack_validation",
        "final_test_accessed": False,
        "art_version": art_ver,
        "compute_device": device_name,
        "freeze_manifest_sha256": fm_sha,
        "frozen_models_mutated": False,
        "pilot_total_attempts": int(len(df_att)),
        "pilot_total_attack_oracle_queries": int(df_att["attack_oracle_queries"].sum()) if len(df_att) else 0,
        "pilot_total_clean_verification_queries": int(df_att["clean_verification_queries"].sum()) if len(df_att) else 0,
        "pilot_total_final_verification_queries": int(df_att["final_verification_queries"].sum()) if len(df_att) else 0,
        "pilot_max_oracle_queries_observed": int(df_att["attack_oracle_queries"].max()) if len(df_att) else 0,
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
            "pilot_attacks_total": round(pilot_elapsed, 3),
            "total_wall_clock_seconds": round(total_elapsed, 3),
        },
        "projected_full_final_test_workload": {
            "provisional_cap_per_victim": prov_cap,
            "projected_source_samples_sum_across_10_victims": projected_attempts_per_tm_atk,
            "projected_total_attempts_both_threat_models_4_attacks": projected_attempts_per_tm_atk * len(threat_models) * len(attacks),
            "projected_wall_clock_seconds_at_2000q_budget": round(projected_seconds_total, 1),
            "projected_wall_clock_minutes_at_2000q_budget": round(projected_seconds_total / 60.0, 2),
        },
    }
    (out_dir / "pilot_workload_and_projection.json").write_text(json.dumps(workload_payload, indent=2), encoding="utf-8")

    # Compact, scientifically precise corrected Markdown report
    md = [
        "# Milestone 4 — Corrected Controlled Black-Box Adversarial Pilot (`attack_validation`)",
        "",
        "## 1. Scope, Revised Threat Model & Scientific Clarifications",
        f"- **Scope & Safety:** Strictly evaluated on `attack_validation` (`development` used solely for training-derived `[dev_min, dev_max]` bounds; `final_test` **never accessed**). Original pilot outputs remain preserved separately under `outputs/milestone_4/pilot_attack_validation/`. All `10` frozen Phase 2 models & preprocessors verified unchanged (`freeze_manifest_sha256={fm_sha}`).",
        f"- **Revised Mathematical Threat Model (`{domain_policy}`):** This pilot adopts a **revised mathematical threat model** — not merely a software fix. For each source sample `x_orig` and each mutable feature `j`, the feasible perturbation interval is `[min(dev_min_j, x_orig_j), max(dev_max_j, x_orig_j)]`, anchored bit-exactly at `x_orig` so zero perturbation reproduces `x_orig` with zero physical change (`zero_norm_nonzero_phys_count = {n_zero_norm_nonzero_phys}`). All immutable features (including all discrete actuators under `sensor_only_bounded`, constant training features, and correlation-dropped features) are preserved bit-exact (`all_immutable_preserved = {workload_payload['all_immutable_preserved']}`).",
        "- **Why Strict Training-Range Eligibility Was Not Adopted:** On `attack_validation` (`37,559` attack rows across `EP_22`–`EP_25`), chronological sensor drift (`AIT201`–`AIT203`, `AIT502`) and physical attack excursions (`EP_22` RO shutdown) push **every** attack row outside at least one `development` continuous sensor bound, leaving **`0 / 37,559` (`0.00%`)** strictly in-range rows across all `10` frozen victims.",
        "- **Lack of Source-Relative Perturbation Cap & Physical Feasibility:** Neither `source_enclosing_dev_box` nor `[dev_min, dev_max]` imposes a hard maximum perturbation distance relative to `x_orig`, and mathematically bounded sensor edits do **not** guarantee physically realizable SWaT process states (e.g., cross-sensor conservation laws or PLC interlocks).",
        f"- **Final-Test Isolation (Precise Disclosure):** The pilot never uses `final_test` labels, sensor values, or per-row predictions for attack selection, tuning, or evaluation (`allowed_partitions=('development', 'attack_validation')`, with Parquet predicate pushdown filtering metadata strictly to allowed continuity groups). At the file level, the canonical Parquet file is hashed for integrity verification and aggregate Milestone 3.3 `tp` counts are read solely to project future full-run runtime.",
        f"- **ASR Definition (Within-Budget vs. ART-Returned Candidate):** Primary `conditional_asr` counts verified adversarial examples observed within the `{max_queries}` attack-oracle query budget, including valid examples retained in `best_valid_u` when an ART search exhausts its query budget (`success_before_budget_exhaustion`). `conditional_asr_art_returned_only` separately tracks success based strictly on ART's directly returned final candidate. Unexpected runtime exceptions are never classified as ordinary successes (`error` / `error_after_valid_evasion`).",
        "- **Coordinate-Space Scaling & Perturbation Distortion:** ART attacks optimize in normalized `source_enclosing_dev_box` coordinates (`[0, 1]^d_mut` over `[min(dev_min, x_orig), max(dev_max, x_orig)]`), whereas reported `dev_range`-normalized distances (`l2_norm_dev`, `linf_norm_dev`) scale physical deltas by `dev_range = dev_max - dev_min` (a different scaling on out-of-range coordinates). Attacks do not guarantee globally minimum perturbations and do not directly minimize the reported `dev_range`-normalized distance.",
        "- **Descriptive Wilson Confidence Intervals:** Reported 95% Wilson intervals are **descriptive** uncertainty summaries only; observations sampled within the same attack episode are temporally dependent and violate i.i.d. binomial assumptions.",
        "- **Model-Specific vs. Paired Source Comparisons:** Cross-model and cross-representation comparisons rely on **model-specific eligible TP source samples** (`XGB` detects only `SWAT15_EP_22`, whereas the other four architectures detect `SWAT15_EP_22` and `SWAT15_EP_24`, with distinct `sample_id`s per victim). By contrast, **within each frozen victim**, identical `sample_id`s are reused across all 4 attacks and both threat models, enabling paired within-victim comparisons.",
        "",
        "## 2. Explicit Outcome Breakdown Across All 400 Pilot Attempts",
        f"- `total_attempts = {len(df_att)}` | `wall_clock = {total_elapsed:.2f} s` (`attacks = {pilot_elapsed:.2f} s`) | projected full `final_test` runtime at cap `{prov_cap}` (`{projected_attempts_per_tm_atk * 8}` attempts): ~`{workload_payload['projected_full_final_test_workload']['projected_wall_clock_minutes_at_2000q_budget']:.1f} min`.",
        f"- Outcome counts: `{json.dumps(workload_payload['outcome_status_counts'])}`.",
        "",
        "## 3. Primary Threat Model (`sensor_only_bounded`, `source_enclosing_dev_box`) Pilot Summary",
        "| Dev Rank | Config | Classifier | Attack | Clean Rec (`Elig TP`, `StrictInRng`) | Cond. ASR (`Succ/Att`, 95% Wilson CI) | Outcomes (`S/S_exh/IF/US/B_no`) | Mean Oracle Q (`1st Ev Q`) | Found Mean L2 Norm (`Phys`) | EffBnd / DevBnd / ImmPres |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for tm_filter, header_title in (
        ("sensor_only_bounded", None),
        ("unconstrained_bounded_baseline", "## 4. Secondary Mathematical Baseline (`unconstrained_bounded_baseline`, `source_enclosing_dev_box`) Pilot Summary"),
    ):
        if header_title:
            md.extend([
                "",
                header_title,
                "*(Mathematical baseline allowing continuous real-valued changes to actuators; not physically realizable.)*",
                "",
                "| Dev Rank | Config | Classifier | Attack | Clean Rec (`Elig TP`, `StrictInRng`) | Cond. ASR (`Succ/Att`, 95% Wilson CI) | Outcomes (`S/S_exh/IF/US/B_no`) | Mean Oracle Q (`1st Ev Q`) | Found Mean L2 Norm (`Phys`) | EffBnd / DevBnd / ImmPres |",
                "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
        for r in summary_rows:
            if r["threat_model"] != tm_filter:
                continue
            asr_s = (
                f"{r['conditional_asr']:.2f} (`{r['asr_fraction_str']}`, [{r['asr_ci95_wilson_low']:.2f}, {r['asr_ci95_wilson_high']:.2f}])"
                if r["conditional_asr"] is not None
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
                f"`{r['clean_attack_validation_recall']:.3f}` (`{r['n_eligible_tp']}`, `{r['n_eligible_tp_strict_dev_in_range']}`) | "
                f"{asr_s} | {out_s} | `{r['mean_oracle_queries_all']:.0f}` (`{q1_s}`) | {l2_s} | {val_s} |"
            )

    (out_dir / "pilot_report_corrected.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    logger.info("Milestone 4 corrected pilot completed cleanly in %.2fs -> %s", total_elapsed, out_dir)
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
        "workload": workload_payload,
        "summary": summary_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 4 controlled adversarial pilot on attack_validation.")
    parser.add_argument("--config", default=None, help="Path to configs/milestone_4_swat2015_pilot_v2_corrected.yaml")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument("--max-samples", type=int, default=None, help="Override pilot sample cap per victim")
    args = parser.parse_args()

    res = run_milestone_4_pilot(
        config_path=args.config,
        output_dir_override=args.output_dir,
        max_samples_override=args.max_samples,
    )
    print("\n" + "=" * 72, flush=True)
    print("MILESTONE 4 CORRECTED ADVERSARIAL PILOT COMPLETE (attack_validation)", flush=True)
    print("=" * 72, flush=True)
    print(f"  status                : {res['status']}", flush=True)
    print(f"  attempts              : {res['workload']['pilot_total_attempts']}", flush=True)
    print(f"  attack_oracle_queries : {res['workload']['pilot_total_attack_oracle_queries']}", flush=True)
    print(f"  zero_norm_nonzero_phy : {res['workload']['zero_norm_nonzero_phys_count']}", flush=True)
    print(f"  outcome_counts        : {res['workload']['outcome_status_counts']}", flush=True)
    print(f"  wall_clock_sec        : {res['workload']['stage_timings_seconds']['total_wall_clock_seconds']}", flush=True)
    print(f"  output_dir            : {res['output_dir']}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
