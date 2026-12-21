"""Milestone 3.3 — Methodology Freeze and Final Clean Evaluation (SWaT 2015 Split S1).

Two strictly separated phases:
1. Phase 0 (Pre-Access Methodology Freeze): before accessing `final_test`, verifies
   Milestone 3.2D integrity, reads actual `retained_features_` from each saved
   Phase 2 preprocessor, hashes every frozen model/preprocessor/threshold/ranking
   across all 10 configurations, and locks `methodology_freeze_manifest.json`.
2. Phase 1 (Single-Pass Clean Evaluation): unseals `final_test` solely through
   `load_final_test_with_freeze_guard`, evaluates all 10 frozen configurations once
   without retraining, hyperparameter tuning, or threshold recalibration, computes
   classification, confusion-matrix, prevalence baseline, episode/operational, and
   diagnostic-only Recall@FPR metrics, and verifies zero post-run artifact mutation.

Never executes adversarial attacks and leaves frozen models/thresholds intact for
subsequent adversarial robustness studies.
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

from ml_extension.data.swat2015_pipeline import evaluate_swat2015_episode_and_alarm_metrics
from ml_extension.models.classifiers import FeatureTokenTransformerClassifier
from ml_extension.models.loader import load_final_test_with_freeze_guard
from ml_extension.models.metrics import compute_comprehensive_metrics
from ml_extension.models.milestone3_2_swat2015_benchmark import (
    compute_prevalence_baselines,
    compute_retrospective_roc_recall_at_fpr,
    configure_benchmark_logging,
    load_partition_temporal_episode_metadata,
)
from ml_extension.utils.hashing import sha256_file

logger = logging.getLogger("ml_extension.models.milestone3_3_swat2015_final_eval")


def _rel_or_str(p: Path) -> str:
    """Return path relative to project root when possible for clean portable manifests."""
    try:
        return p.resolve().relative_to(_PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def build_and_lock_methodology_freeze(
    m33_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    out_dir: Path,
    upstream_dir: Path | None = None,
    verify_upstream_checksums: bool = True,
) -> tuple[Path, str, dict[str, Any]]:
    """Verify Milestone 3.2D artifacts and lock methodology_freeze_manifest.json BEFORE accessing final_test."""
    up_cfg = m33_cfg["upstream_frozen_run"]
    m32d_dir = Path(upstream_dir) if upstream_dir is not None else (_PROJECT_ROOT / up_cfg["milestone_3_2d_dir"])
    if not m32d_dir.is_dir():
        raise FileNotFoundError(f"Upstream Milestone 3.2D directory missing: {m32d_dir}")

    strategy = str(m33_cfg["strategy"])
    canonical_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    canon_sha = sha256_file(canonical_path)
    split_manifest_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / "selected_split_manifest.json"
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    split_sha = str(split_manifest["candidate_splits"][strategy]["split_content_hash"])

    if up_cfg.get("expected_canonical_byte_hash") and canon_sha != up_cfg["expected_canonical_byte_hash"]:
        raise ValueError(f"Canonical hash mismatch: {canon_sha} != {up_cfg['expected_canonical_byte_hash']}")
    if up_cfg.get("expected_split_content_hash") and split_sha != up_cfg["expected_split_content_hash"]:
        raise ValueError(f"Split hash mismatch: {split_sha} != {up_cfg['expected_split_content_hash']}")

    if up_cfg.get("require_diagnostics_passed", True):
        sanity_p = m32d_dir / "diagnostics" / "sanity_check_report.json"
        sanity = json.loads(sanity_p.read_text(encoding="utf-8"))
        if not sanity.get("all_passed", False):
            raise RuntimeError(f"Upstream diagnostics report all_passed != True: {sanity_p}")

    if verify_upstream_checksums and up_cfg.get("verify_m32d_checksums", True):
        chk_p = m32d_dir / "artifact_checksums_sha256.json"
        chk = json.loads(chk_p.read_text(encoding="utf-8"))
        bad = [
            rel for rel, exp_h in chk["files_sha256"].items()
            if not (m32d_dir / rel).is_file() or sha256_file(m32d_dir / rel) != exp_h
        ]
        if bad:
            raise RuntimeError(f"Upstream Milestone 3.2D checksum mismatches ({len(bad)}): {bad[:5]}")

    lb_path = m32d_dir / "consolidated_leaderboard_10_candidates.csv"
    bp_path = m32d_dir / "grid_search" / "best_hyperparameters.json"
    lb_df = pd.read_csv(lb_path).sort_values("rank_by_cross_fitted_attack_f1", ascending=True).reset_index(drop=True)
    best_params = json.loads(bp_path.read_text(encoding="utf-8"))["best_params"]

    expected_pairs = {(fc, cn) for fc in m33_cfg["feature_configs"] for cn in m33_cfg["classifiers"]}
    found_pairs = {(str(r["feature_config"]), str(r["classifier_name"])) for _, r in lb_df.iterrows()}
    if found_pairs != expected_pairs or len(lb_df) != len(expected_pairs):
        raise ValueError(f"Upstream leaderboard candidates {found_pairs} != expected {expected_pairs}")

    frozen_candidates: list[dict[str, Any]] = []
    for _, row in lb_df.iterrows():
        fc = str(row["feature_config"])
        cn = str(row["classifier_name"])
        rank = int(row["rank_by_cross_fitted_attack_f1"])

        cand_dir = m32d_dir / fc / cn
        dev_dir = cand_dir / "development"
        val_dir = cand_dir / "attack_validation"

        tau_path = dev_dir / "deployment_threshold.json"
        tau_deploy = float(json.loads(tau_path.read_text(encoding="utf-8"))["tau_deploy"])

        prep_path = val_dir / "preprocessor.pkl"
        ret_json_path = val_dir / "retained_features.json"
        model_path = val_dir / ("model.pt" if cn == "FeatureTokenTransformer" else "model.pkl")
        if not prep_path.is_file() or not model_path.is_file() or not ret_json_path.is_file():
            raise FileNotFoundError(f"Missing frozen Phase 2 artifact(s) for {fc}/{cn} under {val_dir}")

        # Read actual retained feature list directly from saved preprocessor object (do not hardcode counts)
        prep_obj = joblib.load(prep_path)
        actual_retained = list(prep_obj.retained_features_)
        saved_ret_json = list(json.loads(ret_json_path.read_text(encoding="utf-8")))
        if actual_retained != saved_ret_json:
            raise ValueError(f"Preprocessor retained_features_ differs from retained_features.json for {fc}/{cn}")

        frozen_candidates.append({
            "development_rank": rank,
            "feature_config": fc,
            "classifier_name": cn,
            "source_run": str(row.get("source_run", "")),
            "hyperparameters": dict(best_params[fc][cn]),
            "tau_deploy": tau_deploy,
            "deployment_threshold_path": _rel_or_str(tau_path),
            "deployment_threshold_sha256": sha256_file(tau_path),
            "preprocessor_path": _rel_or_str(prep_path),
            "preprocessor_sha256": sha256_file(prep_path),
            "model_path": _rel_or_str(model_path),
            "model_sha256": sha256_file(model_path),
            "retained_features_count": len(actual_retained),
            "retained_features": actual_retained,
            "dropped_constant_cols": list(getattr(prep_obj, "dropped_constant_cols_", [])),
            "dropped_correlated_cols": list(getattr(prep_obj, "dropped_correlated_cols_", [])),
            "development_cv_cross_fitted_f1": float(row["cross_fitted_attack_f1"]),
            "development_cv_std_f1": float(row["std_fold_attack_f1"]),
            "development_pooled_oof_f1": float(row["pooled_oof_calibrated_f1"]),
            "development_cv_mean_ap": float(row["mean_fold_pr_auc"]),
            "development_cv_mean_roc_auc": float(row["mean_fold_roc_auc"]),
            "attack_validation_full_f1": float(row["attack_validation_full_f1"]),
            "attack_validation_full_ap": float(row["attack_validation_full_ap"]),
            "attack_validation_ep22_excl_f1": float(row["attack_validation_ep22_excl_f1"]),
            "attack_validation_ep22_excl_ap": float(row["attack_validation_ep22_excl_ap"]),
        })

    freeze_doc = {
        "milestone": "3.3",
        "status": "FROZEN",
        "dataset_id": m33_cfg.get("dataset_id", "swat_2015_blocks_ad_canonical"),
        "strategy": strategy,
        "canonical_parquet_sha256": canon_sha,
        "split_content_hash": split_sha,
        "upstream_milestone_3_2d_dir": _rel_or_str(m32d_dir),
        "freeze_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "access_control_policy": {
            "standard_loader_final_test_blocked": True,
            "gate_function": "ml_extension.models.loader.load_final_test_with_freeze_guard",
            "retraining_permitted": False,
            "threshold_recalibration_permitted": False,
            "hyperparameter_tuning_permitted": False,
            "ranking_mutation_permitted": False,
            "retrospective_recall_at_fpr_role": "diagnostic_only",
        },
        "frozen_evaluation_protocol": {
            "classification_metrics": [
                "accuracy", "attack_precision", "attack_recall", "attack_f1",
                "pr_auc (AP)", "roc_auc", "fpr", "fnr", "balanced_accuracy",
                "confusion_matrix (tn, fp, fn, tp)",
            ],
            "episode_and_operational_metrics": [
                "episode_detection_rate", "macro_per_episode_recall",
                "detection_latency_seconds_median", "detection_latency_seconds_mean",
                "detection_latency_seconds_max", "point_false_alarms_per_hour",
                "contiguous_false_alarm_events", "event_false_alarms_per_hour",
            ],
            "retrospective_diagnostic_only": m33_cfg["evaluation"]["retrospective_fpr_budgets"],
            "ranking_rule": "Preserved development_rank (1..10) from Milestone 3.2D consolidated leaderboard.",
        },
        "frozen_candidates": frozen_candidates,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    fm_path = out_dir / "methodology_freeze_manifest.json"
    fm_path.write_text(json.dumps(freeze_doc, indent=2), encoding="utf-8")
    fm_sha = sha256_file(fm_path)
    return fm_path, fm_sha, freeze_doc


def _load_frozen_model(model_path: Path, classifier_name: str) -> Any:
    """Load a frozen Phase 2 model checkpoint (.pt for Transformer, .pkl for classical)."""
    if classifier_name == "FeatureTokenTransformer":
        clf = FeatureTokenTransformerClassifier()
        clf.load_state(str(model_path))
        return clf
    return joblib.load(model_path)


def run_milestone_3_3(
    config_path: str | Path | None = None,
    output_dir_override: str | Path | None = None,
    upstream_dir_override: str | Path | None = None,
    verify_upstream_checksums: bool = True,
) -> dict[str, Any]:
    """Execute Milestone 3.3 pre-access freeze and single-pass final clean evaluation."""
    t_start = time.perf_counter()

    cfg_p = Path(config_path) if config_path is not None else (_PROJECT_ROOT / "configs" / "milestone_3_3_swat2015.yaml")
    with open(cfg_p, encoding="utf-8") as f:
        m33_cfg = yaml.safe_load(f)
    data_cfg_p = _PROJECT_ROOT / m33_cfg["data_config_path"]
    with open(data_cfg_p, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    out_dir = Path(output_dir_override) if output_dir_override else (_PROJECT_ROOT / m33_cfg["output"]["base_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_benchmark_logging(out_dir / "milestone3_3_evaluation.log")

    device_name = "cpu"
    try:
        import torch
        device_name = f"cuda ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "cpu"
    except Exception:
        pass

    logger.info("Starting Milestone 3.3 — Methodology Freeze & Final Clean Evaluation (device=%s)", device_name)
    logger.info("Config: %s | Data config: %s | Output: %s", cfg_p, data_cfg_p, out_dir)

    # ── Phase 0: Lock Methodology Freeze BEFORE accessing final_test ──
    t0 = time.perf_counter()
    fm_path, fm_sha, freeze_doc = build_and_lock_methodology_freeze(
        m33_cfg=m33_cfg,
        data_cfg=data_cfg,
        out_dir=out_dir,
        upstream_dir=Path(upstream_dir_override) if upstream_dir_override else None,
        verify_upstream_checksums=verify_upstream_checksums,
    )
    freeze_elapsed = time.perf_counter() - t0
    logger.info(
        "Phase 0 Methodology Freeze locked (%d candidates, sha256=%s) in %.2fs",
        len(freeze_doc["frozen_candidates"]), fm_sha[:16], freeze_elapsed,
    )

    # ── Phase 1: Controlled Single-Pass Load of final_test ──
    t_load = time.perf_counter()
    strategy = str(m33_cfg["strategy"])
    X_test, y_test, part_test, cg_test, sid_test = load_final_test_with_freeze_guard(
        data_cfg=data_cfg,
        model_cfg=m33_cfg,
        strategy=strategy,
        freeze_manifest_path=fm_path,
        expected_freeze_sha256=fm_sha,
        expected_candidate_count=len(freeze_doc["frozen_candidates"]),
    )
    assert (part_test == "final_test").all()
    canonical_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    meta_test = load_partition_temporal_episode_metadata(canonical_path, set(sid_test.tolist()))
    meta_aligned = meta_test.loc[sid_test.to_numpy()]
    load_elapsed = time.perf_counter() - t_load
    logger.info("Loaded final_test via freeze guard in %.2fs (%d rows)", load_elapsed, len(X_test))

    # Baselines for final_test + upstream partitions for compact context
    seed = int(m33_cfg.get("seed", 42))
    yt_arr = y_test.to_numpy(dtype=int)
    ep_ids_arr = meta_aligned["attack_episode_id"].to_numpy()
    ts_arr = meta_aligned["normalized_timestamp"].to_numpy()
    cg_arr = cg_test.to_numpy()

    ft_base = compute_prevalence_baselines(yt_arr, seed=seed + 200)
    n_ft_episodes = int(meta_aligned.loc[yt_arr == 1, "attack_episode_id"].nunique())
    ft_baseline_row = {
        "scope": "final_test",
        "continuity_groups": "; ".join(sorted(cg_test.unique().tolist())),
        **ft_base,
        "normal_operating_hours": round(ft_base["n_normal_rows"] / 3600.0, 6),
        "n_episodes": n_ft_episodes,
    }
    pd.DataFrame([ft_baseline_row]).to_csv(out_dir / "final_test_prevalence_baselines.csv", index=False)

    # Single-pass frozen evaluation across all 10 candidates
    t_eval = time.perf_counter()
    fpr_budgets = tuple(float(b) for b in m33_cfg["evaluation"]["retrospective_fpr_budgets"])
    m32d_dir = (
        Path(upstream_dir_override)
        if upstream_dir_override is not None
        else (_PROJECT_ROOT / m33_cfg["upstream_frozen_run"]["milestone_3_2d_dir"])
    )
    m32d_val_df = pd.read_csv(m32d_dir / "attack_validation_detailed_summary.csv")

    results_rows: list[dict[str, Any]] = []
    per_episode_rows: list[dict[str, Any]] = []
    cross_part_rows: list[dict[str, Any]] = []

    for entry in freeze_doc["frozen_candidates"]:
        rank = int(entry["development_rank"])
        fc = str(entry["feature_config"])
        cn = str(entry["classifier_name"])
        tau_deploy = float(entry["tau_deploy"])

        prep_p = Path(entry["preprocessor_path"])
        if not prep_p.is_absolute():
            prep_p = _PROJECT_ROOT / prep_p
        model_p = Path(entry["model_path"])
        if not model_p.is_absolute():
            model_p = _PROJECT_ROOT / model_p

        t_c = time.perf_counter()
        prep = joblib.load(prep_p)
        if list(prep.retained_features_) != list(entry["retained_features"]):
            raise RuntimeError(f"Retained features mismatch on load for {fc}/{cn}")
        model = _load_frozen_model(model_p, cn)

        X_test_prep = prep.transform(X_test)
        if X_test_prep.shape[1] != len(prep.retained_features_):
            raise RuntimeError(f"Transformed feature count mismatch for {fc}/{cn}")

        y_prob = model.predict_proba(X_test_prep)[:, 1]
        y_pred = (y_prob >= tau_deploy).astype(int)
        cand_elapsed = time.perf_counter() - t_c

        cm_metrics = compute_comprehensive_metrics(yt_arr, y_pred, y_prob)
        ep_metrics = evaluate_swat2015_episode_and_alarm_metrics(
            y_true=yt_arr,
            y_pred=y_pred,
            episode_ids=ep_ids_arr,
            timestamps=ts_arr,
            continuity_groups=cg_arr,
        )
        retro_diag = compute_retrospective_roc_recall_at_fpr(yt_arr, y_prob, budgets=fpr_budgets)
        cm = cm_metrics["confusion_matrix"]

        # Persist per-candidate predictions & metrics cleanly
        cand_out = out_dir / "per_candidate_predictions" / fc / cn
        cand_out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "sample_id": sid_test.to_numpy(),
            "continuity_group": cg_arr,
            "y_true": yt_arr,
            "y_prob": y_prob,
            "y_pred": y_pred,
        }).to_parquet(cand_out / "predictions.parquet", index=False)

        metrics_payload = {
            "development_rank": rank,
            "feature_config": fc,
            "classifier_name": cn,
            "frozen_tau_deploy": tau_deploy,
            "retained_features_count": len(prep.retained_features_),
            "retained_features": list(prep.retained_features_),
            "final_test_metrics": cm_metrics,
            "episode_and_operational_metrics": ep_metrics,
            "retrospective_diagnostic_only": retro_diag,
            "inference_seconds": round(cand_elapsed, 4),
        }
        (cand_out / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

        # Per-episode rows on final_test
        ep_df = pd.DataFrame({
            "timestamp": pd.to_datetime(ts_arr),
            "episode_id": ep_ids_arr.astype(str),
            "continuity_group": cg_arr.astype(str),
            "y_prob": y_prob,
            "y_pred": y_pred,
        }).sort_values("timestamp")
        for eid in sorted(e for e in ep_df["episode_id"].unique() if e not in ("None", "", "nan")):
            es = ep_df[ep_df["episode_id"] == eid]
            hits = np.flatnonzero(es["y_pred"].to_numpy() == 1)
            det = len(hits) > 0
            first_ts = es["timestamp"].iloc[int(hits[0])] if det else None
            per_episode_rows.append({
                "development_rank": rank,
                "feature_config": fc,
                "classifier_name": cn,
                "episode_id": eid,
                "continuity_group": es["continuity_group"].iloc[0],
                "episode_start_ts": str(es["timestamp"].iloc[0]),
                "episode_end_ts": str(es["timestamp"].iloc[-1]),
                "duration_rows": int(len(es)),
                "n_tp": int((es["y_pred"] == 1).sum()),
                "n_fn": int((es["y_pred"] == 0).sum()),
                "episode_recall": float(es["y_pred"].mean()),
                "detected": bool(det),
                "detection_latency_seconds": float((first_ts - es["timestamp"].iloc[0]).total_seconds()) if det else None,
                "max_prob_in_episode": float(es["y_prob"].max()),
                "mean_prob_in_episode": float(es["y_prob"].mean()),
            })

        results_rows.append({
            "development_rank": rank,
            "feature_config": fc,
            "classifier_name": cn,
            "source_run": entry["source_run"],
            "retained_features_count": len(prep.retained_features_),
            "frozen_tau_deploy": tau_deploy,
            "n_rows": int(len(yt_arr)),
            "n_attack_rows": int((yt_arr == 1).sum()),
            "ap_prevalence_baseline": ft_base["ap_prevalence_baseline"],
            "always_attack_f1_baseline": ft_base["always_attack_f1_baseline"],
            "accuracy": float(cm_metrics["accuracy"]),
            "balanced_accuracy": float(cm_metrics["balanced_accuracy"]),
            "attack_precision": float(cm_metrics["attack_precision"]),
            "attack_recall": float(cm_metrics["attack_recall"]),
            "attack_f1": float(cm_metrics["attack_f1"]),
            "pr_auc": float(cm_metrics["pr_auc"]),
            "roc_auc": float(cm_metrics["roc_auc"]),
            "fpr": float(cm_metrics["fpr"]),
            "fnr": float(cm_metrics["fnr"]),
            "predicted_positive_rate": float((cm["tp"] + cm["fp"]) / len(yt_arr)),
            "tn": int(cm["tn"]),
            "fp": int(cm["fp"]),
            "fn": int(cm["fn"]),
            "tp": int(cm["tp"]),
            **ep_metrics,
            **{f"diagnostic_{k}": v for k, v in retro_diag.items()},
            "inference_seconds": round(cand_elapsed, 4),
        })

        # Cross-partition summary row (Dev 5-fold CV vs Phase 2 full-dev fitted on attack_validation & final_test)
        v_full = m32d_val_df[
            (m32d_val_df["feature_config"] == fc)
            & (m32d_val_df["classifier_name"] == cn)
            & (m32d_val_df["evaluation_scope"] == "attack_validation_full")
        ].iloc[0]
        v_no22 = m32d_val_df[
            (m32d_val_df["feature_config"] == fc)
            & (m32d_val_df["classifier_name"] == cn)
            & (m32d_val_df["evaluation_scope"] == "attack_validation_ep22_excluded")
        ].iloc[0]
        cross_part_rows.append({
            "development_rank": rank,
            "feature_config": fc,
            "classifier_name": cn,
            "retained_features_count": len(prep.retained_features_),
            "frozen_tau_deploy": tau_deploy,
            "dev_5fold_cv_attack_f1": entry["development_cv_cross_fitted_f1"],
            "dev_5fold_cv_std_f1": entry["development_cv_std_f1"],
            "dev_5fold_cv_mean_ap": entry["development_cv_mean_ap"],
            "dev_5fold_cv_mean_roc_auc": entry["development_cv_mean_roc_auc"],
            "dev_pooled_oof_f1": entry["development_pooled_oof_f1"],
            "val_full_f1": float(v_full["attack_f1"]),
            "val_full_ap": float(v_full["pr_auc"]),
            "val_full_roc_auc": float(v_full["roc_auc"]),
            "val_full_ep_det_rate": float(v_full["episode_detection_rate"]),
            "val_ep22_excl_f1": float(v_no22["attack_f1"]),
            "val_ep22_excl_ap": float(v_no22["pr_auc"]),
            "val_ep22_excl_roc_auc": float(v_no22["roc_auc"]),
            "val_ep22_excl_ep_det_rate": float(v_no22["episode_detection_rate"]),
            "final_test_f1": float(cm_metrics["attack_f1"]),
            "final_test_ap": float(cm_metrics["pr_auc"]),
            "final_test_roc_auc": float(cm_metrics["roc_auc"]),
            "final_test_accuracy": float(cm_metrics["accuracy"]),
            "final_test_precision": float(cm_metrics["attack_precision"]),
            "final_test_recall": float(cm_metrics["attack_recall"]),
            "final_test_fpr": float(cm_metrics["fpr"]),
            "final_test_ep_det_rate": float(ep_metrics["episode_detection_rate"]),
            "final_test_macro_ep_recall": float(ep_metrics["macro_per_episode_recall"]),
            "final_test_event_fa_per_hour": float(ep_metrics["event_false_alarms_per_hour"]),
        })

    eval_elapsed = time.perf_counter() - t_eval

    # Full vs. Refined comparison on final_test
    results_df = pd.DataFrame(results_rows)
    res_idx = results_df.set_index(["classifier_name", "feature_config"])
    fvr_rows: list[dict[str, Any]] = []
    for cn in m33_cfg["classifiers"]:
        if (cn, "full_physical") not in res_idx.index or (cn, "refined_physical") not in res_idx.index:
            continue
        r_full = res_idx.loc[(cn, "full_physical")]
        r_ref = res_idx.loc[(cn, "refined_physical")]
        fvr_rows.append({
            "classifier_name": cn,
            "full_dev_rank": int(r_full["development_rank"]),
            "refined_dev_rank": int(r_ref["development_rank"]),
            "full_retained_features": int(r_full["retained_features_count"]),
            "refined_retained_features": int(r_ref["retained_features_count"]),
            "full_accuracy": float(r_full["accuracy"]),
            "refined_accuracy": float(r_ref["accuracy"]),
            "delta_accuracy_ref_minus_full": float(r_ref["accuracy"] - r_full["accuracy"]),
            "full_attack_f1": float(r_full["attack_f1"]),
            "refined_attack_f1": float(r_ref["attack_f1"]),
            "delta_attack_f1_ref_minus_full": float(r_ref["attack_f1"] - r_full["attack_f1"]),
            "full_ap": float(r_full["pr_auc"]),
            "refined_ap": float(r_ref["pr_auc"]),
            "delta_ap_ref_minus_full": float(r_ref["pr_auc"] - r_full["pr_auc"]),
            "full_roc_auc": float(r_full["roc_auc"]),
            "refined_roc_auc": float(r_ref["roc_auc"]),
            "delta_roc_auc_ref_minus_full": float(r_ref["roc_auc"] - r_full["roc_auc"]),
            "full_fpr": float(r_full["fpr"]),
            "refined_fpr": float(r_ref["fpr"]),
            "delta_fpr_ref_minus_full": float(r_ref["fpr"] - r_full["fpr"]),
            "full_ep_detection_rate": float(r_full["episode_detection_rate"]),
            "refined_ep_detection_rate": float(r_ref["episode_detection_rate"]),
            "full_macro_ep_recall": float(r_full["macro_per_episode_recall"]),
            "refined_macro_ep_recall": float(r_ref["macro_per_episode_recall"]),
            "full_event_fa_per_hour": float(r_full["event_false_alarms_per_hour"]),
            "refined_event_fa_per_hour": float(r_ref["event_false_alarms_per_hour"]),
        })

    results_df.to_csv(out_dir / "final_test_consolidated_results.csv", index=False)
    fvr_df = pd.DataFrame(fvr_rows)
    fvr_df.to_csv(out_dir / "final_test_full_vs_refined_comparison.csv", index=False)
    cross_part_df = pd.DataFrame(cross_part_rows)
    cross_part_df.to_csv(out_dir / "dev_vs_val_vs_final_test_comparison.csv", index=False)
    pd.DataFrame(per_episode_rows).to_csv(out_dir / "final_test_per_episode_results.csv", index=False)

    # Verify post-run immutability of canonical parquet & all 10 frozen model/preprocessor artifacts
    post_canon_sha = sha256_file(canonical_path)
    if post_canon_sha != freeze_doc["canonical_parquet_sha256"]:
        raise RuntimeError("Canonical parquet SHA-256 mutated during Milestone 3.3 evaluation!")
    for entry in freeze_doc["frozen_candidates"]:
        for role_key, hash_key in (("model_path", "model_sha256"), ("preprocessor_path", "preprocessor_sha256")):
            p_chk = Path(entry[role_key])
            if not p_chk.is_absolute():
                p_chk = _PROJECT_ROOT / p_chk
            if sha256_file(p_chk) != entry[hash_key]:
                raise RuntimeError(f"Frozen artifact mutated during evaluation: {p_chk}")

    total_elapsed = time.perf_counter() - t_start
    timings_payload = {
        "milestone": "3.3",
        "compute_device": device_name,
        "freeze_manifest_sha256": fm_sha,
        "canonical_parquet_sha256": post_canon_sha,
        "split_content_hash": freeze_doc["split_content_hash"],
        "frozen_models_mutated": False,
        "retraining_fits": 0,
        "final_test_rows": int(len(yt_arr)),
        "final_test_attack_rows": int((yt_arr == 1).sum()),
        "final_test_episodes": n_ft_episodes,
        "stage_timings_seconds": {
            "phase_0_methodology_freeze": round(freeze_elapsed, 3),
            "phase_1a_controlled_final_test_load": round(load_elapsed, 3),
            "phase_1b_single_pass_10_candidate_inference_and_metrics": round(eval_elapsed, 3),
            "total_wall_clock_seconds": round(total_elapsed, 3),
        },
    }
    (out_dir / "workload_and_timings.json").write_text(json.dumps(timings_payload, indent=2), encoding="utf-8")

    # Compact Markdown summary report (tables + concise interpretation, zero figures)
    md: list[str] = [
        "# Milestone 3.3 — Methodology Freeze & Final Clean Evaluation (`final_test`)",
        "",
        f"- **Dataset & Partition:** `swat2015_attack_v0_canonical.parquet` (`final_test` = `{len(yt_arr):,}` rows, `{int((yt_arr == 1).sum()):,}` attack rows across `{n_ft_episodes}` contiguous episodes; `AP` baseline = `{ft_base['ap_prevalence_baseline']:.4f}`, `Always-Attack F1` = `{ft_base['always_attack_f1_baseline']:.4f}`, normal hours = `{ft_baseline_row['normal_operating_hours']:.2f}` h).",
        f"- **Methodology Freeze & Access Control:** `methodology_freeze_manifest.json` (`sha256={fm_sha}`) locked all `10` configurations (models, preprocessors, retained features, hyperparameters, `tau_deploy`, and development ranking `1..10`) strictly before `load_final_test_with_freeze_guard` opened `final_test` once (`0` retraining fits, `0` threshold recalibrations, `0` frozen-artifact mutations).",
        "- **Protocol Distinction:** Development metrics below reflect 5-fold cross-fitted CV distributions, whereas `attack_validation` and `final_test` report single-pass performance of the final full-development fitted pipelines using frozen `tau_deploy`. `Retrospective Recall@FPR` values are diagnostic only.",
        f"- **Runtime & Device:** Total `{total_elapsed:.2f} s` on `{device_name}` (`freeze={freeze_elapsed:.2f}s`, `load={load_elapsed:.2f}s`, `inference+metrics={eval_elapsed:.2f}s`).",
        "",
        "## 1. Consolidated `final_test` Results (Ordered by Frozen Development Rank)",
        "| Dev Rank | Config | Classifier | Ret. Feats | `tau_deploy` | Acc | Prec / Rec | Attack F1 | AP | ROC-AUC | FPR | CM (`TN/FP/FN/TP`) | Ep. Det (`Det/Tot`) | Macro Ep. Rec | Med. Latency (s) | Point FA/h (`Event FA/h`) | Diag. Rec@1% / 5% FPR |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | :--- | :--- |",
    ]
    for r in results_rows:
        lat_s = f"{r['detection_latency_seconds_median']:.1f}" if r["detection_latency_seconds_median"] is not None else "N/A"
        md.append(
            f"| {r['development_rank']} | `{r['feature_config']}` | `{r['classifier_name']}` | `{r['retained_features_count']}` | `{r['frozen_tau_deploy']:.4f}` | "
            f"`{r['accuracy']:.4f}` | `{r['attack_precision']:.3f} / {r['attack_recall']:.3f}` | "
            f"`{r['attack_f1']:.4f}` | `{r['pr_auc']:.4f}` | `{r['roc_auc']:.4f}` | `{r['fpr']:.4f}` | "
            f"`{r['tn']}/{r['fp']}/{r['fn']}/{r['tp']}` | "
            f"`{r['episode_detection_rate']:.3f}` (`{r['n_episodes_detected']}/{r['n_episodes']}`) | "
            f"`{r['macro_per_episode_recall']:.4f}` | `{lat_s}` | "
            f"`{r['point_false_alarms_per_hour']:.2f}` (`{r['event_false_alarms_per_hour']:.2f}`) | "
            f"`{r['diagnostic_retrospective_roc_recall_at_fpr_1_0pct']:.3f} / {r['diagnostic_retrospective_roc_recall_at_fpr_5_0pct']:.3f}` |"
        )

    md.extend([
        "",
        "## 2. Full (`full_physical`) vs. Refined (`refined_physical`) Comparison on `final_test`",
        "| Classifier | Feats (`Full -> Ref`) | Acc (`Full / Ref / Delta`) | Attack F1 (`Full / Ref / Delta`) | AP (`Full / Ref / Delta`) | ROC-AUC (`Full / Ref / Delta`) | Ep. Det (`Full / Ref`) | Event FA/h (`Full / Ref`) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for fr in fvr_rows:
        md.append(
            f"| `{fr['classifier_name']}` | `{fr['full_retained_features']} -> {fr['refined_retained_features']}` | "
            f"`{fr['full_accuracy']:.4f} / {fr['refined_accuracy']:.4f} ({fr['delta_accuracy_ref_minus_full']:+.4f})` | "
            f"`{fr['full_attack_f1']:.4f} / {fr['refined_attack_f1']:.4f} ({fr['delta_attack_f1_ref_minus_full']:+.4f})` | "
            f"`{fr['full_ap']:.4f} / {fr['refined_ap']:.4f} ({fr['delta_ap_ref_minus_full']:+.4f})` | "
            f"`{fr['full_roc_auc']:.4f} / {fr['refined_roc_auc']:.4f} ({fr['delta_roc_auc_ref_minus_full']:+.4f})` | "
            f"`{fr['full_ep_detection_rate']:.3f} / {fr['refined_ep_detection_rate']:.3f}` | "
            f"`{fr['full_event_fa_per_hour']:.2f} / {fr['refined_event_fa_per_hour']:.2f}` |"
        )

    md.extend([
        "",
        "## 3. Cross-Partition Comparison: Development CV vs. `attack_validation` vs. `final_test`",
        "| Dev Rank | Config | Classifier | Dev 5-Fold CF F1 (Pooled OOF) | Val Full F1 (AP) | Val `EP_22`-Excl F1 (AP) | `final_test` F1 (AP) | `final_test` ROC-AUC | `final_test` Ep. Det |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
    ])
    for cp in cross_part_rows:
        md.append(
            f"| {cp['development_rank']} | `{cp['feature_config']}` | `{cp['classifier_name']}` | "
            f"`{cp['dev_5fold_cv_attack_f1']:.4f} ({cp['dev_pooled_oof_f1']:.4f})` | "
            f"`{cp['val_full_f1']:.4f} ({cp['val_full_ap']:.4f})` | "
            f"`{cp['val_ep22_excl_f1']:.4f} ({cp['val_ep22_excl_ap']:.4f})` | "
            f"`{cp['final_test_f1']:.4f} ({cp['final_test_ap']:.4f})` | "
            f"`{cp['final_test_roc_auc']:.4f}` | `{cp['final_test_ep_det_rate']:.3f}` |"
        )

    (out_dir / "final_clean_evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    logger.info("Milestone 3.3 completed cleanly in %.2fs -> %s", total_elapsed, out_dir)
    for h in logging.getLogger().handlers:
        try:
            h.flush()
        except Exception:
            pass

    tracked = sorted([p for p in out_dir.rglob("*") if p.is_file() and p.name != "artifact_checksums_sha256.json"])
    chk_payload = {
        "canonical_parquet_sha256": post_canon_sha,
        "split_content_hash": freeze_doc["split_content_hash"],
        "freeze_manifest_sha256": fm_sha,
        "total_output_files_verified": len(tracked),
        "files_sha256": {p.relative_to(out_dir).as_posix(): sha256_file(p) for p in tracked},
    }
    (out_dir / "artifact_checksums_sha256.json").write_text(json.dumps(chk_payload, indent=2), encoding="utf-8")

    return {
        "status": "PASS",
        "output_dir": str(out_dir),
        "freeze_manifest_sha256": fm_sha,
        "timings": timings_payload,
        "results": results_rows,
        "full_vs_refined": fvr_rows,
        "cross_partition": cross_part_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 3.3 Methodology Freeze & Final Clean Evaluation.")
    parser.add_argument("--config", default=None, help="Path to configs/milestone_3_3_swat2015.yaml")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument("--upstream-dir", default=None, help="Override Milestone 3.2D directory")
    args = parser.parse_args()

    res = run_milestone_3_3(
        config_path=args.config,
        output_dir_override=args.output_dir,
        upstream_dir_override=args.upstream_dir,
    )
    print("\n" + "=" * 72, flush=True)
    print("MILESTONE 3.3 FINAL CLEAN EVALUATION COMPLETE", flush=True)
    print("=" * 72, flush=True)
    print(f"  status                 : {res['status']}", flush=True)
    print(f"  freeze_manifest_sha256 : {res['freeze_manifest_sha256']}", flush=True)
    print(f"  wall_clock_sec         : {res['timings']['stage_timings_seconds']['total_wall_clock_seconds']}", flush=True)
    print(f"  output_dir             : {res['output_dir']}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
