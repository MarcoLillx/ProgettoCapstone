"""Milestone 3.2D — SWaT 2015 Transformer & Feature Refinement Orchestrator.

Completes the clean 10-candidate comparison on SWaT 2015 Split S1 (`full_physical`
and Pearson |r| > 0.98 `refined_physical` across LogReg, DT, RF, XGB, and
FeatureTokenTransformer):
1. Reuses the 4 Milestone 3.2C `full_51_physical` classical candidates (LogReg, DT, RF,
   XGB) strictly without retraining (`0` fits), performing fail-closed parity and
   SHA-256 verification before copying artifacts under `full_physical/`.
2. Trains the 6 new candidates (`351` nominal fits: 229 classical `refined_physical` +
   122 FeatureTokenTransformer nominal evaluations on `full_physical` and
   `refined_physical`) using M3 grids, M3 class weights, AP-based Grid Search,
   grouped early stopping + full-training refit, nested inner-CV threshold
   calibration (`tau_k`), and pooled OOF deployment threshold (`tau_deploy`).
3. Distinguishes non-nested hyperparameter selection from nested cross-fitted
   threshold calibration, and separates preprocessing time, model fitting time,
   and total wall-clock execution time.
4. Evaluates one-shot frozen `attack_validation` (full + `SWAT15_EP_22`-excluded),
   mandatory 7-check diagnostics across all 10 candidates, 25%/50%/100% learning
   curves, Transformer convergence trajectories, descriptive paired comparisons
   (no p-values on dependent chronological folds), and valid SHA-256 checksums.

Preserves all previous numerical results, frozen datasets, confidentiality rules,
and the strict `final_test` seal (no adversarial attacks or final-test evaluation).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import shutil
import sys
import tempfile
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
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from ml_extension.data.swat2015_pipeline import evaluate_swat2015_episode_and_alarm_metrics
from ml_extension.models.diagnostics import run_diagnostics_pipeline
from ml_extension.models.evaluation import (
    evaluate_candidate_phase_1,
    evaluate_candidate_phase_2,
    validate_fold_map,
)
from ml_extension.models.grid_search import run_grid_search
from ml_extension.models.learning_curves import compute_learning_curves
from ml_extension.models.loader import get_development_folds, load_and_verify_dataset
from ml_extension.models.metrics import aggregate_fold_metrics, compute_comprehensive_metrics
from ml_extension.models.milestone3_2_swat2015_benchmark import (
    _build_candidate_model_cfg,
    compute_prevalence_baselines,
    compute_retrospective_roc_recall_at_fpr,
    configure_benchmark_logging,
    load_partition_temporal_episode_metadata,
)
from ml_extension.models.persistence import save_milestone_2_artifacts
from ml_extension.models.statistical_analysis import (
    compute_descriptive_paired_differences,
    run_chronological_statistical_report,
)
from ml_extension.utils.hashing import sha256_file

logger = logging.getLogger("ml_extension.models.milestone3_2d_swat2015_benchmark")


def verify_and_reuse_m32c_candidate(
    m32c_dir: Path,
    source_fc: str,
    target_fc: str,
    classifier_name: str,
    out_dir: Path,
    expected_canon_sha256: str,
    expected_split_sha256: str,
    expected_dev_sids: np.ndarray,
    expected_val_sids: np.ndarray,
    fold_map: dict[int, list[str]],
    strategy_name: str = "swat2015_s1_chronological_grouped",
) -> dict[str, Any]:
    """Load, fail-closed verify, and reuse one completed Milestone 3.2C classical candidate."""
    wl_path = m32c_dir / "workload_and_timings.json"
    hashes_path = m32c_dir / "dataset_verification_hashes.json"
    src_cand_dir = m32c_dir / source_fc / classifier_name
    if not wl_path.exists() or not hashes_path.exists() or not src_cand_dir.exists():
        raise FileNotFoundError(
            f"Cannot reuse M3.2C candidate {source_fc}/{classifier_name}: missing directory or manifest under {m32c_dir}"
        )

    wl_data = json.loads(wl_path.read_text(encoding="utf-8"))
    if wl_data.get("canonical_parquet_sha256") != expected_canon_sha256:
        raise ValueError(
            f"M3.2C canonical hash mismatch: {wl_data.get('canonical_parquet_sha256')} != {expected_canon_sha256}"
        )
    hash_data = json.loads(hashes_path.read_text(encoding="utf-8"))
    m32c_split_hash = (
        hash_data.get("candidate_splits", {}).get(strategy_name, {}).get("split_content_hash")
        or hash_data.get("split_content_hash")
    )
    if m32c_split_hash != expected_split_sha256:
        raise ValueError(
            f"M3.2C split hash mismatch: {m32c_split_hash} != {expected_split_sha256}"
        )

    dev_src = src_cand_dir / "development"
    val_src = src_cand_dir / "attack_validation"

    df_oof = pd.read_parquet(dev_src / "oof_predictions.parquet")
    if sorted(df_oof["sample_id"].tolist()) != sorted(expected_dev_sids.tolist()):
        raise ValueError(f"M3.2C OOF sample_id parity failed for {classifier_name}")

    df_val = pd.read_parquet(val_src / "predictions.parquet")
    if sorted(df_val["sample_id"].tolist()) != sorted(expected_val_sids.tolist()):
        raise ValueError(f"M3.2C attack_validation sample_id parity failed for {classifier_name}")

    tau_deploy = float(json.loads((dev_src / "deployment_threshold.json").read_text(encoding="utf-8"))["tau_deploy"])
    cf_f1 = float(json.loads((dev_src / "cross_fitted_attack_f1.json").read_text(encoding="utf-8"))["cross_fitted_attack_f1"])
    pool_f1 = float(json.loads((dev_src / "pooled_oof_calibrated_f1.json").read_text(encoding="utf-8"))["pooled_oof_calibrated_f1"])
    agg_metrics = json.loads((dev_src / "aggregate_metrics.json").read_text(encoding="utf-8"))
    val_metrics = json.loads((val_src / "metrics.json").read_text(encoding="utf-8"))
    val_feats = json.loads((val_src / "retained_features.json").read_text(encoding="utf-8"))
    val_prep = joblib.load(val_src / "preprocessor.pkl")
    val_model = joblib.load(val_src / "model.pkl")

    fold_results: list[dict[str, Any]] = []
    copied_hashes: dict[str, str] = {}
    dst_cand_dir = out_dir / target_fc / classifier_name
    dst_dev_dir = dst_cand_dir / "development"
    dst_val_dir = dst_cand_dir / "attack_validation"

    for k in sorted(fold_map.keys()):
        f_src = dev_src / f"fold_{k}"
        if not f_src.exists():
            raise FileNotFoundError(f"Missing reused fold dir: {f_src}")
        fm = json.loads((f_src / "fold_metrics.json").read_text(encoding="utf-8"))
        tau_k = float(json.loads((f_src / "threshold.json").read_text(encoding="utf-8"))["threshold_tau_k"])
        spw = float(json.loads((f_src / "class_weights.json").read_text(encoding="utf-8"))["scale_pos_weight"])
        feats_k = json.loads((f_src / "retained_features.json").read_text(encoding="utf-8"))
        tr_sids = json.loads((f_src / "train_sample_ids.json").read_text(encoding="utf-8"))
        va_sids = json.loads((f_src / "val_sample_ids.json").read_text(encoding="utf-8"))
        prep_k = joblib.load(f_src / "preprocessor.pkl")
        model_k = joblib.load(f_src / "model.pkl")

        fold_results.append({
            "fold_id": int(k),
            "metrics": fm,
            "threshold_tau_k": tau_k,
            "scale_pos_weight": spw,
            "preprocessor": prep_k,
            "model": model_k,
            "retained_features": feats_k,
            "train_sample_ids": tr_sids,
            "val_sample_ids": va_sids,
            "transformer_history": [],
        })

    # Copy exact binary/data artifacts so reused M3.2C models are bit-identical without retraining
    if dst_cand_dir.exists():
        shutil.rmtree(dst_cand_dir)
    dst_cand_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(dev_src, dst_dev_dir)
    shutil.copytree(val_src, dst_val_dir)

    for src_file in sorted(src_cand_dir.rglob("*")):
        if src_file.is_file():
            rel = src_file.relative_to(src_cand_dir)
            dst_file = dst_cand_dir / rel
            h_src = sha256_file(src_file)
            h_dst = sha256_file(dst_file)
            if h_src != h_dst:
                raise RuntimeError(f"SHA-256 copy mismatch for reused M3.2C artifact: {rel}")
            copied_hashes[rel.as_posix()] = h_dst

    # Verify M3.2C aggregate cross_fitted_attack_f1 matches recomputed mean across folds
    recomputed_agg = aggregate_fold_metrics([r["metrics"] for r in fold_results])
    if abs(float(recomputed_agg["metrics"]["attack_f1"]["mean"]) - cf_f1) > 1e-12:
        raise ValueError(f"Recomputed cross_fitted_attack_f1 mismatch for reused {classifier_name}")

    phase_1_res = {
        "feature_config": target_fc,
        "classifier_name": classifier_name,
        "cross_fitted_attack_f1": cf_f1,
        "pooled_oof_calibrated_f1": pool_f1,
        "tau_deploy": tau_deploy,
        "aggregate_metrics": agg_metrics,
        "fold_results": fold_results,
        "oof_predictions_df": df_oof,
        "reused_from_milestone_3_2c": True,
        "timing_breakdown": {
            "preprocessing_seconds": 0.0,
            "model_fit_seconds": 0.0,
            "other_eval_and_calibration_seconds": 0.0,
            "total_seconds": 0.0,
        },
    }
    phase_2_res = {
        "feature_config": target_fc,
        "classifier_name": classifier_name,
        "attack_validation_f1": float(val_metrics["attack_f1"]),
        "attack_validation_pr_auc": float(val_metrics["pr_auc"]),
        "val_metrics": val_metrics,
        "val_predictions_df": df_val,
        "preprocessor_full": val_prep,
        "model_full": val_model,
        "retained_features_full": val_feats,
        "transformer_history": None,
        "reused_from_milestone_3_2c": True,
        "timing_breakdown": {
            "preprocessing_seconds": 0.0,
            "model_fit_seconds": 0.0,
            "other_eval_seconds": 0.0,
            "total_seconds": 0.0,
        },
    }

    return {
        "phase_1": phase_1_res,
        "phase_2": phase_2_res,
        "verified_artifact_hashes": copied_hashes,
        "n_copied_files": len(copied_hashes),
    }


def verify_all_candidate_pair_alignment(
    phase_1_results: list[dict[str, Any]],
    phase_2_results: list[dict[str, Any]],
    expected_dev_sids: np.ndarray,
    expected_val_sids: np.ndarray,
    expected_pairs: set[tuple[str, str]],
) -> None:
    """Fail-closed check that all 10 candidates share identical development & validation IDs, labels, and folds."""
    found_p1 = {(str(r["feature_config"]), str(r["classifier_name"])) for r in phase_1_results}
    found_p2 = {(str(r["feature_config"]), str(r["classifier_name"])) for r in phase_2_results}
    if found_p1 != expected_pairs or len(phase_1_results) != len(expected_pairs):
        raise ValueError(f"Phase 1 candidates {found_p1} != expected {expected_pairs}")
    if found_p2 != expected_pairs or len(phase_2_results) != len(expected_pairs):
        raise ValueError(f"Phase 2 candidates {found_p2} != expected {expected_pairs}")

    ref_oof = phase_1_results[0]["oof_predictions_df"].sort_values("sample_id").reset_index(drop=True)
    if sorted(ref_oof["sample_id"].tolist()) != sorted(expected_dev_sids.tolist()):
        raise ValueError("Development OOF sample_id set mismatch.")
    for r1 in phase_1_results[1:]:
        cand_oof = r1["oof_predictions_df"].sort_values("sample_id").reset_index(drop=True)
        if not (
            (cand_oof["sample_id"].to_numpy() == ref_oof["sample_id"].to_numpy()).all()
            and (cand_oof["y_true"].to_numpy() == ref_oof["y_true"].to_numpy()).all()
            and (cand_oof["fold_id"].to_numpy() == ref_oof["fold_id"].to_numpy()).all()
        ):
            raise ValueError(f"OOF alignment mismatch for {r1['feature_config']}/{r1['classifier_name']}")

    ref_val = phase_2_results[0]["val_predictions_df"].sort_values("sample_id").reset_index(drop=True)
    if sorted(ref_val["sample_id"].tolist()) != sorted(expected_val_sids.tolist()):
        raise ValueError("attack_validation sample_id set mismatch.")
    for r2 in phase_2_results[1:]:
        cand_val = r2["val_predictions_df"].sort_values("sample_id").reset_index(drop=True)
        if not (
            (cand_val["sample_id"].to_numpy() == ref_val["sample_id"].to_numpy()).all()
            and (cand_val["y_true"].to_numpy() == ref_val["y_true"].to_numpy()).all()
        ):
            raise ValueError(f"attack_validation alignment mismatch for {r2['feature_config']}/{r2['classifier_name']}")


def extract_and_save_transformer_histories(
    phase_1_results: list[dict[str, Any]],
    phase_2_results: list[dict[str, Any]],
    best_params_by_fc: dict[str, dict[str, dict[str, Any]]],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Persist Transformer ES + full-refit convergence histories into structured tables & JSONs."""
    hist_dir = out_dir / "transformer_training_histories"
    hist_dir.mkdir(parents=True, exist_ok=True)
    p2_map = {(r["feature_config"], r["classifier_name"]): r for r in phase_2_results}

    summary_rows: list[dict[str, Any]] = []
    epoch_rows: list[dict[str, Any]] = []

    for r1 in phase_1_results:
        if r1["classifier_name"] != "FeatureTokenTransformer":
            continue
        fc = str(r1["feature_config"])
        hp = best_params_by_fc.get(fc, {}).get("FeatureTokenTransformer", {})
        d_model = int(hp.get("d_model", 32))
        dropout = float(hp.get("dropout", 0.1))

        cand_histories: dict[str, Any] = {"feature_config": fc, "best_params": hp, "folds": {}}

        for fr in r1["fold_results"]:
            fid = int(fr["fold_id"])
            th = fr.get("transformer_history") or {}
            cand_histories["folds"][f"fold_{fid}"] = th

            sel_ep = th.get("selected_best_epoch")
            es_stop = th.get("es_stopped_epoch")
            es_hist = th.get("es_history") or []
            rf_hist = th.get("refit_history") or []

            best_val_loss = (
                min((float(e["inner_val_loss"]) for e in es_hist if "inner_val_loss" in e), default=None)
            )
            final_es_train = float(es_hist[-1]["train_loss"]) if es_hist else None
            final_refit_train = float(rf_hist[-1]["train_loss"]) if rf_hist else None

            summary_rows.append({
                "feature_config": fc,
                "stage": f"phase_1_fold_{fid}",
                "fold_id": fid,
                "d_model": d_model,
                "dropout": dropout,
                "selected_best_epoch": sel_ep,
                "es_stopped_epoch_0based": es_stop,
                "es_epochs_executed": len(es_hist),
                "refit_epochs_executed": len(rf_hist),
                "min_es_inner_val_loss": best_val_loss,
                "final_es_train_loss": final_es_train,
                "final_refit_train_loss": final_refit_train,
            })

            for rec in es_hist:
                epoch_rows.append({
                    "feature_config": fc,
                    "stage": f"phase_1_fold_{fid}",
                    "phase_type": "es_probe",
                    "epoch_1based": int(rec["epoch"]) + 1,
                    "train_loss": float(rec["train_loss"]),
                    "inner_val_loss": float(rec["inner_val_loss"]) if "inner_val_loss" in rec else None,
                })
            for rec in rf_hist:
                epoch_rows.append({
                    "feature_config": fc,
                    "stage": f"phase_1_fold_{fid}",
                    "phase_type": "full_refit",
                    "epoch_1based": int(rec["epoch"]) + 1,
                    "train_loss": float(rec["train_loss"]),
                    "inner_val_loss": None,
                })

        r2 = p2_map.get((fc, "FeatureTokenTransformer"))
        if r2 and r2.get("transformer_history"):
            th2 = r2["transformer_history"]
            cand_histories["phase_2_attack_validation"] = th2
            es_hist2 = th2.get("es_history") or []
            rf_hist2 = th2.get("refit_history") or []
            summary_rows.append({
                "feature_config": fc,
                "stage": "phase_2_full_dev_refit",
                "fold_id": None,
                "d_model": d_model,
                "dropout": dropout,
                "selected_best_epoch": th2.get("selected_best_epoch"),
                "es_stopped_epoch_0based": th2.get("es_stopped_epoch"),
                "es_epochs_executed": len(es_hist2),
                "refit_epochs_executed": len(rf_hist2),
                "min_es_inner_val_loss": min(
                    (float(e["inner_val_loss"]) for e in es_hist2 if "inner_val_loss" in e), default=None
                ),
                "final_es_train_loss": float(es_hist2[-1]["train_loss"]) if es_hist2 else None,
                "final_refit_train_loss": float(rf_hist2[-1]["train_loss"]) if rf_hist2 else None,
            })
            for rec in es_hist2:
                epoch_rows.append({
                    "feature_config": fc,
                    "stage": "phase_2_full_dev_refit",
                    "phase_type": "es_probe",
                    "epoch_1based": int(rec["epoch"]) + 1,
                    "train_loss": float(rec["train_loss"]),
                    "inner_val_loss": float(rec["inner_val_loss"]) if "inner_val_loss" in rec else None,
                })
            for rec in rf_hist2:
                epoch_rows.append({
                    "feature_config": fc,
                    "stage": "phase_2_full_dev_refit",
                    "phase_type": "full_refit",
                    "epoch_1based": int(rec["epoch"]) + 1,
                    "train_loss": float(rec["train_loss"]),
                    "inner_val_loss": None,
                })

        with open(hist_dir / f"transformer_history_{fc}.json", "w", encoding="utf-8") as f:
            json.dump(cand_histories, f, indent=2)

    df_sum = pd.DataFrame(summary_rows)
    df_ep = pd.DataFrame(epoch_rows)
    df_sum.to_csv(hist_dir / "transformer_convergence_summary.csv", index=False)
    df_ep.to_csv(hist_dir / "transformer_epoch_logs.csv", index=False)
    return df_sum, df_ep


def count_m32d_actual_fits(
    fold_map: dict[int, list[str]],
    gs_new_df: pd.DataFrame,
    phase_1_new: list[dict[str, Any]],
    phase_2_new: list[dict[str, Any]],
    lc_new_folds_df: pd.DataFrame,
    reused_count: int = 4,
) -> dict[str, int]:
    """Count exact new Milestone 3.2D nominal fits alongside internal Transformer ES sub-fits."""
    k_outer = len(fold_map)
    n_inner_per_outer = max(0, k_outer - 1)

    gs_classical = int(len(gs_new_df[gs_new_df["classifier_name"] != "FeatureTokenTransformer"]) * k_outer)
    gs_tf = int(len(gs_new_df[gs_new_df["classifier_name"] == "FeatureTokenTransformer"]) * k_outer)

    p1_cls_outer = sum(len(r["fold_results"]) for r in phase_1_new if r["classifier_name"] != "FeatureTokenTransformer")
    p1_cls_inner = p1_cls_outer * n_inner_per_outer
    p1_tf_outer = sum(len(r["fold_results"]) for r in phase_1_new if r["classifier_name"] == "FeatureTokenTransformer")
    p1_tf_inner = p1_tf_outer * n_inner_per_outer

    p2_cls = sum(1 for r in phase_2_new if r["classifier_name"] != "FeatureTokenTransformer")
    p2_tf = sum(1 for r in phase_2_new if r["classifier_name"] == "FeatureTokenTransformer")

    lc_cls = int((lc_new_folds_df["classifier_name"] != "FeatureTokenTransformer").sum())
    lc_tf = int((lc_new_folds_df["classifier_name"] == "FeatureTokenTransformer").sum())

    classical_new = gs_classical + p1_cls_outer + p1_cls_inner + p2_cls + lc_cls
    tf_new_nominal = gs_tf + p1_tf_outer + p1_tf_inner + p2_tf + lc_tf
    total_new_nominal = classical_new + tf_new_nominal

    return {
        "reused_full_physical_classical_candidates": int(reused_count),
        "reused_classical_fits_retrained": 0,
        "classical_refined_grid_search_fits": gs_classical,
        "classical_refined_phase_1_outer_fits": p1_cls_outer,
        "classical_refined_phase_1_inner_fits": p1_cls_inner,
        "classical_refined_phase_2_fits": p2_cls,
        "classical_refined_learning_curve_fits": lc_cls,
        "classical_refined_subtotal_fits": classical_new,
        "transformer_grid_search_nominal_fits": gs_tf,
        "transformer_phase_1_outer_nominal_fits": p1_tf_outer,
        "transformer_phase_1_inner_nominal_fits": p1_tf_inner,
        "transformer_phase_2_nominal_fits": p2_tf,
        "transformer_learning_curve_nominal_fits": lc_tf,
        "transformer_subtotal_nominal_fits": tf_new_nominal,
        "transformer_internal_pytorch_subfits": 2 * tf_new_nominal,
        "total_new_nominal_fits": total_new_nominal,
    }


def run_milestone_3_2d(
    config_path: str | Path | None = None,
    output_dir_override: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute Milestone 3.2D SWaT 2015 Transformer + Feature Refinement Benchmark."""
    t_total_start = time.perf_counter()

    if config_path is None:
        config_path = _PROJECT_ROOT / "configs" / "milestone_3_2d_swat2015.yaml"
    config_path = Path(config_path)
    with open(config_path, encoding="utf-8") as f:
        m_cfg = yaml.safe_load(f)

    data_cfg_path = _PROJECT_ROOT / m_cfg["data_config_path"]
    with open(data_cfg_path, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    out_dir = Path(output_dir_override) if output_dir_override else (_PROJECT_ROOT / m_cfg["output"]["base_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / ("milestone3_2d_dryrun.log" if dry_run else "milestone3_2d_benchmark.log")
    configure_benchmark_logging(log_path)

    device_name = "cpu"
    try:
        import torch
        device_name = f"cuda ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "cpu"
    except Exception:
        pass

    logger.info("Starting Milestone 3.2D — SWaT 2015 Transformer & Feature Refinement (dry_run=%s, device=%s)",
                dry_run, device_name)
    logger.info("Benchmark config: %s | Data config: %s", config_path, data_cfg_path)
    logger.info("Output directory: %s", out_dir)

    # ── Stage 0: Canonical Hash Verification, Data Load & Fail-Closed M3.2C Reuse Check ──
    t0 = time.perf_counter()
    canonical_parquet_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    pre_canon_sha256 = sha256_file(str(canonical_parquet_path))

    pre_cfg = m_cfg["pre_training_verification"]
    report_path = _PROJECT_ROOT / pre_cfg["require_report_json"]
    if not dry_run:
        if not report_path.exists():
            raise FileNotFoundError(f"Pre-training verification report missing: {report_path}")
        rep_data = json.loads(report_path.read_text(encoding="utf-8"))
        if rep_data.get("status") != "PASS":
            raise RuntimeError(f"Pre-training report status != PASS: {rep_data.get('status')}")
        if pre_canon_sha256 != pre_cfg["expected_canonical_byte_hash"]:
            raise ValueError(f"Canonical byte hash mismatch: {pre_canon_sha256}")

    manifest_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / "selected_split_manifest.json"
    with open(manifest_path, encoding="utf-8") as f:
        manifest_hashes = json.load(f)
    strategy = str(m_cfg["strategy"])
    split_hash = manifest_hashes["candidate_splits"][strategy]["split_content_hash"]
    if not dry_run and split_hash != pre_cfg["expected_split_content_hash"]:
        raise ValueError(f"Split content hash mismatch: {split_hash}")

    X_dev, y_dev, _, cg_dev, sid_dev = load_and_verify_dataset(
        data_cfg, m_cfg, strategy=strategy, allowed_partitions=m_cfg["allowed_partitions"]["phase_1"]
    )
    fold_map = get_development_folds(data_cfg, strategy=strategy, k=m_cfg["cv"]["requested_k"])
    validate_fold_map(fold_map, cg_dev, y_dev)

    X_both, y_both, part_both, cg_both, sid_both = load_and_verify_dataset(
        data_cfg, m_cfg, strategy=strategy, allowed_partitions=m_cfg["allowed_partitions"]["phase_2"]
    )
    mask_dev_p2 = part_both == "development"
    mask_val_p2 = part_both == "attack_validation"
    X_dev_p2 = X_both[mask_dev_p2].reset_index(drop=True)
    y_dev_p2 = y_both[mask_dev_p2].reset_index(drop=True)
    cg_dev_p2 = cg_both[mask_dev_p2].reset_index(drop=True)
    X_val_p2 = X_both[mask_val_p2].reset_index(drop=True)
    y_val_p2 = y_both[mask_val_p2].reset_index(drop=True)
    cg_val_p2 = cg_both[mask_val_p2].reset_index(drop=True)
    sid_val_p2 = sid_both[mask_val_p2].reset_index(drop=True)

    reuse_cfg = m_cfg.get("reuse_milestone_3_2c", {})
    reused_clfs = list(reuse_cfg.get("reused_classifiers", ["LogReg", "DT", "RF", "XGB"]))
    m32c_dir = _PROJECT_ROOT / reuse_cfg.get("classical_benchmark_dir", "outputs/milestone_3_2/classical_benchmark")
    can_reuse_m32c = (not dry_run) and bool(reuse_cfg)

    m_run_cfg = copy.deepcopy(m_cfg)
    if dry_run:
        logger.info("Dry run mode: stratified head-per-(cg, y) subsetting + trimmed grids & epochs")
        df_idx = pd.DataFrame({"idx": range(len(X_dev)), "cg": cg_dev, "y": y_dev})
        keep_idx = df_idx.groupby(["cg", "y"])["idx"].head(120).to_list()
        X_dev = X_dev.iloc[keep_idx].reset_index(drop=True)
        y_dev = y_dev.iloc[keep_idx].reset_index(drop=True)
        cg_dev = cg_dev.iloc[keep_idx].reset_index(drop=True)
        sid_dev = sid_dev.iloc[keep_idx].reset_index(drop=True)

        df_p2d = pd.DataFrame({"idx": range(len(X_dev_p2)), "cg": cg_dev_p2, "y": y_dev_p2})
        kd2 = df_p2d.groupby(["cg", "y"])["idx"].head(120).to_list()
        X_dev_p2 = X_dev_p2.iloc[kd2].reset_index(drop=True)
        y_dev_p2 = y_dev_p2.iloc[kd2].reset_index(drop=True)
        cg_dev_p2 = cg_dev_p2.iloc[kd2].reset_index(drop=True)

        df_p2v = pd.DataFrame({"idx": range(len(X_val_p2)), "cg": cg_val_p2, "y": y_val_p2})
        kv2 = df_p2v.groupby(["cg", "y"])["idx"].head(120).to_list()
        X_val_p2 = X_val_p2.iloc[kv2].reset_index(drop=True)
        y_val_p2 = y_val_p2.iloc[kv2].reset_index(drop=True)
        cg_val_p2 = cg_val_p2.iloc[kv2].reset_index(drop=True)
        sid_val_p2 = sid_val_p2.iloc[kv2].reset_index(drop=True)

        m_run_cfg["classifiers"]["FeatureTokenTransformer"]["max_epochs"] = 2
        m_run_cfg["classifiers"]["FeatureTokenTransformer"]["patience"] = 1
        m_run_cfg["grid_search"]["param_grids"] = {
            "LogReg": {"C": [1.0]},
            "DT": {"max_depth": [5]},
            "RF": {"n_estimators": [10], "max_depth": [5]},
            "XGB": {"n_estimators": [10], "max_depth": [3]},
            "FeatureTokenTransformer": {"d_model": [16], "dropout": [0.1]},
        }
        m_run_cfg["learning_curves"]["transformer_max_epochs"] = 2
        m_run_cfg["learning_curves"]["transformer_patience"] = 1

    reused_records: dict[str, dict[str, Any]] = {}
    reused_hashes_report: dict[str, Any] = {}
    reused_m32c_gs_df = pd.DataFrame()
    reused_m32c_best_params: dict[str, dict[str, Any]] = {}
    if can_reuse_m32c:
        logger.info("Verifying and reusing 4 Milestone 3.2C classical full_physical candidates from %s", m32c_dir)
        for cn in reused_clfs:
            rec = verify_and_reuse_m32c_candidate(
                m32c_dir=m32c_dir,
                source_fc=str(reuse_cfg.get("source_feature_config", "full_51_physical")),
                target_fc="full_physical",
                classifier_name=cn,
                out_dir=out_dir,
                expected_canon_sha256=pre_canon_sha256,
                expected_split_sha256=split_hash,
                expected_dev_sids=sid_dev.to_numpy(),
                expected_val_sids=sid_val_p2.to_numpy(),
                fold_map=fold_map,
                strategy_name=strategy,
            )
            reused_records[cn] = rec
            reused_hashes_report[cn] = {
                "n_verified_files": rec["n_copied_files"],
                "sha256_manifest": rec["verified_artifact_hashes"],
            }
        src_gs = pd.read_csv(m32c_dir / "grid_search" / "grid_search_results.csv")
        src_gs["feature_config"] = "full_physical"
        src_gs["reused_from_m3_2c"] = True
        reused_m32c_gs_df = src_gs
        src_bp = json.loads((m32c_dir / "grid_search" / "best_hyperparameters.json").read_text(encoding="utf-8"))["best_params"]
        reused_m32c_best_params = dict(src_bp.get(str(reuse_cfg.get("source_feature_config", "full_51_physical")), {}))
        with open(out_dir / "reused_m32c_verification.json", "w", encoding="utf-8") as f:
            json.dump({
                "source_dir": str(m32c_dir),
                "reused_classifiers": reused_clfs,
                "canonical_parquet_sha256": pre_canon_sha256,
                "split_content_hash": split_hash,
                "retrained_fits": 0,
                "candidates": reused_hashes_report,
            }, f, indent=2)

    load_elapsed = time.perf_counter() - t0
    logger.info("Stage 0 completed in %.2fs", load_elapsed)

    # ── Stage 1: Grouped 5-Fold Grid Search (New Candidates Only) ──
    logger.info("══ Stage 1/4: Grouped 5-Fold Grid Search (new M3.2D candidates only) ══")
    t_gs = time.perf_counter()

    # 1a. refined_physical across all 5 architectures (or all 5 on both if dry_run)
    cfg_gs_ref = copy.deepcopy(m_run_cfg)
    cfg_gs_ref["feature_configs"] = ["refined_physical"] if can_reuse_m32c else ["full_physical", "refined_physical"]
    gs_ref = run_grid_search(cfg_gs_ref, X_dev, y_dev, cg_dev, fold_map, output_dir=None)

    gs_frames = [gs_ref["results_df"].assign(reused_from_m3_2c=False)]
    best_params_by_fc: dict[str, dict[str, dict[str, Any]]] = copy.deepcopy(gs_ref["best_params"])
    gs_prep_sec = float(gs_ref["timing_breakdown"]["preprocessing_seconds"])
    gs_fit_sec = float(gs_ref["timing_breakdown"]["model_fit_seconds"])
    gs_inf_sec = float(gs_ref["timing_breakdown"]["inference_and_eval_seconds"])

    if can_reuse_m32c:
        cfg_gs_full_tf = copy.deepcopy(m_run_cfg)
        cfg_gs_full_tf["feature_configs"] = ["full_physical"]
        cfg_gs_full_tf["active_classifiers"] = ["FeatureTokenTransformer"]
        cfg_gs_full_tf["enable_transformer"] = True
        gs_full_tf = run_grid_search(cfg_gs_full_tf, X_dev, y_dev, cg_dev, fold_map, output_dir=None)

        gs_frames.extend([
            reused_m32c_gs_df,
            gs_full_tf["results_df"].assign(reused_from_m3_2c=False),
        ])
        best_params_by_fc["full_physical"] = {
            **reused_m32c_best_params,
            "FeatureTokenTransformer": gs_full_tf["best_params"]["full_physical"]["FeatureTokenTransformer"],
        }
        gs_prep_sec += float(gs_full_tf["timing_breakdown"]["preprocessing_seconds"])
        gs_fit_sec += float(gs_full_tf["timing_breakdown"]["model_fit_seconds"])
        gs_inf_sec += float(gs_full_tf["timing_breakdown"]["inference_and_eval_seconds"])

    gs_elapsed = time.perf_counter() - t_gs
    gs_merged_df = pd.concat(gs_frames, ignore_index=True)
    gs_new_only_df = gs_merged_df[~gs_merged_df["reused_from_m3_2c"]].copy()

    gs_dir = out_dir / "grid_search"
    gs_dir.mkdir(parents=True, exist_ok=True)
    gs_merged_df.to_csv(gs_dir / "grid_search_results.csv", index=False)
    with open(gs_dir / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump({
            "selection_metric": "mean_cv_pr_auc (AP)",
            "tie_break_metric": "pooled_oof_calibrated_f1",
            "tuning_scope_note": (
                "Hyperparameters were tuned once across the 5 grouped development folds (non-nested hyperparameter "
                "selection), distinct from nested inner-CV threshold calibration in Phase 1 and frozen attack_validation in Phase 2."
            ),
            "best_params": best_params_by_fc,
        }, f, indent=2)
    logger.info("Grid Search completed in %.2fs (prep=%.2fs, model_fit=%.2fs)", gs_elapsed, gs_prep_sec, gs_fit_sec)

    # ── Stage 2a & 2b: Phase 1 Nested Threshold Calibration + Phase 2 Attack Validation ──
    logger.info("══ Stage 2/4: Phase 1 & Phase 2 Evaluation (6 new candidates + 4 verified M3.2C classical) ══")
    all_classifiers = list(m_run_cfg["active_classifiers"]) + (
        ["FeatureTokenTransformer"] if m_run_cfg.get("enable_transformer", False) else []
    )
    all_feature_configs = list(m_run_cfg["feature_configs"])
    refit_tf = bool(m_run_cfg.get("refit_transformer_on_full_train", True))

    phase_1_all: list[dict[str, Any]] = []
    phase_2_all: list[dict[str, Any]] = []
    phase_1_new: list[dict[str, Any]] = []
    phase_2_new: list[dict[str, Any]] = []

    t_p1 = time.perf_counter()
    p1_prep_sec = 0.0
    p1_fit_sec = 0.0
    for fc in all_feature_configs:
        for cn in all_classifiers:
            if can_reuse_m32c and fc == "full_physical" and cn in reused_records:
                phase_1_all.append(reused_records[cn]["phase_1"])
                continue
            cand_cfg = _build_candidate_model_cfg(m_run_cfg, fc, cn, best_params_by_fc)
            r1 = evaluate_candidate_phase_1(
                data_cfg, cand_cfg, fc, cn, X_dev, y_dev, cg_dev, sid_dev, fold_map,
                refit_transformer_on_full_train=refit_tf,
            )
            r1["reused_from_milestone_3_2c"] = False
            tb1 = r1.get("timing_breakdown", {})
            p1_prep_sec += float(tb1.get("preprocessing_seconds", 0.0))
            p1_fit_sec += float(tb1.get("model_fit_seconds", 0.0))
            phase_1_new.append(r1)
            phase_1_all.append(r1)
    p1_elapsed = time.perf_counter() - t_p1

    t_p2 = time.perf_counter()
    p2_prep_sec = 0.0
    p2_fit_sec = 0.0
    p1_map = {(r["feature_config"], r["classifier_name"]): r for r in phase_1_all}
    for fc in all_feature_configs:
        for cn in all_classifiers:
            if can_reuse_m32c and fc == "full_physical" and cn in reused_records:
                phase_2_all.append(reused_records[cn]["phase_2"])
                continue
            r1 = p1_map[(fc, cn)]
            cand_cfg = _build_candidate_model_cfg(m_run_cfg, fc, cn, best_params_by_fc)
            r2 = evaluate_candidate_phase_2(
                data_cfg, cand_cfg, fc, cn, r1["tau_deploy"],
                X_dev_p2, y_dev_p2, X_val_p2, y_val_p2, sid_val_p2, cg_val_p2,
                continuity_group_dev=cg_dev_p2,
                refit_transformer_on_full_train=refit_tf,
            )
            r2["reused_from_milestone_3_2c"] = False
            tb2 = r2.get("timing_breakdown", {})
            p2_prep_sec += float(tb2.get("preprocessing_seconds", 0.0))
            p2_fit_sec += float(tb2.get("model_fit_seconds", 0.0))
            phase_2_new.append(r2)
            phase_2_all.append(r2)
    p2_elapsed = time.perf_counter() - t_p2

    expected_pairs = {(fc, cn) for fc in all_feature_configs for cn in all_classifiers}
    verify_all_candidate_pair_alignment(
        phase_1_all, phase_2_all, sid_dev.to_numpy(), sid_val_p2.to_numpy(), expected_pairs
    )

    p2_lookup_all = {(r["feature_config"], r["classifier_name"]): r for r in phase_2_all}

    # Persist run_config, merged 10-candidate leaderboard, and newly trained candidate dirs cleanly
    # (for dry_run, all 10 are saved directly; for real run, only new 6 need saving while 4 reused were copied bit-identically)
    if can_reuse_m32c:
        # Temporarily write leaderboard + metadata + new candidates cleanly
        save_milestone_2_artifacts(
            output_dir=out_dir,
            data_cfg=data_cfg,
            model_cfg=m_run_cfg,
            phase_1_results=phase_1_new,
            phase_2_results=phase_2_new,
            manifest_hashes=manifest_hashes,
            run_diagnostics=False,
        )
        # Replace leaderboard.csv with complete 10-candidate leaderboard (save_milestone_2_artifacts received only phase_1_new)
        lb_rows = []
        for r1 in phase_1_all:
            k = (r1["feature_config"], r1["classifier_name"])
            r2 = p2_lookup_all[k]
            lb_rows.append({
                "feature_config": k[0],
                "classifier_name": k[1],
                "cross_fitted_attack_f1": r1["cross_fitted_attack_f1"],
                "pooled_oof_calibrated_f1": r1["pooled_oof_calibrated_f1"],
                "tau_deploy": r1["tau_deploy"],
                "attack_validation_f1": r2["attack_validation_f1"],
                "attack_validation_pr_auc": r2["attack_validation_pr_auc"],
            })
        pd.DataFrame(lb_rows).sort_values("cross_fitted_attack_f1", ascending=False).to_csv(
            out_dir / "leaderboard.csv", index=False
        )
    else:
        save_milestone_2_artifacts(
            output_dir=out_dir,
            data_cfg=data_cfg,
            model_cfg=m_run_cfg,
            phase_1_results=phase_1_all,
            phase_2_results=phase_2_all,
            manifest_hashes=manifest_hashes,
            run_diagnostics=False,
        )

    rc_path = out_dir / "run_config.json"
    if rc_path.exists():
        rc = json.loads(rc_path.read_text(encoding="utf-8"))
        rc["milestone"] = "3.2D"
        rc["best_hyperparameters"] = best_params_by_fc
        rc["reused_milestone_3_2c_candidates"] = reused_clfs if can_reuse_m32c else []
        rc["tuning_vs_calibration_note"] = (
            "Hyperparameters were tuned once across the 5 grouped development folds (non-nested hyperparameter selection), "
            "whereas decision thresholds tau_k were calibrated strictly via inner cross-fitting (nested threshold calibration). "
            "Independent evaluation is performed one-shot on attack_validation while final_test stays sealed."
        )
        rc_path.write_text(json.dumps(rc, indent=2), encoding="utf-8")

    # ── Stage 3a: Mandatory 7 Sanity Checks across ALL 10 Candidates (no plots) ──
    logger.info("══ Stage 3a/4: Mandatory 7 Sanity Checks across 10 Candidates (generate_plots=False) ══")
    t_diag = time.perf_counter()
    if not dry_run:
        run_diagnostics_pipeline(
            out_dir,
            canonical_parquet_path=canonical_parquet_path,
            data_yaml_path=data_cfg_path,
            generate_plots=bool(m_run_cfg.get("generate_plots", False)),
            include_adversarial_schema=False,
        )
    diag_elapsed = time.perf_counter() - t_diag

    # ── Stage 3b: Grouped Learning Curves (25% / 50% / 100%, New Candidates Only + Reuse Merge) ──
    logger.info("══ Stage 3b/4: Learning Curves [25%, 50%, 100%] (zero plots) ══")
    t_lc = time.perf_counter()
    lc_dir = out_dir / "learning_curves"
    lc_dir.mkdir(parents=True, exist_ok=True)
    lc_prep_sec = 0.0
    lc_fit_sec = 0.0

    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_p = Path(tmp_root)
        cfg_lc_ref = copy.deepcopy(m_run_cfg)
        cfg_lc_ref["feature_configs"] = ["refined_physical"] if can_reuse_m32c else ["full_physical", "refined_physical"]
        compute_learning_curves(
            model_cfg=cfg_lc_ref,
            X_dev=X_dev,
            y_dev=y_dev,
            cg_dev=cg_dev,
            fold_map=fold_map,
            best_params_by_fc=best_params_by_fc,
            output_dir=tmp_p / "ref",
            generate_plots=False,
        )
        folds_parts = [pd.read_csv(tmp_p / "ref" / "learning_curves" / "learning_curves_per_fold.csv")]
        sum_parts = [pd.read_csv(tmp_p / "ref" / "learning_curves" / "learning_curves_summary.csv")]
        bv_parts = [pd.read_csv(tmp_p / "ref" / "learning_curves" / "bias_variance_interpretation.csv")]
        t_ref_lc = json.loads((tmp_p / "ref" / "learning_curves" / "learning_curves_timings.json").read_text(encoding="utf-8"))
        lc_prep_sec += float(t_ref_lc["preprocessing_seconds"])
        lc_fit_sec += float(t_ref_lc["model_fit_seconds"])

        if can_reuse_m32c:
            cfg_lc_full_tf = copy.deepcopy(m_run_cfg)
            cfg_lc_full_tf["feature_configs"] = ["full_physical"]
            cfg_lc_full_tf["active_classifiers"] = ["FeatureTokenTransformer"]
            cfg_lc_full_tf["enable_transformer"] = True
            compute_learning_curves(
                model_cfg=cfg_lc_full_tf,
                X_dev=X_dev,
                y_dev=y_dev,
                cg_dev=cg_dev,
                fold_map=fold_map,
                best_params_by_fc=best_params_by_fc,
                output_dir=tmp_p / "full_tf",
                generate_plots=False,
            )
            folds_parts.append(pd.read_csv(tmp_p / "full_tf" / "learning_curves" / "learning_curves_per_fold.csv"))
            sum_parts.append(pd.read_csv(tmp_p / "full_tf" / "learning_curves" / "learning_curves_summary.csv"))
            bv_parts.append(pd.read_csv(tmp_p / "full_tf" / "learning_curves" / "bias_variance_interpretation.csv"))
            t_ftf_lc = json.loads((tmp_p / "full_tf" / "learning_curves" / "learning_curves_timings.json").read_text(encoding="utf-8"))
            lc_prep_sec += float(t_ftf_lc["preprocessing_seconds"])
            lc_fit_sec += float(t_ftf_lc["model_fit_seconds"])

            lc_new_only_folds = pd.concat(folds_parts, ignore_index=True)

            # Append reused M3.2C classical learning curves verbatim (feature_config -> full_physical)
            for fname, target_list in (
                ("learning_curves_per_fold.csv", folds_parts),
                ("learning_curves_summary.csv", sum_parts),
                ("bias_variance_interpretation.csv", bv_parts),
            ):
                df_src = pd.read_csv(m32c_dir / "learning_curves" / fname)
                df_src["feature_config"] = "full_physical"
                target_list.append(df_src)
        else:
            lc_new_only_folds = folds_parts[0].copy()

    df_lc_folds_all = pd.concat(folds_parts, ignore_index=True).sort_values(
        ["feature_config", "classifier_name", "fold_id", "fraction"]
    )
    df_lc_sum_all = pd.concat(sum_parts, ignore_index=True).sort_values(
        ["feature_config", "classifier_name", "fraction"]
    )
    df_lc_bv_all = pd.concat(bv_parts, ignore_index=True).sort_values(["feature_config", "classifier_name"])

    df_lc_folds_all.to_csv(lc_dir / "learning_curves_per_fold.csv", index=False)
    df_lc_sum_all.to_csv(lc_dir / "learning_curves_summary.csv", index=False)
    df_lc_bv_all.to_csv(lc_dir / "bias_variance_interpretation.csv", index=False)

    lc_elapsed = time.perf_counter() - t_lc
    with open(lc_dir / "learning_curves_timings.json", "w", encoding="utf-8") as f:
        json.dump({
            "preprocessing_seconds": round(lc_prep_sec, 4),
            "model_fit_seconds": round(lc_fit_sec, 4),
            "other_eval_seconds": round(max(0.0, lc_elapsed - lc_prep_sec - lc_fit_sec), 4),
            "total_seconds": round(lc_elapsed, 4),
        }, f, indent=2)
    logger.info("Learning Curves completed in %.2fs (prep=%.2fs, model_fit=%.2fs)", lc_elapsed, lc_prep_sec, lc_fit_sec)

    # ── Stage 4: Statistical Comparisons, Transformer Convergence, Full-vs-Refined & Checksums ──
    logger.info("══ Stage 4/4: Statistical Audit, Full-vs-Refined Comparison, Episode Metrics & Checksums ══")
    t_stat = time.perf_counter()

    stat_res = run_chronological_statistical_report(
        phase_1_all,
        output_dir=out_dir,
        phase_2_results=phase_2_all,
        strategy_label=strategy,
    )

    df_tf_conv, _ = extract_and_save_transformer_histories(
        phase_1_all, phase_2_all, best_params_by_fc, out_dir
    )

    allowed_meta_sids = set(sid_dev.tolist()) | set(sid_val_p2.tolist())
    meta_idx_df = load_partition_temporal_episode_metadata(canonical_parquet_path, allowed_meta_sids)
    seed = int(m_run_cfg.get("seed", 42))
    fpr_budgets = tuple(float(b) for b in m_run_cfg["evaluation"]["retrospective_fpr_budgets"])
    excl_ep = str(m_run_cfg["evaluation"]["validation_ep22_excluded_id"])

    # Partition & fold prevalence baselines
    baseline_rows: list[dict[str, Any]] = []
    ref_oof = phase_1_all[0]["oof_predictions_df"]
    for fid in sorted(fold_map.keys()):
        fg = ref_oof[ref_oof["fold_id"] == fid]
        fg_meta = meta_idx_df.loc[fg["sample_id"].to_numpy()]
        b = compute_prevalence_baselines(fg["y_true"].to_numpy(), seed=seed + int(fid))
        baseline_rows.append({
            "scope": f"development_fold_{fid}",
            "continuity_groups": "; ".join(fold_map[fid]),
            **b,
            "normal_operating_hours": round(b["n_normal_rows"] / 3600.0, 6),
            "n_episodes": int(fg_meta.loc[fg["y_true"].to_numpy() == 1, "attack_episode_id"].nunique()),
        })
    dev_meta = meta_idx_df.loc[ref_oof["sample_id"].to_numpy()]
    b_dev = compute_prevalence_baselines(ref_oof["y_true"].to_numpy(), seed=seed)
    baseline_rows.append({
        "scope": "development_pooled",
        "continuity_groups": "; ".join(sorted(cg_dev.unique().tolist())),
        **b_dev,
        "normal_operating_hours": round(b_dev["n_normal_rows"] / 3600.0, 6),
        "n_episodes": int(dev_meta.loc[ref_oof["y_true"].to_numpy() == 1, "attack_episode_id"].nunique()),
    })
    ref_val = phase_2_all[0]["val_predictions_df"]
    val_meta = meta_idx_df.loc[ref_val["sample_id"].to_numpy()]
    b_val = compute_prevalence_baselines(ref_val["y_true"].to_numpy(), seed=seed + 100)
    baseline_rows.append({
        "scope": "attack_validation_full",
        "continuity_groups": "; ".join(sorted(cg_val_p2.unique().tolist())),
        **b_val,
        "normal_operating_hours": round(b_val["n_normal_rows"] / 3600.0, 6),
        "n_episodes": int(val_meta.loc[ref_val["y_true"].to_numpy() == 1, "attack_episode_id"].nunique()),
    })
    ep22_keep_mask = (val_meta["attack_episode_id"] != excl_ep).to_numpy()
    val_no_ep22_y = ref_val.loc[ep22_keep_mask, "y_true"].to_numpy()
    val_no_ep22_meta = val_meta.iloc[ep22_keep_mask]
    b_val_no22 = compute_prevalence_baselines(val_no_ep22_y, seed=seed + 101)
    baseline_rows.append({
        "scope": "attack_validation_ep22_excluded",
        "continuity_groups": "; ".join(sorted(cg_val_p2.unique().tolist())),
        **b_val_no22,
        "normal_operating_hours": round(b_val_no22["n_normal_rows"] / 3600.0, 6),
        "n_episodes": int(val_no_ep22_meta.loc[val_no_ep22_y == 1, "attack_episode_id"].nunique()),
    })
    baselines_df = pd.DataFrame(baseline_rows)
    baselines_df.to_csv(out_dir / "fold_and_partition_baselines.csv", index=False)

    # Detailed fold metrics, 10-candidate consolidated leaderboard, validation metrics, and per-episode details
    per_fold_rows: list[dict[str, Any]] = []
    dev_summary_rows: list[dict[str, Any]] = []
    val_summary_rows: list[dict[str, Any]] = []
    per_episode_rows: list[dict[str, Any]] = []

    ordered_p1 = sorted(phase_1_all, key=lambda r: float(r["cross_fitted_attack_f1"]), reverse=True)
    extra_diff_frames: list[pd.DataFrame] = []
    macro_ep_by_fc: dict[str, dict[str, list[float]]] = {}
    roc_by_fc: dict[str, dict[str, list[float]]] = {}

    for rank_idx, r1 in enumerate(ordered_p1, 1):
        fc = str(r1["feature_config"])
        cn = str(r1["classifier_name"])
        oof_df = r1["oof_predictions_df"]
        fold_map_res = {int(fr["fold_id"]): fr for fr in r1["fold_results"]}

        cand_ep_recs: list[float] = []
        cand_edr: list[float] = []
        cand_rocs: list[float] = []
        cand_pt_fa: list[float] = []
        cand_ev_fa: list[float] = []
        dropped_corr_union: set[str] = set()

        for fid in sorted(fold_map_res.keys()):
            fr = fold_map_res[fid]
            fm = fr["metrics"]
            prep = fr["preprocessor"]
            dropped_corr = list(getattr(prep, "dropped_correlated_cols_", []))
            dropped_corr_union.update(dropped_corr)

            fg = oof_df[oof_df["fold_id"] == fid]
            fg_meta = meta_idx_df.loc[fg["sample_id"].to_numpy()]
            yt_f = fg["y_true"].to_numpy(dtype=int)
            yp_f = fg["y_prob"].to_numpy(dtype=float)
            yhat_f = fg["y_pred"].to_numpy(dtype=int)

            fb = compute_prevalence_baselines(yt_f, seed=seed + fid)
            retro_f = compute_retrospective_roc_recall_at_fpr(yt_f, yp_f, budgets=fpr_budgets)
            ep_f = evaluate_swat2015_episode_and_alarm_metrics(
                y_true=yt_f,
                y_pred=yhat_f,
                episode_ids=fg_meta["attack_episode_id"].to_numpy(),
                timestamps=fg_meta["normalized_timestamp"].to_numpy(),
                continuity_groups=fg["continuity_group"].to_numpy(),
            )
            cand_ep_recs.append(float(ep_f["macro_per_episode_recall"]))
            cand_edr.append(float(ep_f["episode_detection_rate"]))
            cand_rocs.append(float(fm["roc_auc"]))
            cand_pt_fa.append(float(ep_f["point_false_alarms_per_hour"]))
            cand_ev_fa.append(float(ep_f["event_false_alarms_per_hour"]))

            # Per-episode rows in development
            ep_sub = pd.DataFrame({
                "timestamp": pd.to_datetime(fg_meta["normalized_timestamp"].to_numpy()),
                "episode_id": fg_meta["attack_episode_id"].astype(str).to_numpy(),
                "continuity_group": fg["continuity_group"].astype(str).to_numpy(),
                "y_prob": yp_f,
                "y_pred": yhat_f,
            }).sort_values("timestamp")
            for eid in sorted(e for e in ep_sub["episode_id"].unique() if e not in ("None", "", "nan")):
                es = ep_sub[ep_sub["episode_id"] == eid]
                hits = np.flatnonzero(es["y_pred"].to_numpy() == 1)
                det = len(hits) > 0
                first_ts = es["timestamp"].iloc[int(hits[0])] if det else None
                per_episode_rows.append({
                    "feature_config": fc,
                    "classifier_name": cn,
                    "partition": "development",
                    "fold_id": fid,
                    "episode_id": eid,
                    "continuity_group": es["continuity_group"].iloc[0],
                    "duration_rows": int(len(es)),
                    "n_tp": int((es["y_pred"] == 1).sum()),
                    "episode_recall": float(es["y_pred"].mean()),
                    "detected": bool(det),
                    "detection_latency_seconds": float((first_ts - es["timestamp"].iloc[0]).total_seconds()) if det else None,
                    "max_prob_in_episode": float(es["y_prob"].max()),
                })

            cm = fm["confusion_matrix"]
            per_fold_rows.append({
                "feature_config": fc,
                "classifier_name": cn,
                "source_run": "reused_m3_2c" if r1.get("reused_from_milestone_3_2c") else "new_m3_2d",
                "fold_id": fid,
                "continuity_groups": "; ".join(fold_map[fid]),
                "n_train_rows": int(fm["n_train_rows"]),
                "n_val_rows": int(fm["n_val_rows"]),
                "n_val_attack_rows": fb["n_attack_rows"],
                "retained_features_count": int(fm["retained_features_count"]),
                "dropped_correlated_count": len(dropped_corr),
                "dropped_correlated_cols": "; ".join(dropped_corr),
                "deployable_threshold_tau_k": float(fr["threshold_tau_k"]),
                "ap_prevalence_baseline": fb["ap_prevalence_baseline"],
                "always_attack_f1_baseline": fb["always_attack_f1_baseline"],
                "attack_f1": float(fm["attack_f1"]),
                "pr_auc": float(fm["pr_auc"]),
                "roc_auc": float(fm["roc_auc"]),
                "attack_precision": float(fm["attack_precision"]),
                "attack_recall": float(fm["attack_recall"]),
                "fpr": float(fm["fpr"]),
                "predicted_positive_rate": float((cm["tp"] + cm["fp"]) / fm["n_val_rows"]),
                **ep_f,
                **retro_f,
            })

        macro_ep_by_fc.setdefault(fc, {})[cn] = cand_ep_recs
        roc_by_fc.setdefault(fc, {})[cn] = cand_rocs

        oof_meta = meta_idx_df.loc[oof_df["sample_id"].to_numpy()]
        yt_pool = oof_df["y_true"].to_numpy(dtype=int)
        yp_pool = oof_df["y_prob"].to_numpy(dtype=float)
        yhat_cf_pool = oof_df["y_pred"].to_numpy(dtype=int)
        ep_pool_cf = evaluate_swat2015_episode_and_alarm_metrics(
            y_true=yt_pool,
            y_pred=yhat_cf_pool,
            episode_ids=oof_meta["attack_episode_id"].to_numpy(),
            timestamps=oof_meta["normalized_timestamp"].to_numpy(),
            continuity_groups=oof_df["continuity_group"].to_numpy(),
        )
        retro_pool = compute_retrospective_roc_recall_at_fpr(yt_pool, yp_pool, budgets=fpr_budgets)
        agg_m = r1["aggregate_metrics"]["metrics"]
        ret_counts = [int(fr["metrics"]["retained_features_count"]) for fr in r1["fold_results"]]

        r2 = p2_lookup_all[(fc, cn)]
        df_val_p = r2["val_predictions_df"]
        v_meta = meta_idx_df.loc[df_val_p["sample_id"].to_numpy()]

        # Also extract per-episode rows on attack_validation
        ep_val_sub = pd.DataFrame({
            "timestamp": pd.to_datetime(v_meta["normalized_timestamp"].to_numpy()),
            "episode_id": v_meta["attack_episode_id"].astype(str).to_numpy(),
            "continuity_group": df_val_p["continuity_group"].astype(str).to_numpy(),
            "y_prob": df_val_p["y_prob"].to_numpy(dtype=float),
            "y_pred": df_val_p["y_pred"].to_numpy(dtype=int),
        }).sort_values("timestamp")
        for eid in sorted(e for e in ep_val_sub["episode_id"].unique() if e not in ("None", "", "nan")):
            es = ep_val_sub[ep_val_sub["episode_id"] == eid]
            hits = np.flatnonzero(es["y_pred"].to_numpy() == 1)
            det = len(hits) > 0
            first_ts = es["timestamp"].iloc[int(hits[0])] if det else None
            per_episode_rows.append({
                "feature_config": fc,
                "classifier_name": cn,
                "partition": "attack_validation",
                "fold_id": None,
                "episode_id": eid,
                "continuity_group": es["continuity_group"].iloc[0],
                "duration_rows": int(len(es)),
                "n_tp": int((es["y_pred"] == 1).sum()),
                "episode_recall": float(es["y_pred"].mean()),
                "detected": bool(det),
                "detection_latency_seconds": float((first_ts - es["timestamp"].iloc[0]).total_seconds()) if det else None,
                "max_prob_in_episode": float(es["y_prob"].max()),
            })

        val_scope_lookup: dict[str, dict[str, Any]] = {}
        for scope_name, scope_mask in (
            ("attack_validation_full", np.ones(len(df_val_p), dtype=bool)),
            ("attack_validation_ep22_excluded", (v_meta["attack_episode_id"] != excl_ep).to_numpy()),
        ):
            sub_v = df_val_p.iloc[scope_mask]
            sub_meta = v_meta.iloc[scope_mask]
            yt_v = sub_v["y_true"].to_numpy(dtype=int)
            yp_v = sub_v["y_prob"].to_numpy(dtype=float)
            yhat_v = sub_v["y_pred"].to_numpy(dtype=int)

            vb = compute_prevalence_baselines(yt_v, seed=seed + 100)
            vm = compute_comprehensive_metrics(yt_v, yhat_v, yp_v)
            vep = evaluate_swat2015_episode_and_alarm_metrics(
                y_true=yt_v,
                y_pred=yhat_v,
                episode_ids=sub_meta["attack_episode_id"].to_numpy(),
                timestamps=sub_meta["normalized_timestamp"].to_numpy(),
                continuity_groups=sub_v["continuity_group"].to_numpy(),
            )
            vretro = compute_retrospective_roc_recall_at_fpr(yt_v, yp_v, budgets=fpr_budgets)
            cm_v = vm["confusion_matrix"]
            vrow = {
                "rank_by_dev_cross_fitted_attack_f1": rank_idx,
                "feature_config": fc,
                "classifier_name": cn,
                "source_run": "reused_m3_2c" if r2.get("reused_from_milestone_3_2c") else "new_m3_2d",
                "evaluation_scope": scope_name,
                "frozen_tau_deploy": float(r1["tau_deploy"]),
                "phase2_retained_features_count": int(len(r2["retained_features_full"])),
                "n_rows": vb["n_rows"],
                "n_attack_rows": vb["n_attack_rows"],
                "ap_prevalence_baseline": vb["ap_prevalence_baseline"],
                "always_attack_f1_baseline": vb["always_attack_f1_baseline"],
                "attack_f1": float(vm["attack_f1"]),
                "pr_auc": float(vm["pr_auc"]),
                "roc_auc": float(vm["roc_auc"]),
                "attack_precision": float(vm["attack_precision"]),
                "attack_recall": float(vm["attack_recall"]),
                "fpr": float(vm["fpr"]),
                "predicted_positive_rate": float((cm_v["tp"] + cm_v["fp"]) / vb["n_rows"]),
                **vep,
                **vretro,
            }
            val_summary_rows.append(vrow)
            val_scope_lookup[scope_name] = vrow

        tb_p1 = r1.get("timing_breakdown", {})
        tb_p2 = r2.get("timing_breakdown", {})
        gs_cfg_rows = gs_merged_df[
            (gs_merged_df["feature_config"] == fc)
            & (gs_merged_df["classifier_name"] == cn)
            & (gs_merged_df["is_best"] == True)
        ]
        gs_mean_fit_s = float(gs_cfg_rows["mean_fit_seconds"].iloc[0]) if len(gs_cfg_rows) else None

        vf = val_scope_lookup["attack_validation_full"]
        vn = val_scope_lookup["attack_validation_ep22_excluded"]

        dev_summary_rows.append({
            "rank_by_cross_fitted_attack_f1": rank_idx,
            "feature_config": fc,
            "classifier_name": cn,
            "source_run": "reused_m3_2c" if r1.get("reused_from_milestone_3_2c") else "new_m3_2d",
            "best_params_json": json.dumps(
                {k: best_params_by_fc[fc][cn][k] for k in m_run_cfg["grid_search"]["param_grids"][cn].keys()}
            ),
            "retained_features_mean": float(np.mean(ret_counts)),
            "retained_features_min": int(np.min(ret_counts)),
            "retained_features_max": int(np.max(ret_counts)),
            "phase2_retained_features_count": int(len(r2["retained_features_full"])),
            "dropped_correlated_union": "; ".join(sorted(dropped_corr_union)),
            "cross_fitted_attack_f1": float(r1["cross_fitted_attack_f1"]),
            "std_fold_attack_f1": float(agg_m["attack_f1"]["std"]),
            "pooled_oof_calibrated_f1": float(r1["pooled_oof_calibrated_f1"]),
            "frozen_tau_deploy": float(r1["tau_deploy"]),
            "mean_fold_pr_auc": float(agg_m["pr_auc"]["mean"]),
            "std_fold_pr_auc": float(agg_m["pr_auc"]["std"]),
            "pooled_oof_pr_auc": float(average_precision_score(yt_pool, yp_pool)),
            "mean_fold_roc_auc": float(agg_m["roc_auc"]["mean"]),
            "std_fold_roc_auc": float(agg_m["roc_auc"]["std"]),
            "mean_fold_precision": float(agg_m["attack_precision"]["mean"]),
            "mean_fold_recall": float(agg_m["attack_recall"]["mean"]),
            "mean_fold_fpr": float(agg_m["fpr"]["mean"]),
            "mean_fold_macro_episode_recall": float(np.mean(cand_ep_recs)),
            "mean_fold_episode_detection_rate": float(np.mean(cand_edr)),
            "pooled_cf_macro_episode_recall": ep_pool_cf["macro_per_episode_recall"],
            "pooled_cf_episode_detection_rate": ep_pool_cf["episode_detection_rate"],
            "pooled_cf_point_fa_per_hour": ep_pool_cf["point_false_alarms_per_hour"],
            "pooled_cf_event_fa_per_hour": ep_pool_cf["event_false_alarms_per_hour"],
            "attack_validation_full_f1": vf["attack_f1"],
            "attack_validation_full_ap": vf["pr_auc"],
            "attack_validation_ep22_excl_f1": vn["attack_f1"],
            "attack_validation_ep22_excl_ap": vn["pr_auc"],
            "gs_mean_fold_fit_seconds": gs_mean_fit_s,
            "p1_model_fit_seconds": float(tb_p1.get("model_fit_seconds", 0.0)),
            "p1_preprocessing_seconds": float(tb_p1.get("preprocessing_seconds", 0.0)),
            "p2_model_fit_seconds": float(tb_p2.get("model_fit_seconds", 0.0)),
            **retro_pool,
        })

    for fc_k in sorted(roc_by_fc.keys()):
        d_roc = compute_descriptive_paired_differences(roc_by_fc[fc_k], metric_name="roc_auc")
        d_roc.insert(0, "feature_config", fc_k)
        d_ep = compute_descriptive_paired_differences(macro_ep_by_fc[fc_k], metric_name="macro_per_episode_recall")
        d_ep.insert(0, "feature_config", fc_k)
        extra_diff_frames.extend([d_roc, d_ep])

    pd.DataFrame(per_fold_rows).to_csv(out_dir / "per_fold_detailed_metrics.csv", index=False)
    dev_summary_df = pd.DataFrame(dev_summary_rows)
    dev_summary_df.to_csv(out_dir / "consolidated_leaderboard_10_candidates.csv", index=False)
    val_summary_df = pd.DataFrame(val_summary_rows)
    val_summary_df.to_csv(out_dir / "attack_validation_detailed_summary.csv", index=False)
    pd.DataFrame(per_episode_rows).to_csv(out_dir / "per_episode_detection_results.csv", index=False)
    if extra_diff_frames:
        pd.concat(extra_diff_frames, ignore_index=True).to_csv(
            out_dir / "statistical_analysis" / "episode_and_roc_paired_differences.csv", index=False
        )

    # Full vs Refined comparison table across all 5 architectures
    full_vs_ref_rows: list[dict[str, Any]] = []
    dev_idx = dev_summary_df.set_index(["classifier_name", "feature_config"])
    for cn in all_classifiers:
        if (cn, "full_physical") not in dev_idx.index or (cn, "refined_physical") not in dev_idx.index:
            continue
        rf_full = dev_idx.loc[(cn, "full_physical")]
        rf_ref = dev_idx.loc[(cn, "refined_physical")]
        # If LogReg/DT/RF/XGB full_physical was reused from M3.2C, read its original Phase1/2 fit time from M3.2C GS/LC if needed
        full_vs_ref_rows.append({
            "classifier_name": cn,
            "full_retained_features_mean": float(rf_full["retained_features_mean"]),
            "refined_retained_features_mean": float(rf_ref["retained_features_mean"]),
            "features_dropped_mean": float(rf_full["retained_features_mean"] - rf_ref["retained_features_mean"]),
            "refined_dropped_correlated_union": str(rf_ref["dropped_correlated_union"]),
            "full_cf_attack_f1": float(rf_full["cross_fitted_attack_f1"]),
            "refined_cf_attack_f1": float(rf_ref["cross_fitted_attack_f1"]),
            "delta_cf_attack_f1_refined_minus_full": float(rf_ref["cross_fitted_attack_f1"] - rf_full["cross_fitted_attack_f1"]),
            "full_mean_ap": float(rf_full["mean_fold_pr_auc"]),
            "refined_mean_ap": float(rf_ref["mean_fold_pr_auc"]),
            "delta_mean_ap_refined_minus_full": float(rf_ref["mean_fold_pr_auc"] - rf_full["mean_fold_pr_auc"]),
            "full_mean_roc_auc": float(rf_full["mean_fold_roc_auc"]),
            "refined_mean_roc_auc": float(rf_ref["mean_fold_roc_auc"]),
            "full_val_full_f1": float(rf_full["attack_validation_full_f1"]),
            "refined_val_full_f1": float(rf_ref["attack_validation_full_f1"]),
            "delta_val_full_f1": float(rf_ref["attack_validation_full_f1"] - rf_full["attack_validation_full_f1"]),
            "full_val_ep22_excl_f1": float(rf_full["attack_validation_ep22_excl_f1"]),
            "refined_val_ep22_excl_f1": float(rf_ref["attack_validation_ep22_excl_f1"]),
            "full_gs_mean_fit_seconds": rf_full["gs_mean_fold_fit_seconds"],
            "refined_gs_mean_fit_seconds": rf_ref["gs_mean_fold_fit_seconds"],
            "refined_p1_model_fit_seconds": float(rf_ref["p1_model_fit_seconds"]),
            "refined_p1_preprocessing_seconds": float(rf_ref["p1_preprocessing_seconds"]),
        })
    full_vs_ref_df = pd.DataFrame(full_vs_ref_rows)
    full_vs_ref_df.to_csv(out_dir / "full_vs_refined_comparison.csv", index=False)

    # Verify canonical parquet SHA-256 unchanged
    post_canon_sha256 = sha256_file(str(canonical_parquet_path))
    if post_canon_sha256 != pre_canon_sha256:
        raise RuntimeError(f"Canonical parquet SHA-256 changed during run: {post_canon_sha256} != {pre_canon_sha256}")

    fit_counts = count_m32d_actual_fits(
        fold_map=fold_map,
        gs_new_df=gs_new_only_df,
        phase_1_new=phase_1_new,
        phase_2_new=phase_2_new,
        lc_new_folds_df=lc_new_only_folds,
        reused_count=len(reused_records) if can_reuse_m32c else 0,
    )
    expected_wl = m_run_cfg.get("expected_workload", {})
    if not dry_run and expected_wl.get("total_new_nominal_fits") is not None:
        if fit_counts["total_new_nominal_fits"] != int(expected_wl["total_new_nominal_fits"]):
            raise RuntimeError(
                f"Actual new nominal fits {fit_counts['total_new_nominal_fits']} != expected {expected_wl['total_new_nominal_fits']}"
            )

    stat_elapsed = time.perf_counter() - t_stat
    total_elapsed = time.perf_counter() - t_total_start

    total_prep_sec = gs_prep_sec + p1_prep_sec + p2_prep_sec + lc_prep_sec
    total_fit_sec = gs_fit_sec + p1_fit_sec + p2_fit_sec + lc_fit_sec

    workload_payload = {
        "milestone": "3.2D",
        "dry_run": bool(dry_run),
        "compute_device": device_name,
        "canonical_parquet_sha256_unchanged": True,
        "canonical_parquet_sha256": post_canon_sha256,
        "split_content_hash": split_hash,
        "final_test_seal_preserved": True,
        "expected_nominal_workload": expected_wl,
        "actual_estimator_fits": fit_counts,
        "time_separation_seconds": {
            "total_preprocessing_seconds": round(total_prep_sec, 2),
            "total_model_fit_seconds": round(total_fit_sec, 2),
            "other_overhead_eval_io_diagnostics_seconds": round(max(0.0, total_elapsed - total_prep_sec - total_fit_sec), 2),
            "total_wall_clock_seconds": round(total_elapsed, 2),
        },
        "stage_timings_seconds": {
            "stage_0_load_verify_and_reuse": round(load_elapsed, 2),
            "stage_1_grid_search": {
                "total": round(gs_elapsed, 2),
                "preprocessing": round(gs_prep_sec, 2),
                "model_fit": round(gs_fit_sec, 2),
            },
            "stage_2a_phase_1_nested_cv": {
                "total": round(p1_elapsed, 2),
                "preprocessing": round(p1_prep_sec, 2),
                "model_fit": round(p1_fit_sec, 2),
            },
            "stage_2b_phase_2_attack_validation": {
                "total": round(p2_elapsed, 2),
                "preprocessing": round(p2_prep_sec, 2),
                "model_fit": round(p2_fit_sec, 2),
            },
            "stage_3a_diagnostics_7_checks": round(diag_elapsed, 2),
            "stage_3b_learning_curves": {
                "total": round(lc_elapsed, 2),
                "preprocessing": round(lc_prep_sec, 2),
                "model_fit": round(lc_fit_sec, 2),
            },
            "stage_4_stats_and_reporting": round(stat_elapsed, 2),
            "total_wall_clock_seconds": round(total_elapsed, 2),
        },
    }
    with open(out_dir / "workload_and_timings.json", "w", encoding="utf-8") as f:
        json.dump(workload_payload, f, indent=2)

    # Compact Markdown Summary Report (clear tables, zero figures)
    md: list[str] = [
        "# Milestone 3.2D — SWaT 2015 Transformer & Feature Refinement Summary",
        "",
        f"- **Dataset & Split:** `swat2015_attack_v0_canonical.parquet` (`449,919` rows x `51` physical features, Split `S1` / `swat2015_s1_chronological_grouped`: `development` = `223,200`, `attack_validation` = `86,319`, sealed `final_test` = `140,400` untouched)",
        "- **Preprocessing Order & Correlation Rule:** Per-fold median imputation -> zero-variance removal (`44` active features on `full_physical`) -> `StandardScaler` -> for `refined_physical` only, fold-local Pearson `|r| > 0.98` greedy deterministic pruning + `StandardScaler` refit.",
        "- **Tuning vs. Calibration Scope:** Hyperparameters were tuned once across the 5 grouped `development` folds via AP-maximizing Grid Search (non-nested hyperparameter selection), whereas decision thresholds (`tau_k`) were calibrated strictly via inner cross-fitting inside each outer fold (nested threshold calibration) and pooled OOF probabilities (`tau_deploy`).",
        f"- **Workload & Device:** `{fit_counts['total_new_nominal_fits']}` new nominal fits (`classical_refined={fit_counts['classical_refined_subtotal_fits']}`, `transformer_nominal={fit_counts['transformer_subtotal_nominal_fits']}` / `{fit_counts['transformer_internal_pytorch_subfits']}` internal PyTorch fits) + `4` verified reused M3.2C classical candidates (`0` M3.2D retrained fits; original M3.2C benchmark required `513.88 s` across `229` classical fits) on `{device_name}`.",
        "- **Reuse Timing & Scope Distinction:** For `reused_m3_2c` candidates, M3.2D Phase 1/2 fitting time is `0.00 s` (reuse verification only), while `GS Mean Fit` reports original M3.2C fitting time alongside M3.2D `refined_physical` fits. Table 1 (`development`) reports 5-fold cross-fitted CV performance (plus `Mean Fold Macro Ep. Rec` across `k=5` days vs. `Pooled CF Macro Ep. Rec` across all `21` episodes in CSV), distinct from final full-development fitted models evaluated on `attack_validation`.",
        f"- **Wall-Clock Breakdown:** Total `{total_elapsed:.2f} s` = Preprocessing `{total_prep_sec:.2f} s` + Model Fitting `{total_fit_sec:.2f} s` + Evaluation/IO/Diagnostics `{max(0.0, total_elapsed - total_prep_sec - total_fit_sec):.2f} s` (`canonical SHA-256` verified unchanged).",
        "",
        "## 1. Consolidated 10-Candidate Development Leaderboard (5-Fold Cross-Fitted CV)",
        "| Rank | Config | Classifier | Source | Ret. Feats | Best Params | CF Attack F1 (mean±std) | Pooled OOF F1 (`tau_deploy`) | Mean AP | Mean ROC-AUC | Mean Fold Macro Ep. Rec (Pooled 21-Ep) | Pooled Event FA/h |",
        "| ---: | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dr in dev_summary_df.to_dict(orient="records"):
        md.append(
            f"| {dr['rank_by_cross_fitted_attack_f1']} | `{dr['feature_config']}` | `{dr['classifier_name']}` | `{dr['source_run']}` | "
            f"`{dr['retained_features_min']}..{dr['retained_features_max']}` | `{dr['best_params_json']}` | "
            f"`{dr['cross_fitted_attack_f1']:.4f} ± {dr['std_fold_attack_f1']:.4f}` | "
            f"`{dr['pooled_oof_calibrated_f1']:.4f}` (`{dr['frozen_tau_deploy']:.4f}`) | "
            f"`{dr['mean_fold_pr_auc']:.4f}` | `{dr['mean_fold_roc_auc']:.4f}` | "
            f"`{dr['mean_fold_macro_episode_recall']:.4f}` (`{dr['pooled_cf_macro_episode_recall']:.4f}`) | `{dr['pooled_cf_event_fa_per_hour']:.2f}` |"
        )

    md.extend([
        "",
        "## 2. Full (`full_physical`) vs. Refined (`refined_physical`, Pearson `|r| > 0.98`) Comparison",
        "Note: `DT` shows unchanged thresholded metrics at `tau_deploy = 0.5943`, rather than identical underlying continuous predictions (`attack_validation` AP differs slightly: `0.9148` vs `0.9158` full; `0.0288` vs `0.0286` `EP_22`-excluded). Also note `GS Mean Fit` contrasts original M3.2C classical fit times with M3.2D `refined_physical` fit times.",
        "",
        "| Classifier | Ret. Feats (Full -> Ref) | Dev CF F1 (Full / Ref / Delta) | Mean AP (Full / Ref / Delta) | Val Full F1 (Full / Ref / Delta) | GS Mean Fit (Orig/Full vs M3.2D/Ref, s) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for fr_row in full_vs_ref_rows:
        f_gs = f"{fr_row['full_gs_mean_fit_seconds']:.2f}" if fr_row["full_gs_mean_fit_seconds"] is not None else "N/A"
        r_gs = f"{fr_row['refined_gs_mean_fit_seconds']:.2f}" if fr_row["refined_gs_mean_fit_seconds"] is not None else "N/A"
        md.append(
            f"| `{fr_row['classifier_name']}` | `{fr_row['full_retained_features_mean']:.0f} -> {fr_row['refined_retained_features_mean']:.1f}` | "
            f"`{fr_row['full_cf_attack_f1']:.4f} / {fr_row['refined_cf_attack_f1']:.4f} ({fr_row['delta_cf_attack_f1_refined_minus_full']:+.4f})` | "
            f"`{fr_row['full_mean_ap']:.4f} / {fr_row['refined_mean_ap']:.4f} ({fr_row['delta_mean_ap_refined_minus_full']:+.4f})` | "
            f"`{fr_row['full_val_full_f1']:.4f} / {fr_row['refined_val_full_f1']:.4f} ({fr_row['delta_val_full_f1']:+.4f})` | "
            f"`{f_gs} / {r_gs}` |"
        )

    md.extend([
        "",
        "## 3. One-Shot Frozen `attack_validation` Results (Full & `EP_22`-Excluded)",
        "| Scope | Config | Classifier | `tau_deploy` | Attack F1 | AP | ROC-AUC | Prec / Rec | FPR | Ep. Det (`Det/Tot`) | Med. Latency (s) | Point FA/h (`Event FA/h`) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- | ---: | :--- |",
    ])
    for vr in val_summary_df.to_dict(orient="records"):
        lat = vr["detection_latency_seconds_median"]
        lat_s = f"{lat:.1f}" if pd.notna(lat) else "N/A"
        md.append(
            f"| `{vr['evaluation_scope']}` | `{vr['feature_config']}` | `{vr['classifier_name']}` | `{vr['frozen_tau_deploy']:.4f}` | "
            f"`{vr['attack_f1']:.4f}` | `{vr['pr_auc']:.4f}` | `{vr['roc_auc']:.4f}` | "
            f"`{vr['attack_precision']:.3f} / {vr['attack_recall']:.3f}` | `{vr['fpr']:.4f}` | "
            f"`{vr['episode_detection_rate']:.3f}` (`{vr['n_episodes_detected']}/{vr['n_episodes']}`) | "
            f"`{lat_s}` | `{vr['point_false_alarms_per_hour']:.2f}` (`{vr['event_false_alarms_per_hour']:.2f}`) |"
        )

    md.extend([
        "",
        "## 4. Learning Curves (`25% / 50% / 100%`) Generalization Gaps",
        "| Config | Classifier | Descriptive Gap Pattern | Train AP (25% / 50% / 100%) | Val AP (25% / 50% / 100%) | Norm-Lift Gap @100% | Val Norm-Lift Gain (25%->100%) |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
    ])
    for _, bv in df_lc_bv_all.iterrows():
        fc_l, cn_l = bv["feature_config"], bv["classifier_name"]
        sub_lc = df_lc_sum_all[(df_lc_sum_all["feature_config"] == fc_l) & (df_lc_sum_all["classifier_name"] == cn_l)].sort_values("fraction")
        tr_vals = " / ".join(f"{v:.4f}" for v in sub_lc["train_pr_auc_mean"].tolist())
        va_vals = " / ".join(f"{v:.4f}" for v in sub_lc["val_pr_auc_mean"].tolist())
        md.append(
            f"| `{fc_l}` | `{cn_l}` | `{bv['heuristic_bias_variance_regime']}` | `{tr_vals}` | `{va_vals}` | "
            f"`{bv['norm_lift_gap_at_100pct']:+.4f}` | `{bv['val_norm_lift_gain_min_to_max']:+.4f}` |"
        )

    md.extend([
        "",
        "## 5. Transformer Convergence Summary (Fixed 6-Epoch / Patience-2 Budget)",
        "| Config | Stage | Params (`d_model`, `dropout`) | Best Epoch | ES Stopped (0-based) | Min Inner Val Loss | Final ES Train Loss | Final Refit Train Loss |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tr_row in df_tf_conv.to_dict(orient="records"):
        mval = f"{tr_row['min_es_inner_val_loss']:.4f}" if pd.notna(tr_row["min_es_inner_val_loss"]) else "N/A"
        f_es = f"{tr_row['final_es_train_loss']:.4f}" if pd.notna(tr_row["final_es_train_loss"]) else "N/A"
        f_rf = f"{tr_row['final_refit_train_loss']:.4f}" if pd.notna(tr_row["final_refit_train_loss"]) else "N/A"
        md.append(
            f"| `{tr_row['feature_config']}` | `{tr_row['stage']}` | `d={tr_row['d_model']}, do={tr_row['dropout']}` | "
            f"`{tr_row['selected_best_epoch']}` | `{tr_row['es_stopped_epoch_0based']}` | `{mval}` | `{f_es}` | `{f_rf}` |"
        )

    (out_dir / "benchmark_summary_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    logger.info("Milestone 3.2D completed cleanly in %.2fs -> %s", total_elapsed, out_dir)
    for h in logging.getLogger().handlers:
        try:
            h.flush()
        except Exception:
            pass

    # Compute & record verified SHA-256 checksums across all generated output artifacts after final log flush
    tracked_files = sorted([
        p for p in out_dir.rglob("*")
        if p.is_file() and p.name != "artifact_checksums_sha256.json"
    ])
    checksum_map = {p.relative_to(out_dir).as_posix(): sha256_file(p) for p in tracked_files}
    checksum_payload = {
        "canonical_parquet_sha256": post_canon_sha256,
        "split_content_hash": split_hash,
        "total_output_files_verified": len(checksum_map),
        "files_sha256": checksum_map,
    }
    with open(out_dir / "artifact_checksums_sha256.json", "w", encoding="utf-8") as f:
        json.dump(checksum_payload, f, indent=2)

    return {
        "status": "PASS",
        "output_dir": str(out_dir),
        "workload": workload_payload,
        "dev_leaderboard": dev_summary_rows,
        "full_vs_refined": full_vs_ref_rows,
        "val_summary": val_summary_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 3.2D SWaT 2015 Transformer & Feature Refinement.")
    parser.add_argument("--config", default=None, help="Path to configs/milestone_3_2d_swat2015.yaml")
    parser.add_argument("--output-dir", default=None, help="Override output directory path")
    parser.add_argument("--dry-run", action="store_true", help="Fast end-to-end verification on subset")
    args = parser.parse_args()

    res = run_milestone_3_2d(
        config_path=args.config,
        output_dir_override=args.output_dir,
        dry_run=args.dry_run,
    )
    print("\n" + "=" * 72, flush=True)
    print("MILESTONE 3.2D SWAT 2015 BENCHMARK COMPLETE", flush=True)
    print("=" * 72, flush=True)
    print(f"  status            : {res['status']}", flush=True)
    print(f"  new_nominal_fits  : {res['workload']['actual_estimator_fits']['total_new_nominal_fits']}", flush=True)
    print(f"  wall_clock_sec    : {res['workload']['time_separation_seconds']['total_wall_clock_seconds']}", flush=True)
    print(f"  output_dir        : {res['output_dir']}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
