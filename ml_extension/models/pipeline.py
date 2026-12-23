"""CLI entrypoint for Milestone 2 leakage-safe baseline modeling and calibration.

Usage:
    python -m ml_extension.models.pipeline [--dry-run] [--output-dir PATH]
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

from ml_extension.models.evaluation import evaluate_candidate_phase_1, evaluate_candidate_phase_2
from ml_extension.models.loader import get_development_folds, load_and_verify_dataset
from ml_extension.models.persistence import save_milestone_2_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ml_extension.models.pipeline")

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent


def main():
    parser = argparse.ArgumentParser(description="Milestone 2 Baseline Modeling & Calibration")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run synthetic / single-fold dry run for fast pipeline verification")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Custom output directory path")
    parser.add_argument("--protocol", type=str, default="chronological_grouped_v2",
                        help="Evaluation protocol: chronological_grouped_v2 or legacy_random_split")
    parser.add_argument("--legacy-mode", type=str, default="canonical_downsampled_legacy",
                        choices=["canonical_downsampled_legacy", "legacy_original_csv"],
                        help="Legacy evaluation mode when protocol is legacy_random_split")
    parser.add_argument("--run-diagnostics", type=str, default=None,
                        help="Run diagnostic suite directly on existing run directory path")
    args = parser.parse_args()

    logger.info("Initializing Milestone 2 Pipeline (dry_run=%s, protocol=%s)", args.dry_run, args.protocol)

    with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(_PROJECT_ROOT / "configs" / "model.yaml", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    if args.run_diagnostics:
        from ml_extension.models.diagnostics import run_diagnostics_pipeline
        run_dir = Path(args.run_diagnostics)
        diag_dir = run_diagnostics_pipeline(run_dir)
        logger.info("Diagnostics execution completed on %s -> %s", run_dir, diag_dir)
        return

    if args.protocol in ("legacy_random_split", "legacy_random_stratified_60_20_20"):
        from ml_extension.models.legacy_protocol import run_legacy_comparable_benchmark
        if args.output_dir:
            out_p = Path(args.output_dir)
        else:
            timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_p = _PROJECT_ROOT / model_cfg["output"]["base_dir"] / f"legacy_run_{timestamp_str}"
        leg_dir = run_legacy_comparable_benchmark(data_cfg, model_cfg, out_p, mode=args.legacy_mode)
        logger.info("Legacy-comparable benchmark successfully finished! Outputs written to %s", leg_dir)
        return

    # Load manifest hashes for persistence summary
    manifest_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / "selected_split_manifest.json"
    with open(manifest_path, encoding="utf-8") as f:
        manifest_hashes = json.load(f)

    # ══════════════════════════════════════════════════════════════════════════
    # Phase 1 — development CV and model selection:
    # allowed_partitions = ("development",)
    # Do not load attack_validation during Phase 1.
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("── Executing Phase 1: Development CV & Cross-Fitted Threshold Selection ──")
    p1_partitions = model_cfg.get("allowed_partitions", {}).get("phase_1", ["development"])
    X_dev, y_dev, partition_dev, cg_dev, sample_id_dev = load_and_verify_dataset(
        data_cfg, model_cfg, strategy=model_cfg.get("strategy", "chronological_grouped_v2"),
        allowed_partitions=p1_partitions
    )

    requested_k = model_cfg.get("cv", {}).get("requested_k", "auto")
    fold_map = get_development_folds(data_cfg, strategy=model_cfg["strategy"], k=requested_k)
    logger.info("Loaded grouped k-fold mapping with %d folds (requested_k=%s)", len(fold_map), requested_k)

    feature_configs = model_cfg.get("feature_configs", ["full_physical", "refined_physical"])
    active_classifiers = list(model_cfg.get("active_classifiers", ["LogReg", "DT", "RF", "XGB"]))
    if model_cfg.get("enable_transformer", False) and "FeatureTokenTransformer" not in active_classifiers:
        active_classifiers.append("FeatureTokenTransformer")
    classifiers = [c for c in active_classifiers if c in model_cfg.get("classifiers", {})]

    if args.dry_run:
        logger.info("Dry run requested: trimming to 1 feature config, 1 classifier (LogReg), stratified across continuity groups and labels")
        feature_configs = [feature_configs[0]] if feature_configs else ["full_physical"]
        classifiers = ["LogReg"]
        # Stratified sample across all development continuity groups AND class labels (up to 100 per class per cg)
        df_dev_idx = pd.DataFrame({"idx": range(len(X_dev)), "cg": cg_dev, "y": y_dev})
        keep_idx_dev = df_dev_idx.groupby(["cg", "y"])["idx"].head(100).to_list()
        X_dev = X_dev.iloc[keep_idx_dev].reset_index(drop=True)
        y_dev = y_dev.iloc[keep_idx_dev].reset_index(drop=True)
        cg_dev = cg_dev.iloc[keep_idx_dev].reset_index(drop=True)
        sample_id_dev = sample_id_dev.iloc[keep_idx_dev].reset_index(drop=True)

    phase_1_results = []
    for fc in feature_configs:
        for cn in classifiers:
            res1 = evaluate_candidate_phase_1(
                data_cfg, model_cfg, fc, cn, X_dev, y_dev, cg_dev, sample_id_dev, fold_map
            )
            phase_1_results.append(res1)

    # [C8] Rank leaderboard solely by cross_fitted_attack_f1 across all candidates.
    # Freeze the leaderboard and thresholds before Phase 2 begins.
    logger.info("Phase 1 complete. Leaderboard ranked strictly by cross_fitted_attack_f1 across %d candidates.",
                len(phase_1_results))

    # ══════════════════════════════════════════════════════════════════════════
    # Phase 2 — frozen attack-validation evaluation:
    # allowed_partitions = ("development", "attack_validation")
    # All 10 candidates, preprocessing rules, threshold logic and leaderboard
    # ranking must be frozen before Phase 2 begins.
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("── Executing Phase 2: Frozen Attack-Validation Evaluation ──")
    p2_partitions = model_cfg.get("allowed_partitions", {}).get("phase_2", ["development", "attack_validation"])
    X_both, y_both, partition_both, cg_both, sample_id_both = load_and_verify_dataset(
        data_cfg, model_cfg, strategy=model_cfg["strategy"],
        allowed_partitions=p2_partitions
    )

    mask_dev_p2 = partition_both == "development"
    mask_val_p2 = partition_both == "attack_validation"

    X_dev_p2 = X_both[mask_dev_p2].reset_index(drop=True)
    y_dev_p2 = y_both[mask_dev_p2].reset_index(drop=True)

    X_val_p2 = X_both[mask_val_p2].reset_index(drop=True)
    y_val_p2 = y_both[mask_val_p2].reset_index(drop=True)
    sample_id_val_p2 = sample_id_both[mask_val_p2].reset_index(drop=True)
    cg_val_p2 = cg_both[mask_val_p2].reset_index(drop=True)

    if args.dry_run:
        df_p2_idx = pd.DataFrame({"idx": range(len(X_dev_p2)), "cg": cg_both[mask_dev_p2].reset_index(drop=True), "y": y_dev_p2})
        keep_dev_p2 = df_p2_idx.groupby(["cg", "y"])["idx"].head(100).to_list()
        X_dev_p2 = X_dev_p2.iloc[keep_dev_p2].reset_index(drop=True)
        y_dev_p2 = y_dev_p2.iloc[keep_dev_p2].reset_index(drop=True)

        df_val_idx = pd.DataFrame({"idx": range(len(X_val_p2)), "cg": cg_val_p2, "y": y_val_p2})
        keep_val_p2 = df_val_idx.groupby(["cg", "y"])["idx"].head(100).to_list()
        X_val_p2 = X_val_p2.iloc[keep_val_p2].reset_index(drop=True)
        y_val_p2 = y_val_p2.iloc[keep_val_p2].reset_index(drop=True)
        sample_id_val_p2 = sample_id_val_p2.iloc[keep_val_p2].reset_index(drop=True)
        cg_val_p2 = cg_val_p2.iloc[keep_val_p2].reset_index(drop=True)

    phase_2_results = []
    for r1 in phase_1_results:
        fc = r1["feature_config"]
        cn = r1["classifier_name"]
        tau_deploy = r1["tau_deploy"]
        res2 = evaluate_candidate_phase_2(
            data_cfg, model_cfg, fc, cn, tau_deploy,
            X_dev_p2, y_dev_p2, X_val_p2, y_val_p2, sample_id_val_p2, cg_val_p2
        )
        phase_2_results.append(res2)

    # ══════════════════════════════════════════════════════════════════════════
    # Save all versioned artifacts
    # ══════════════════════════════════════════════════════════════════════════
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "dryrun_" if args.dry_run else "run_"
        out_dir = _PROJECT_ROOT / model_cfg["output"]["base_dir"] / f"{prefix}{timestamp_str}"

    save_milestone_2_artifacts(
        output_dir=out_dir,
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        phase_1_results=phase_1_results,
        phase_2_results=phase_2_results,
        manifest_hashes=manifest_hashes,
    )
    logger.info("Milestone 2 Pipeline successfully finished! All outputs written to %s", out_dir)


if __name__ == "__main__":
    main()
