"""Artifact persistence module for Milestone 2 outputs.

[C9] Saves structured outputs including per-fold preprocessors, models,
     retained feature lists, thresholds, sample IDs, class weights, predictions,
     and Transformer training histories.
"""

from __future__ import annotations

import datetime
import json
import logging
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

logger = logging.getLogger(__name__)


def _get_git_commit(project_root: Path) -> str:
    """Try to get the current Git commit hash."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(project_root), stderr=subprocess.DEVNULL
        ).decode().strip()
        return commit
    except Exception:
        return "unknown"


def _get_environment_info() -> dict[str, Any]:
    """Capture Python and key package versions + platform details, including PyTorch device [Item 6]."""
    info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    for pkg_name in ["scikit-learn", "xgboost", "torch", "numpy", "pandas", "pyarrow", "joblib"]:
        try:
            mod = __import__(pkg_name.replace("-", "_"))
            info[f"pkg_{pkg_name}"] = getattr(mod, "__version__", "unknown")
        except Exception:
            info[f"pkg_{pkg_name}"] = "not_installed"

    try:
        import torch
        info["device_used"] = "cuda" if torch.cuda.is_available() else "cpu"
        info["cuda_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:
        info["device_used"] = "cpu"
        info["cuda_device_name"] = "none"

    return info


def save_milestone_2_artifacts(
    output_dir: Path,
    data_cfg: dict,
    model_cfg: dict,
    phase_1_results: list[dict[str, Any]],
    phase_2_results: list[dict[str, Any]] | None = None,
    manifest_hashes: dict[str, Any] | None = None,
    run_diagnostics: bool = True,
) -> Path:
    """Save all Milestone 2 outputs, leaderboard, predictions, and fitted models [C9].

    Parameters
    ----------
    output_dir : Path
        Target directory (`outputs/milestone_2/<timestamp>_run`).
    data_cfg, model_cfg : dict
        Configuration dictionaries.
    phase_1_results : list[dict]
        Results from evaluate_candidate_phase_1.
    phase_2_results : list[dict] | None
        Results from evaluate_candidate_phase_2.
    manifest_hashes : dict | None
        Dataset verification hashes.

    Returns
    -------
    Path
        Path to the saved run directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving Milestone 2 artifacts to: %s", output_dir)

    # 1. Save run_config.json
    run_config = {
        "milestone": 2,
        "git_commit": _get_git_commit(output_dir.parent.parent),
        "environment": _get_environment_info(),
        "model_config": model_cfg,
        "evaluation_fairness_note": (
            "Option B: FeatureTokenTransformer results are optional and not directly comparable with classical models "
            "because the Transformer trains on an inner early-stopping subset (fewer rows) per outer training fold [Item 7]."
        ),
    }
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    # 2. Save verification hashes
    if manifest_hashes is not None:
        with open(output_dir / "dataset_verification_hashes.json", "w", encoding="utf-8") as f:
            json.dump(manifest_hashes, f, indent=2)

    # 3. Build leaderboard across all candidates
    p2_map = {}
    if phase_2_results:
        for r2 in phase_2_results:
            key = (r2["feature_config"], r2["classifier_name"])
            p2_map[key] = r2

    leaderboard_rows = []
    for r1 in phase_1_results:
        fc = r1["feature_config"]
        cn = r1["classifier_name"]
        row = {
            "feature_config": fc,
            "classifier_name": cn,
            "cross_fitted_attack_f1": r1["cross_fitted_attack_f1"],
            "pooled_oof_calibrated_f1": r1["pooled_oof_calibrated_f1"],
            "tau_deploy": r1["tau_deploy"],
        }
        if (fc, cn) in p2_map:
            r2 = p2_map[(fc, cn)]
            row["attack_validation_f1"] = r2["attack_validation_f1"]
            row["attack_validation_pr_auc"] = r2["attack_validation_pr_auc"]
        leaderboard_rows.append(row)

    df_leaderboard = pd.DataFrame(leaderboard_rows)
    # [C8] Sort strictly by cross_fitted_attack_f1 descending
    df_leaderboard.sort_values("cross_fitted_attack_f1", ascending=False, inplace=True)
    df_leaderboard.to_csv(output_dir / "leaderboard.csv", index=False)
    logger.info("Saved leaderboard.csv with %d candidates", len(df_leaderboard))

    # 4. Save per-candidate structures [C9]
    for r1 in phase_1_results:
        fc = r1["feature_config"]
        cn = r1["classifier_name"]
        cand_dir = output_dir / fc / cn
        dev_dir = cand_dir / "development"
        dev_dir.mkdir(parents=True, exist_ok=True)

        # Development summary JSONs
        with open(dev_dir / "aggregate_metrics.json", "w", encoding="utf-8") as f:
            json.dump(r1["aggregate_metrics"], f, indent=2)
        with open(dev_dir / "cross_fitted_attack_f1.json", "w", encoding="utf-8") as f:
            json.dump({"cross_fitted_attack_f1": r1["cross_fitted_attack_f1"]}, f, indent=2)
        with open(dev_dir / "pooled_oof_calibrated_f1.json", "w", encoding="utf-8") as f:
            json.dump({"pooled_oof_calibrated_f1": r1["pooled_oof_calibrated_f1"]}, f, indent=2)
        with open(dev_dir / "deployment_threshold.json", "w", encoding="utf-8") as f:
            json.dump({"tau_deploy": r1["tau_deploy"]}, f, indent=2)

        # Save OOF predictions Parquet
        r1["oof_predictions_df"].to_parquet(dev_dir / "oof_predictions.parquet", index=False)

        # Save each fold's specific artifacts [C9]
        for f_res in r1["fold_results"]:
            k = f_res["fold_id"]
            fold_dir = dev_dir / f"fold_{k}"
            fold_dir.mkdir(parents=True, exist_ok=True)

            with open(fold_dir / "fold_metrics.json", "w", encoding="utf-8") as f:
                json.dump(f_res["metrics"], f, indent=2)
            with open(fold_dir / "threshold.json", "w", encoding="utf-8") as f:
                json.dump({"threshold_tau_k": f_res["threshold_tau_k"]}, f, indent=2)
            with open(fold_dir / "class_weights.json", "w", encoding="utf-8") as f:
                json.dump({"scale_pos_weight": f_res["scale_pos_weight"]}, f, indent=2)
            with open(fold_dir / "retained_features.json", "w", encoding="utf-8") as f:
                json.dump(f_res["retained_features"], f, indent=2)
            with open(fold_dir / "train_sample_ids.json", "w", encoding="utf-8") as f:
                json.dump(f_res["train_sample_ids"], f, indent=2)
            with open(fold_dir / "val_sample_ids.json", "w", encoding="utf-8") as f:
                json.dump(f_res["val_sample_ids"], f, indent=2)
            if f_res["transformer_history"]:
                with open(fold_dir / "transformer_history.json", "w", encoding="utf-8") as f:
                    json.dump(f_res["transformer_history"], f, indent=2)

            # Save preprocessor state
            joblib.dump(f_res["preprocessor"], fold_dir / "preprocessor.pkl")

            # Save model fit
            model_obj = f_res["model"]
            if cn == "FeatureTokenTransformer" and hasattr(model_obj, "save_state"):
                model_obj.save_state(str(fold_dir / "model.pt"))
            else:
                joblib.dump(model_obj, fold_dir / "model.pkl")

        # Save attack_validation outputs if available [C8]
        if (fc, cn) in p2_map:
            r2 = p2_map[(fc, cn)]
            val_dir = cand_dir / "attack_validation"
            val_dir.mkdir(parents=True, exist_ok=True)

            with open(val_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(r2["val_metrics"], f, indent=2)
            with open(val_dir / "retained_features.json", "w", encoding="utf-8") as f:
                json.dump(r2["retained_features_full"], f, indent=2)

            r2["val_predictions_df"].to_parquet(val_dir / "predictions.parquet", index=False)
            joblib.dump(r2["preprocessor_full"], val_dir / "preprocessor.pkl")

            model_val = r2["model_full"]
            if cn == "FeatureTokenTransformer" and hasattr(model_val, "save_state"):
                model_val.save_state(str(val_dir / "model.pt"))
            else:
                joblib.dump(model_val, val_dir / "model.pkl")
            if r2.get("transformer_history"):
                with open(val_dir / "transformer_history.json", "w", encoding="utf-8") as f:
                    json.dump(r2["transformer_history"], f, indent=2)

    if run_diagnostics:
        try:
            from ml_extension.models.diagnostics import run_diagnostics_pipeline
            run_diagnostics_pipeline(output_dir)
        except Exception as e:
            logger.warning("Diagnostics generation encountered an error: %s", e)

    logger.info("Complete Milestone 2 artifact persistence successful.")
    return output_dir
