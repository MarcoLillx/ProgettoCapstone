"""Leakage-safe grouped cross-validation Grid Search for Milestone 3.

Tunes hyperparameters strictly within the `development` partition using
continuity-grouped CV folds (`chronological_grouped_v2`) and fold-local
preprocessing (`FoldLocalPreprocessor`). Never accesses `attack_validation`
or `final_test`.

Methodological notes:
- Selection metric: `mean_cv_pr_auc` (threshold-free Average Precision, the
  protocol's official secondary metric), breaking ties by
  `pooled_oof_calibrated_f1`. Using threshold-free PR-AUC avoids selecting
  degenerate alarm-all configurations under <1% attack prevalence before
  threshold calibration.
- Transformer fairness: `FeatureTokenTransformer` uses grouped early stopping
  inside each outer training fold to pick `best_epoch_`, then refits on 100%
  of the outer training fold (`fit_transformer_with_grouped_es_and_refit`) so
  every architecture trains on the exact same rows and features.
- Scope distinction: Grid Search tunes on the 5 `development` grouped folds;
  all tuning metrics are explicitly tagged as `tuning_cv_development` (subject
  to selection optimism), distinct from the independent frozen evaluation on
  `attack_validation`.
"""

from __future__ import annotations

import itertools
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ml_extension.models.calibration import calibrate_deployment_threshold
from ml_extension.models.classifiers import (
    compute_scale_pos_weight,
    fit_transformer_with_grouped_es_and_refit,
    get_classifier,
)
from ml_extension.models.evaluation import validate_fold_map
from ml_extension.models.preprocessing import FoldLocalPreprocessor

logger = logging.getLogger(__name__)


def generate_param_grid(param_spec: dict[str, list[Any]] | None) -> list[dict[str, Any]]:
    """Expand a parameter grid dictionary into a deterministic list of configs."""
    if not param_spec:
        return [{}]
    keys = sorted(param_spec.keys())
    value_lists = [
        v if isinstance(v, (list, tuple)) else [v]
        for v in (param_spec[k] for k in keys)
    ]
    return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]


def _prepare_grouped_cv_folds(
    feature_config: str,
    prep_cfg: dict[str, Any],
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    cg_dev: pd.Series,
    fold_map: dict[int, list[str]],
    include_es_split: bool = False,
) -> list[dict[str, Any]]:
    """Precompute leak-free fold-local preprocessed arrays for each grouped CV fold.

    Every fold stores the full outer-training matrix (`X_train`, `y_train`) and
    outer-validation matrix (`X_val`, `y_val`) used identically across all five
    architectures. When `include_es_split=True`, also precomputes a strictly
    inner grouped early-stopping split (`X_es_train`, `X_es_val`) for choosing
    the Transformer epoch budget prior to full-fold refit.
    """
    validate_fold_map(fold_map, cg_dev, y_dev)
    fold_ids = sorted(fold_map.keys())
    prepared_folds = []

    for k in fold_ids:
        outer_val_cgs = set(fold_map[k])
        inner_fold_ids = [j for j in fold_ids if j != k]
        outer_train_cgs = {cg for j in inner_fold_ids for cg in fold_map[j]}

        mask_val = cg_dev.isin(outer_val_cgs)
        mask_train = cg_dev.isin(outer_train_cgs)

        X_tr_df = X_dev[mask_train].copy()
        y_tr = y_dev[mask_train].to_numpy()
        X_va_df = X_dev[mask_val].copy()
        y_va = y_dev[mask_val].to_numpy()

        t_prep_start = time.perf_counter()
        prep_full = FoldLocalPreprocessor(
            feature_config=feature_config,
            correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
            correlation_method=prep_cfg.get("correlation_method", "spearman"),
            missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
            raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
        )
        prep_full.fit(X_tr_df)

        fold_entry: dict[str, Any] = {
            "fold_id": k,
            "X_train": prep_full.transform(X_tr_df),
            "y_train": y_tr,
            "X_val": prep_full.transform(X_va_df),
            "y_val": y_va,
            "n_features": len(prep_full.retained_features_),
            "X_es_train": None,
            "y_es_train": None,
            "X_es_val": None,
            "y_es_val": None,
        }
        fold_prep_sec = time.perf_counter() - t_prep_start

        if include_es_split:
            t_es_prep = time.perf_counter()
            j_es = inner_fold_ids[-1]
            cg_tr = cg_dev[mask_train]
            es_val_mask = cg_tr.isin(set(fold_map[j_es]))
            es_train_mask = ~es_val_mask

            X_es_tr = X_tr_df[es_train_mask].copy()
            y_es_tr = y_tr[es_train_mask]
            X_es_va = X_tr_df[es_val_mask].copy()
            y_es_va = y_tr[es_val_mask]

            prep_es = FoldLocalPreprocessor(
                feature_config=feature_config,
                correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
                correlation_method=prep_cfg.get("correlation_method", "spearman"),
                missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
                raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
            )
            prep_es.fit(X_es_tr)
            fold_entry["X_es_train"] = prep_es.transform(X_es_tr)
            fold_entry["y_es_train"] = y_es_tr
            fold_entry["X_es_val"] = prep_es.transform(X_es_va)
            fold_entry["y_es_val"] = y_es_va
            fold_prep_sec += time.perf_counter() - t_es_prep

        fold_entry["prep_seconds"] = float(fold_prep_sec)
        prepared_folds.append(fold_entry)

    return prepared_folds


def run_grid_search(
    model_cfg: dict[str, Any],
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    cg_dev: pd.Series,
    fold_map: dict[int, list[str]],
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run grouped-CV hyperparameter Grid Search across active classifiers and feature configs."""
    seed = int(model_cfg.get("seed", 42))
    prep_cfg = model_cfg.get("preprocessing", {})
    tie_break_order = model_cfg.get("threshold_calibration", {}).get("tie_break_order", None)
    feature_configs = list(model_cfg.get("feature_configs", ["full_physical", "refined_physical"]))

    active_classifiers = list(model_cfg.get("active_classifiers", ["LogReg", "DT", "RF", "XGB"]))
    if model_cfg.get("enable_transformer", False) and "FeatureTokenTransformer" not in active_classifiers:
        active_classifiers.append("FeatureTokenTransformer")

    has_transformer = "FeatureTokenTransformer" in active_classifiers
    base_classifiers_cfg = model_cfg.get("classifiers", {})
    param_grids_cfg = model_cfg.get("grid_search", {}).get("param_grids", {})

    rows: list[dict[str, Any]] = []
    best_params: dict[str, dict[str, dict[str, Any]]] = {}
    t_gs_start = time.perf_counter()
    total_prep_seconds = 0.0
    total_model_fit_seconds = 0.0

    for fc in feature_configs:
        logger.info("── Grid Search: preparing grouped CV folds for [%s] ──", fc)
        prepared_folds = _prepare_grouped_cv_folds(
            fc, prep_cfg, X_dev, y_dev, cg_dev, fold_map, include_es_split=has_transformer
        )
        total_prep_seconds += sum(float(fld.get("prep_seconds", 0.0)) for fld in prepared_folds)

        best_params[fc] = {}

        for cn in active_classifiers:
            base_params = dict(base_classifiers_cfg.get(cn, {}))
            grid = generate_param_grid(param_grids_cfg.get(cn))

            logger.info("Grid Search [%s / %s]: %d configurations across %d folds",
                        fc, cn, len(grid), len(prepared_folds))

            best_score = (-1.0, -1.0)
            best_merged: dict[str, Any] = dict(base_params)
            best_cfg_idx = 0

            for cfg_idx, override_params in enumerate(grid):
                merged_params = {**base_params, **override_params}
                fold_pr_aucs = []
                oof_y_true = []
                oof_y_prob = []
                fit_times = []
                selected_epochs: list[int] = []

                for fold in prepared_folds:
                    t0 = time.perf_counter()
                    if cn == "FeatureTokenTransformer":
                        clf, meta = fit_transformer_with_grouped_es_and_refit(
                            X_es_train=fold["X_es_train"],
                            y_es_train=fold["y_es_train"],
                            X_es_val=fold["X_es_val"],
                            y_es_val=fold["y_es_val"],
                            X_full_train=fold["X_train"],
                            y_full_train=fold["y_train"],
                            model_cfg_params=merged_params,
                            seed=seed,
                        )
                        selected_epochs.append(int(meta["selected_best_epoch"]))
                    else:
                        spw = compute_scale_pos_weight(fold["y_train"]) if cn == "XGB" else None
                        clf = get_classifier(
                            cn, seed=seed, scale_pos_weight=spw, model_cfg_params=merged_params
                        )
                        clf.fit(fold["X_train"], fold["y_train"])
                    dt_fit = time.perf_counter() - t0
                    fit_times.append(dt_fit)
                    total_model_fit_seconds += dt_fit

                    probs_val = clf.predict_proba(fold["X_val"])[:, 1]
                    pr_auc = float(average_precision_score(fold["y_val"], probs_val))
                    fold_pr_aucs.append(pr_auc)
                    oof_y_true.append(fold["y_val"])
                    oof_y_prob.append(probs_val)

                y_true_all = np.concatenate(oof_y_true)
                y_prob_all = np.concatenate(oof_y_prob)
                cal_meta = calibrate_deployment_threshold(
                    y_true_all, y_prob_all, tie_break_order=tie_break_order
                )

                mean_pr_auc = float(np.mean(fold_pr_aucs))
                std_pr_auc = float(np.std(fold_pr_aucs, ddof=1)) if len(fold_pr_aucs) > 1 else 0.0
                pooled_f1 = float(cal_meta["pooled_oof_calibrated_f1"])
                tau_oof = float(cal_meta["tau_deploy"])

                row = {
                    "feature_config": fc,
                    "classifier_name": cn,
                    "evaluation_role": "tuning_cv_development",
                    "config_idx": cfg_idx,
                    "params_json": json.dumps(override_params, sort_keys=True),
                    "tuning_mean_cv_pr_auc": mean_pr_auc,
                    "tuning_std_cv_pr_auc": std_pr_auc,
                    "tuning_pooled_oof_f1": pooled_f1,
                    "tuning_pooled_oof_tau": tau_oof,
                    "mean_fit_seconds": float(np.mean(fit_times)),
                    "mean_selected_epochs": float(np.mean(selected_epochs)) if selected_epochs else None,
                    "fold_pr_aucs_json": json.dumps(fold_pr_aucs),
                    "is_best": False,
                }
                rows.append(row)

                score_tuple = (round(mean_pr_auc, 10), round(pooled_f1, 10))
                if score_tuple > best_score:
                    best_score = score_tuple
                    best_merged = dict(merged_params)
                    best_cfg_idx = cfg_idx

            best_params[fc][cn] = best_merged
            for r in rows:
                if r["feature_config"] == fc and r["classifier_name"] == cn and r["config_idx"] == best_cfg_idx:
                    r["is_best"] = True

            logger.info(
                "  Best [%s / %s]: params=%s | tuning_mean_cv_pr_auc=%.6f | tuning_pooled_f1=%.6f",
                fc, cn,
                json.dumps({k: best_merged[k] for k in param_grids_cfg.get(cn, {}) if k in best_merged}),
                best_score[0], best_score[1],
            )

    results_df = pd.DataFrame(rows)

    summary = {
        "selection_metric": "mean_cv_pr_auc",
        "tie_break_metric": "pooled_oof_calibrated_f1",
        "selection_rationale": (
            "Threshold-free PR-AUC (official secondary metric) ranks probability quality across folds "
            "without rewarding alarm-all threshold degeneracy under <1% attack prevalence; "
            "deployment thresholds are subsequently calibrated via nested cross-fitting on development."
        ),
        "cv_reuse_note": (
            "Grid Search tunes on the 5 development grouped CV folds (non-nested, to avoid excessive "
            "variance and cost on k=5 daily blocks). Post-tuning development CV scores carry tuning "
            "selection optimism; independent generalization is evaluated one-shot on frozen attack_validation "
            "(with final_test strictly sealed)."
        ),
        "transformer_fairness_protocol": (
            "Two-stage grouped early stopping inside each training fold to select best_epoch_, "
            "followed by full-fold refit on 100% of training rows and features."
        ),
        "best_params": best_params,
    }

    if output_dir is not None:
        gs_dir = output_dir / "grid_search"
        gs_dir.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(gs_dir / "grid_search_results.csv", index=False)
        with open(gs_dir / "best_hyperparameters.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        logger.info("Saved Grid Search artifacts to %s", gs_dir)

    gs_total_seconds = time.perf_counter() - t_gs_start
    timing_breakdown = {
        "preprocessing_seconds": round(total_prep_seconds, 4),
        "model_fit_seconds": round(total_model_fit_seconds, 4),
        "inference_and_eval_seconds": round(max(0.0, gs_total_seconds - total_prep_seconds - total_model_fit_seconds), 4),
        "total_seconds": round(gs_total_seconds, 4),
    }

    return {
        "results_df": results_df,
        "best_params": best_params,
        "summary": summary,
        "timing_breakdown": timing_breakdown,
    }
