"""Evaluation engine for Milestone 2 leakage-safe baseline modeling.

Implements two explicit phases per user directive:
Phase 1 — development CV and model selection:
          allowed_partitions = ("development",)
          Performs nested cross-fitted threshold selection [C1].
          Ranks leaderboard solely by cross_fitted_attack_f1 [C8].
          Freezes tau_deploy (estimated from pooled development OOF) and leaderboard.

Phase 2 — frozen attack-validation evaluation:
          allowed_partitions = ("development", "attack_validation")
          Fits each candidate on full development partition, evaluates on
          attack_validation using frozen tau_deploy, reports separately [C8].

[C3] final_test is NEVER accessed or loaded in either phase.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from ml_extension.models.calibration import calibrate_deployment_threshold, select_threshold
from ml_extension.models.classifiers import (
    compute_scale_pos_weight,
    fit_transformer_with_grouped_es_and_refit,
    get_classifier,
)
from ml_extension.models.loader import get_development_folds, load_and_verify_dataset
from ml_extension.models.metrics import aggregate_fold_metrics, compute_comprehensive_metrics
from ml_extension.models.preprocessing import FoldLocalPreprocessor

logger = logging.getLogger(__name__)


def validate_fold_map(
    fold_map: dict[int, list[str]],
    continuity_group_dev: pd.Series,
    y_dev: pd.Series,
) -> None:
    """Validate fold_map structure and properties before running Phase 1 grouped k-fold evaluation.

    Checks:
    - k_folds >= 3 for nested inner threshold calibration
    - lengths and nulls of continuity_group_dev and y_dev
    - every fold has at least one continuity group and every CG exists in development without duplicates
    - every outer validation and training fold contains both normal (0) and attack (1) rows
    - no continuity group is shared between outer train and outer validation
    - every development sample appears in outer validation exactly once across all folds
    """
    if len(continuity_group_dev) != len(y_dev):
        raise ValueError(
            f"Length mismatch between continuity_group_dev ({len(continuity_group_dev)}) and y_dev ({len(y_dev)})."
        )
    if continuity_group_dev.isna().any():
        raise ValueError("continuity_group_dev contains null values.")
    if pd.Series(y_dev).isna().any():
        raise ValueError("y_dev contains null values.")

    fold_ids = sorted(fold_map.keys())
    k_folds = len(fold_ids)
    if k_folds < 3:
        raise ValueError(f"k_folds must be >= 3 for nested inner threshold calibration, got {k_folds}.")

    observed_dev_cgs = set(continuity_group_dev.astype(str).unique().tolist())
    seen_map_cgs: set[str] = set()
    for k in fold_ids:
        if not fold_map[k]:
            raise ValueError(f"Fold {k} has no continuity groups defined.")
        for cg in fold_map[k]:
            cg_str = str(cg)
            if cg_str not in observed_dev_cgs:
                raise ValueError(f"Fold {k} references unknown or non-development continuity group '{cg_str}'.")
            if cg_str in seen_map_cgs:
                raise ValueError(
                    f"Fold {k} shares continuity groups between outer train and outer validation "
                    f"(continuity group '{cg_str}' assigned to multiple folds)."
                )
            seen_map_cgs.add(cg_str)

    if seen_map_cgs != observed_dev_cgs:
        missing = sorted(observed_dev_cgs - seen_map_cgs)
        raise ValueError(
            f"The union of validation folds does not equal the full development partition "
            f"(omits development continuity groups: {missing})."
        )

    y_dev_arr = np.asarray(y_dev)
    cg_dev_str = continuity_group_dev.astype(str)
    val_mask_counts = np.zeros(len(continuity_group_dev), dtype=int)

    for k in fold_ids:
        outer_val_cgs = {str(x) for x in fold_map[k]}
        outer_train_cgs = set()
        for j in fold_ids:
            if j != k:
                outer_train_cgs.update(str(x) for x in fold_map[j])

        shared_cgs = outer_val_cgs.intersection(outer_train_cgs)
        if shared_cgs:
            raise ValueError(f"Fold {k} shares continuity groups between outer train and outer validation: {shared_cgs}")

        mask_outer_val = cg_dev_str.isin(outer_val_cgs).to_numpy()
        mask_outer_train = cg_dev_str.isin(outer_train_cgs).to_numpy()

        val_mask_counts += mask_outer_val.astype(int)

        if mask_outer_val.sum() == 0:
            raise ValueError(f"Outer validation fold {k} has 0 rows.")
        if mask_outer_train.sum() == 0:
            raise ValueError(f"Outer training fold {k} has 0 rows.")

        if (y_dev_arr[mask_outer_val] == 1).sum() == 0:
            raise ValueError(f"Outer validation fold {k} has no attack rows.")
        if (y_dev_arr[mask_outer_val] == 0).sum() == 0:
            raise ValueError(f"Outer validation fold {k} has no normal rows.")
        if (y_dev_arr[mask_outer_train] == 1).sum() == 0:
            raise ValueError(f"Outer training fold {k} has no attack rows.")
        if (y_dev_arr[mask_outer_train] == 0).sum() == 0:
            raise ValueError(f"Outer training fold {k} has no normal rows.")

    if np.any(val_mask_counts == 0):
        raise ValueError("The union of validation folds does not equal the full development partition (some samples appear 0 times).")
    if np.any(val_mask_counts > 1):
        raise ValueError("Every development sample must appear in outer validation exactly once across all folds (some appear >1 times).")


def evaluate_candidate_phase_1(
    data_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    feature_config: str,
    classifier_name: str,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    continuity_group_dev: pd.Series,
    sample_id_dev: pd.Series,
    fold_map: dict[int, list[str]],
    refit_transformer_on_full_train: bool = False,
) -> dict[str, Any]:
    """Phase 1: grouped k-fold nested cross-fitted evaluation for one candidate on development data.

    Parameters
    ----------
    data_cfg, model_cfg : dict
        Configuration dictionaries.
    feature_config : str
        "full_physical" or "refined_physical".
    classifier_name : str
        One of the 5 classifiers.
    X_dev, y_dev, continuity_group_dev, sample_id_dev : pd.DataFrame / pd.Series
        Development partition data.
    fold_map : dict[int, list[str]]
        Mapping {fold_id (1..k): [continuity_group_names]}.

    Returns
    -------
    dict
        Structured results including fold metrics, cross-fitted threshold,
        pooled OOF threshold (tau_deploy), and all fold objects for persistence.
    """
    logger.info("── Phase 1: Evaluating [%s / %s] ──", feature_config, classifier_name)
    validate_fold_map(fold_map, continuity_group_dev, y_dev)
    seed = model_cfg.get("seed", 42)
    prep_cfg = model_cfg.get("preprocessing", {})
    tie_break_order = model_cfg.get("threshold_calibration", {}).get("tie_break_order", None)

    fold_ids = sorted(fold_map.keys())
    k_folds = len(fold_ids)

    fold_results = []
    oof_predictions_list = []
    t_phase1_start = time.perf_counter()
    prep_seconds = 0.0
    model_fit_seconds = 0.0

    for k in fold_ids:
        logger.info("  Evaluating outer fold %d / %d ...", k, k_folds)
        outer_val_cgs = set(fold_map[k])
        outer_train_cgs = set()
        for j in fold_ids:
            if j != k:
                outer_train_cgs.update(fold_map[j])

        # Masks for outer train and outer val
        mask_outer_val = continuity_group_dev.isin(outer_val_cgs)
        mask_outer_train = continuity_group_dev.isin(outer_train_cgs)

        X_outer_train = X_dev[mask_outer_train].copy()
        y_outer_train = y_dev[mask_outer_train].copy().to_numpy()
        cg_outer_train = continuity_group_dev[mask_outer_train].copy()

        X_outer_val = X_dev[mask_outer_val].copy()
        y_outer_val = y_dev[mask_outer_val].copy().to_numpy()
        sample_ids_outer_val = sample_id_dev[mask_outer_val].copy().to_numpy()
        cg_outer_val = continuity_group_dev[mask_outer_val].copy().to_numpy()

        # ── [C1] Inner cross-fitting for threshold selection within outer_train ──
        inner_fold_ids = [j for j in fold_ids if j != k]
        inner_oof_probs = np.full(len(X_outer_train), np.nan, dtype=float)
        inner_oof_y_true = y_outer_train.copy()

        # Build inner group mapping: each j != k serves as inner val once
        for j in inner_fold_ids:
            inner_val_cgs = set(fold_map[j])
            inner_val_mask_rel = cg_outer_train.isin(inner_val_cgs)
            inner_train_mask_rel = ~inner_val_mask_rel

            X_in_train = X_outer_train[inner_train_mask_rel].copy()
            y_in_train = y_outer_train[inner_train_mask_rel]
            X_in_val = X_outer_train[inner_val_mask_rel].copy()

            # Fit preprocessor on inner train
            t_p = time.perf_counter()
            prep_in = FoldLocalPreprocessor(
                feature_config=feature_config,
                correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
                correlation_method=prep_cfg.get("correlation_method", "spearman"),
                missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
                raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
            )
            prep_in.fit(X_in_train)
            X_in_train_prep = prep_in.transform(X_in_train)
            X_in_val_prep = prep_in.transform(X_in_val)
            prep_seconds += time.perf_counter() - t_p

            # Fit inner model
            spw_in = compute_scale_pos_weight(y_in_train)
            model_in = get_classifier(classifier_name, seed=seed, scale_pos_weight=spw_in,
                                      model_cfg_params=model_cfg.get("classifiers", {}).get(classifier_name))
            
            # [C2] For Transformer inner cross-fitting, use a hold-out continuity group from X_in_train for early stopping
            if classifier_name == "FeatureTokenTransformer":
                remaining_in_folds = [f for f in inner_fold_ids if f != j]
                if len(remaining_in_folds) >= 2:
                    j_in_es = remaining_in_folds[-1]
                    cg_in_train = cg_outer_train[inner_train_mask_rel]
                    in_es_val_mask_rel = cg_in_train.isin(set(fold_map[j_in_es]))
                    in_es_train_mask_rel = ~in_es_val_mask_rel
                    if refit_transformer_on_full_train:
                        t_p2 = time.perf_counter()
                        prep_in_es = FoldLocalPreprocessor(
                            feature_config=feature_config,
                            correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
                            correlation_method=prep_cfg.get("correlation_method", "spearman"),
                            missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
                            raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
                        )
                        prep_in_es.fit(X_in_train[in_es_train_mask_rel].copy())
                        X_es_tr_in_p = prep_in_es.transform(X_in_train[in_es_train_mask_rel].copy())
                        X_es_va_in_p = prep_in_es.transform(X_in_train[in_es_val_mask_rel].copy())
                        prep_seconds += time.perf_counter() - t_p2
                        t_f = time.perf_counter()
                        model_in, _ = fit_transformer_with_grouped_es_and_refit(
                            X_es_train=X_es_tr_in_p,
                            y_es_train=y_in_train[in_es_train_mask_rel],
                            X_es_val=X_es_va_in_p,
                            y_es_val=y_in_train[in_es_val_mask_rel],
                            X_full_train=X_in_train_prep,
                            y_full_train=y_in_train,
                            model_cfg_params=model_cfg.get("classifiers", {}).get(classifier_name),
                            seed=seed,
                        )
                        model_fit_seconds += time.perf_counter() - t_f
                    else:
                        inner_val_X_in_es = X_in_train_prep[in_es_val_mask_rel]
                        inner_val_y_in_es = y_in_train[in_es_val_mask_rel]
                        t_f = time.perf_counter()
                        model_in.fit(X_in_train_prep[in_es_train_mask_rel], y_in_train[in_es_train_mask_rel],
                                     inner_val_X=inner_val_X_in_es, inner_val_y=inner_val_y_in_es)
                        model_fit_seconds += time.perf_counter() - t_f
                else:
                    # Only 1 inner training group left (k=3 edge case): fit directly without ES holdout
                    t_f = time.perf_counter()
                    model_in.fit(X_in_train_prep, y_in_train)
                    model_fit_seconds += time.perf_counter() - t_f
            else:
                t_f = time.perf_counter()
                model_in.fit(X_in_train_prep, y_in_train)
                model_fit_seconds += time.perf_counter() - t_f

            probs_in = model_in.predict_proba(X_in_val_prep)[:, 1]
            inner_oof_probs[inner_val_mask_rel] = probs_in

        # Verify no NaNs remain before calling select_threshold
        assert not np.any(np.isnan(inner_oof_probs)), (
            f"Fold {k}: Inner OOF prediction array contains NaN values before threshold selection."
        )
        # Select fold threshold tau_k from inner OOF predictions [C1]
        tau_k, inner_f1_k = select_threshold(inner_oof_y_true, inner_oof_probs, tie_break_order=tie_break_order)
        logger.debug("    Fold %d inner cross-fitted threshold: tau=%.6f (inner F1=%.6f)", k, tau_k, inner_f1_k)

        # ── Outer model training on all outer_train groups ──
        t_p_out = time.perf_counter()
        prep_outer = FoldLocalPreprocessor(
            feature_config=feature_config,
            correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
            correlation_method=prep_cfg.get("correlation_method", "spearman"),
            missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
            raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
        )
        prep_outer.fit(X_outer_train)
        X_outer_train_prep = prep_outer.transform(X_outer_train)
        X_outer_val_prep = prep_outer.transform(X_outer_val)
        prep_seconds += time.perf_counter() - t_p_out

        spw_outer = compute_scale_pos_weight(y_outer_train)

        # [C2] For Transformer, use inner grouped val split for early stopping
        transformer_meta: dict[str, Any] | None = None
        if classifier_name == "FeatureTokenTransformer":
            j_es = inner_fold_ids[-1]  # hold out the last inner fold for ES
            es_val_mask_rel = cg_outer_train.isin(set(fold_map[j_es]))
            es_train_mask_rel = ~es_val_mask_rel
            X_es_train = X_outer_train[es_train_mask_rel].copy()
            y_es_train = y_outer_train[es_train_mask_rel]
            X_es_val = X_outer_train[es_val_mask_rel].copy()
            y_es_val = y_outer_train[es_val_mask_rel]

            t_p_es = time.perf_counter()
            prep_es = FoldLocalPreprocessor(
                feature_config=feature_config,
                correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
                correlation_method=prep_cfg.get("correlation_method", "spearman"),
                missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
                raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
            )
            prep_es.fit(X_es_train)
            X_es_tr_out_p = prep_es.transform(X_es_train)
            X_es_va_out_p = prep_es.transform(X_es_val)
            prep_seconds += time.perf_counter() - t_p_es

            if refit_transformer_on_full_train:
                # Fair comparison: select epoch count via grouped ES, then refit on 100% of outer_train
                t_f_out = time.perf_counter()
                model_outer, transformer_meta = fit_transformer_with_grouped_es_and_refit(
                    X_es_train=X_es_tr_out_p,
                    y_es_train=y_es_train,
                    X_es_val=X_es_va_out_p,
                    y_es_val=y_es_val,
                    X_full_train=X_outer_train_prep,
                    y_full_train=y_outer_train,
                    model_cfg_params=model_cfg.get("classifiers", {}).get(classifier_name),
                    seed=seed,
                )
                model_fit_seconds += time.perf_counter() - t_f_out
            else:
                t_p_es2 = time.perf_counter()
                X_outer_train_prep = X_es_tr_out_p
                inner_val_X_for_es = X_es_va_out_p
                X_outer_val_prep = prep_es.transform(X_outer_val)
                prep_seconds += time.perf_counter() - t_p_es2
                prep_outer = prep_es
                model_outer = get_classifier(classifier_name, seed=seed, scale_pos_weight=spw_outer,
                                             model_cfg_params=model_cfg.get("classifiers", {}).get(classifier_name))
                t_f_out = time.perf_counter()
                model_outer.fit(X_outer_train_prep, y_es_train,
                                inner_val_X=inner_val_X_for_es, inner_val_y=y_es_val)
                model_fit_seconds += time.perf_counter() - t_f_out
        else:
            model_outer = get_classifier(classifier_name, seed=seed, scale_pos_weight=spw_outer,
                                         model_cfg_params=model_cfg.get("classifiers", {}).get(classifier_name))
            t_f_out = time.perf_counter()
            model_outer.fit(X_outer_train_prep, y_outer_train)
            model_fit_seconds += time.perf_counter() - t_f_out

        # Predict probabilities on outer val
        probs_outer_val = model_outer.predict_proba(X_outer_val_prep)[:, 1]
        preds_outer_val = (probs_outer_val >= tau_k).astype(int)

        fold_metrics = compute_comprehensive_metrics(y_outer_val, preds_outer_val, probs_outer_val)
        fold_metrics["fold_id"] = k
        fold_metrics["threshold_tau_k"] = tau_k
        fold_metrics["scale_pos_weight"] = spw_outer
        fold_metrics["n_train_rows"] = len(X_outer_train)
        fold_metrics["n_val_rows"] = len(X_outer_val)
        fold_metrics["retained_features_count"] = len(prep_outer.retained_features_)
        if transformer_meta is not None:
            fold_metrics["selected_best_epoch"] = transformer_meta["selected_best_epoch"]

        t_history = (
            transformer_meta if transformer_meta is not None
            else (model_outer.get_training_history() if hasattr(model_outer, "get_training_history") else [])
        )

        fold_results.append({
            "fold_id": k,
            "metrics": fold_metrics,
            "threshold_tau_k": tau_k,
            "scale_pos_weight": spw_outer,
            "preprocessor": prep_outer,
            "model": model_outer,
            "retained_features": prep_outer.retained_features_,
            "train_sample_ids": sample_id_dev[mask_outer_train].tolist(),
            "val_sample_ids": sample_ids_outer_val.tolist(),
            "transformer_history": t_history,
        })

        # Collect OOF predictions for this fold
        df_oof_fold = pd.DataFrame({
            "sample_id": sample_ids_outer_val,
            "continuity_group": cg_outer_val,
            "fold_id": k,
            "y_true": y_outer_val,
            "y_prob": probs_outer_val,
            "y_pred": preds_outer_val,
        })
        oof_predictions_list.append(df_oof_fold)

    # Concatenate all OOF predictions across all outer folds
    df_oof_all = pd.concat(oof_predictions_list, ignore_index=True)
    assert len(df_oof_all) == len(X_dev), (
        f"OOF count mismatch: {len(df_oof_all)} vs {len(X_dev)} development rows"
    )
    assert not df_oof_all["y_prob"].isna().any(), "Outer OOF prediction DataFrame contains NaN probabilities before deployment calibration."

    # ── Aggregate fold metrics [C7] ──
    agg_metrics = aggregate_fold_metrics([r["metrics"] for r in fold_results])
    cross_fitted_attack_f1 = float(agg_metrics["metrics"]["attack_f1"]["mean"])

    # ── Compute pooled OOF threshold tau_deploy [C1] ──
    cal_meta = calibrate_deployment_threshold(
        df_oof_all["y_true"].to_numpy(),
        df_oof_all["y_prob"].to_numpy(),
        tie_break_order=tie_break_order,
    )
    tau_deploy = cal_meta["tau_deploy"]
    pooled_oof_calibrated_f1 = cal_meta["pooled_oof_calibrated_f1"]
    logger.info("  => cross_fitted_attack_f1 = %.6f | tau_deploy = %.6f (pooled F1 = %.6f)",
                cross_fitted_attack_f1, tau_deploy, pooled_oof_calibrated_f1)

    phase1_total_seconds = time.perf_counter() - t_phase1_start
    return {
        "feature_config": feature_config,
        "classifier_name": classifier_name,
        "cross_fitted_attack_f1": cross_fitted_attack_f1,
        "pooled_oof_calibrated_f1": pooled_oof_calibrated_f1,
        "tau_deploy": tau_deploy,
        "aggregate_metrics": agg_metrics,
        "fold_results": fold_results,
        "oof_predictions_df": df_oof_all,
        "timing_breakdown": {
            "preprocessing_seconds": round(prep_seconds, 4),
            "model_fit_seconds": round(model_fit_seconds, 4),
            "other_eval_and_calibration_seconds": round(max(0.0, phase1_total_seconds - prep_seconds - model_fit_seconds), 4),
            "total_seconds": round(phase1_total_seconds, 4),
        },
    }


def evaluate_candidate_phase_2(
    data_cfg: dict,
    model_cfg: dict,
    feature_config: str,
    classifier_name: str,
    tau_deploy: float,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sample_id_val: pd.Series,
    continuity_group_val: pd.Series,
    continuity_group_dev: pd.Series | None = None,
    refit_transformer_on_full_train: bool = False,
) -> dict[str, Any]:
    """Phase 2: Evaluate frozen candidate on attack_validation partition.

    Fits preprocessor and classifier on entire development partition,
    predicts attack_validation probabilities, applies frozen tau_deploy.
    """
    logger.info("── Phase 2 (attack_validation): Evaluating [%s / %s] with frozen tau=%.6f ──",
                feature_config, classifier_name, tau_deploy)
    seed = model_cfg.get("seed", 42)
    prep_cfg = model_cfg.get("preprocessing", {})

    t_phase2_start = time.perf_counter()
    p2_prep_seconds = 0.0
    p2_model_fit_seconds = 0.0

    # Fit preprocessor on full development partition
    t_p2_p = time.perf_counter()
    prep_full = FoldLocalPreprocessor(
        feature_config=feature_config,
        correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
        correlation_method=prep_cfg.get("correlation_method", "spearman"),
        missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
        raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
    )
    prep_full.fit(X_dev)
    X_dev_prep = prep_full.transform(X_dev)
    X_val_prep = prep_full.transform(X_val)
    p2_prep_seconds += time.perf_counter() - t_p2_p

    y_dev_arr = y_dev.to_numpy()
    spw_full = compute_scale_pos_weight(y_dev_arr)
    selected_best_epoch: int | None = None
    transformer_meta_p2: dict[str, Any] | None = None

    if (
        classifier_name == "FeatureTokenTransformer"
        and refit_transformer_on_full_train
        and continuity_group_dev is not None
        and continuity_group_dev.nunique() >= 2
    ):
        es_cg = sorted(continuity_group_dev.unique().tolist())[-1]
        es_val_mask = (continuity_group_dev == es_cg).to_numpy()
        es_train_mask = ~es_val_mask
        t_p2_es = time.perf_counter()
        prep_es = FoldLocalPreprocessor(
            feature_config=feature_config,
            correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
            correlation_method=prep_cfg.get("correlation_method", "spearman"),
            missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
            raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
        )
        prep_es.fit(X_dev[es_train_mask].copy())
        X_es_tr_p2 = prep_es.transform(X_dev[es_train_mask].copy())
        X_es_va_p2 = prep_es.transform(X_dev[es_val_mask].copy())
        p2_prep_seconds += time.perf_counter() - t_p2_es

        t_p2_f = time.perf_counter()
        model_full, transformer_meta_p2 = fit_transformer_with_grouped_es_and_refit(
            X_es_train=X_es_tr_p2,
            y_es_train=y_dev_arr[es_train_mask],
            X_es_val=X_es_va_p2,
            y_es_val=y_dev_arr[es_val_mask],
            X_full_train=X_dev_prep,
            y_full_train=y_dev_arr,
            model_cfg_params=model_cfg.get("classifiers", {}).get(classifier_name),
            seed=seed,
        )
        p2_model_fit_seconds += time.perf_counter() - t_p2_f
        selected_best_epoch = transformer_meta_p2["selected_best_epoch"]
    else:
        model_full = get_classifier(classifier_name, seed=seed, scale_pos_weight=spw_full,
                                    model_cfg_params=model_cfg.get("classifiers", {}).get(classifier_name))
        t_p2_f = time.perf_counter()
        model_full.fit(X_dev_prep, y_dev_arr)
        p2_model_fit_seconds += time.perf_counter() - t_p2_f

    probs_val = model_full.predict_proba(X_val_prep)[:, 1]
    preds_val = (probs_val >= tau_deploy).astype(int)

    val_metrics = compute_comprehensive_metrics(y_val.to_numpy(), preds_val, probs_val)
    val_metrics["frozen_tau_deploy"] = tau_deploy
    val_metrics["retained_features_count"] = len(prep_full.retained_features_)
    val_metrics["n_dev_train_rows"] = len(X_dev)
    val_metrics["n_attack_val_rows"] = len(X_val)
    if selected_best_epoch is not None:
        val_metrics["selected_best_epoch"] = selected_best_epoch

    df_val_preds = pd.DataFrame({
        "sample_id": sample_id_val.to_numpy(),
        "continuity_group": continuity_group_val.to_numpy(),
        "y_true": y_val.to_numpy(),
        "y_prob": probs_val,
        "y_pred": preds_val,
    })

    logger.info("  => attack_validation Attack F1 = %.6f (PR-AUC = %.6f)",
                val_metrics["attack_f1"], val_metrics["pr_auc"])
    p2_total_seconds = time.perf_counter() - t_phase2_start

    return {
        "feature_config": feature_config,
        "classifier_name": classifier_name,
        "attack_validation_f1": val_metrics["attack_f1"],
        "attack_validation_pr_auc": val_metrics["pr_auc"],
        "val_metrics": val_metrics,
        "val_predictions_df": df_val_preds,
        "preprocessor_full": prep_full,
        "model_full": model_full,
        "retained_features_full": prep_full.retained_features_,
        "transformer_history": transformer_meta_p2,
        "timing_breakdown": {
            "preprocessing_seconds": round(p2_prep_seconds, 4),
            "model_fit_seconds": round(p2_model_fit_seconds, 4),
            "other_eval_seconds": round(max(0.0, p2_total_seconds - p2_prep_seconds - p2_model_fit_seconds), 4),
            "total_seconds": round(p2_total_seconds, 4),
        },
    }
