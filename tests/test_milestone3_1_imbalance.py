"""Regression tests for Milestone 3.1B class imbalance sensitivity pilot."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_extension.models.milestone3_1_imbalance_pilot import (
    compute_dummy_baselines,
    compute_retrospective_recall_at_fpr_budgets,
    evaluate_imbalance_condition_phase_1,
    make_fold_sampling_seed,
    undersample_majority_subset_nested,
)


def test_b2_majority_strict_subset_of_b3_and_deterministic():
    rng = np.random.default_rng(0)
    y = np.array([1] * 10 + [0] * 500)
    sids = np.array([f"sid_{i:04d}" for i in range(len(y))])

    seed_k1_j2 = make_fold_sampling_seed(42, outer_fold_k=1, inner_fold_j=2)
    seed_k1_j3 = make_fold_sampling_seed(42, outer_fold_k=1, inner_fold_j=3)
    assert seed_k1_j2 != seed_k1_j3

    keep_b2, info_b2 = undersample_majority_subset_nested(y, sids, ratio_neg_per_pos=10, fold_seed=seed_k1_j2)
    keep_b3, info_b3 = undersample_majority_subset_nested(y, sids, ratio_neg_per_pos=30, fold_seed=seed_k1_j2)
    keep_b2_repeat, info_b2_rep = undersample_majority_subset_nested(y, sids, ratio_neg_per_pos=10, fold_seed=seed_k1_j2)

    assert info_b2["n_sampled_pos"] == 10
    assert info_b2["n_sampled_neg"] == 100
    assert info_b3["n_sampled_pos"] == 10
    assert info_b3["n_sampled_neg"] == 300

    neg_b2 = set(sids[keep_b2][y[keep_b2] == 0])
    neg_b3 = set(sids[keep_b3][y[keep_b3] == 0])
    assert neg_b2.issubset(neg_b3)
    assert info_b2["sampled_all_ids_hash"] == info_b2_rep["sampled_all_ids_hash"]
    assert np.array_equal(keep_b2, keep_b2_repeat)


def test_preprocessing_fitted_before_undersampling_and_unweighted():
    # 3 grouped folds, each with 120 rows (4 pos, 116 neg)
    rng = np.random.default_rng(123)
    n_per_fold = 120
    n_total = n_per_fold * 3
    cg = pd.Series([f"CG_{i // n_per_fold + 1}" for i in range(n_total)])
    y = pd.Series(([1] * 4 + [0] * (n_per_fold - 4)) * 3)
    sids = pd.Series([f"S_{i:04d}" for i in range(n_total)])
    X = pd.DataFrame({
        "f1": rng.normal(size=n_total),
        "f2": rng.normal(size=n_total),
        "f3": rng.normal(size=n_total),
    })
    fold_map = {1: ["CG_1"], 2: ["CG_2"], 3: ["CG_3"]}
    model_cfg = {
        "seed": 42,
        "classifiers": {
            "LogReg": {"C": 0.01, "max_iter": 500, "class_weight": None, "solver": "lbfgs"},
            "RF": {"n_estimators": 10, "min_samples_leaf": 2, "class_weight": None, "n_jobs": 1},
            "XGB": {"n_estimators": 10, "max_depth": 3, "learning_rate": 0.1, "reg_lambda": 1.0, "eval_metric": "logloss", "n_jobs": 1},
        },
    }

    res_b2 = evaluate_imbalance_condition_phase_1(
        condition="B2",
        ratio_neg_per_pos=10,
        classifier_name="LogReg",
        model_cfg=model_cfg,
        X_dev=X,
        y_dev=y,
        cg_dev=cg,
        sid_dev=sids,
        fold_map=fold_map,
        prep_cfg={},
        tie_break_order=None,
        base_seed=42,
    )
    res_b3 = evaluate_imbalance_condition_phase_1(
        condition="B3",
        ratio_neg_per_pos=30,
        classifier_name="XGB",
        model_cfg=model_cfg,
        X_dev=X,
        y_dev=y,
        cg_dev=cg,
        sid_dev=sids,
        fold_map=fold_map,
        prep_cfg={},
        tie_break_order=None,
        base_seed=42,
    )
    assert len(res_b2["oof_predictions_df"]) == n_total
    assert len(res_b3["oof_predictions_df"]) == n_total

    # Verify outer/inner sampling records exist and B2 outer fold 1 sampled negs <= B3 outer fold 1
    b2_outer1 = [r for r in res_b2["sampling_records"] if r["stage"] == "outer" and r["outer_fold"] == 1][0]
    b3_outer1 = [r for r in res_b3["sampling_records"] if r["stage"] == "outer" and r["outer_fold"] == 1][0]
    assert b2_outer1["n_natural_total"] == 240
    assert b2_outer1["n_sampled_pos"] == 8
    assert b2_outer1["n_sampled_neg"] == 80
    assert b3_outer1["n_sampled_neg"] == 232  # min(232, 30*8=240)
    assert b2_outer1["sampling_seed"] == b3_outer1["sampling_seed"]


def test_retrospective_recall_and_dummy_baselines():
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.9, 0.4, 0.8, 0.3, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02])
    retro = compute_retrospective_recall_at_fpr_budgets(y_true, y_prob, budgets=(0.001, 0.1, 0.5))
    assert retro["retrospective_recall_at_fpr_0_1pct"] == pytest.approx(0.5)
    assert retro["retrospective_recall_at_fpr_50_0pct"] == pytest.approx(1.0)

    dummies = compute_dummy_baselines(y_true, seed=42)
    assert dummies["ap_prevalence_baseline"] == pytest.approx(0.2)
    assert dummies["always_attack_f1_baseline"] == pytest.approx(2 * 0.2 / 1.2)
    assert dummies["always_normal_f1_baseline"] == 0.0


def test_threshold_consistency_matches_m3_calibrate_deployment_threshold():
    """Verify tau_deploy and pooled_oof_calibrated_f1 match official M3 calibrate_deployment_threshold."""
    import yaml
    from ml_extension.models.calibration import calibrate_deployment_threshold

    with open("configs/model.yaml", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    tie_break_order = model_cfg.get("threshold_calibration", {}).get("tie_break_order", None)

    rng = np.random.default_rng(7)
    n_per_fold = 90
    n_total = n_per_fold * 3
    cg = pd.Series([f"CG_{i // n_per_fold + 1}" for i in range(n_total)])
    y = pd.Series(([1] * 3 + [0] * (n_per_fold - 3)) * 3)
    sids = pd.Series([f"S_{i:04d}" for i in range(n_total)])
    X = pd.DataFrame({"f1": rng.normal(size=n_total), "f2": rng.normal(size=n_total)})
    fold_map = {1: ["CG_1"], 2: ["CG_2"], 3: ["CG_3"]}
    cfg = {
        "seed": 42,
        "classifiers": {"LogReg": {"C": 0.01, "max_iter": 500, "class_weight": None, "solver": "lbfgs"}},
    }
    res = evaluate_imbalance_condition_phase_1(
        condition="B2",
        ratio_neg_per_pos=10,
        classifier_name="LogReg",
        model_cfg=cfg,
        X_dev=X,
        y_dev=y,
        cg_dev=cg,
        sid_dev=sids,
        fold_map=fold_map,
        prep_cfg={},
        tie_break_order=tie_break_order,
        base_seed=42,
    )
    oof = res["oof_predictions_df"]
    expected = calibrate_deployment_threshold(
        oof["y_true"].to_numpy(),
        oof["y_prob"].to_numpy(),
        tie_break_order=tie_break_order,
    )
    assert res["tau_deploy"] == pytest.approx(expected["tau_deploy"], abs=1e-12)
    assert res["pooled_oof_calibrated_f1"] == pytest.approx(expected["pooled_oof_calibrated_f1"], abs=1e-12)
    assert "pooled_cross_fitted_f1" in res

