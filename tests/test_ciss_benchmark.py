"""Unit, integration, and regression tests for optimized Milestone 3 modules.

Covers:
- Exactness & speed of vectorized select_threshold and compute_threshold_sensitivity
- Dynamic candidate derivation (including Transformer), required-artifact checks,
  and fail-closed split-manifest behavior in diagnostics.py
- Hyperparameter wiring & fair two-stage Transformer grouped ES + full-train refit
- Leakage-safe grouped-CV Grid Search across all 5 architectures
- Grouped Learning Curves with shared preprocessing, fold-specific attack prevalence
  normalization, and heuristic bias-variance labels (no domain-shift claims)
- Statistical assumption auditing, strict fold_id & sample_id pairing verification,
  and zero-retraining full_physical vs refined_physical descriptive comparisons
- Exact Nadeau-Bengio corrected resampled t-test & Holm-Bonferroni correction
- Milestone 3 configuration defaults and sealed final_test enforcement
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import confusion_matrix as sk_confusion_matrix, f1_score, precision_recall_curve

from ml_extension.models.calibration import select_threshold
from ml_extension.models.classifiers import get_classifier
from ml_extension.models.diagnostics import (
    compute_threshold_sensitivity,
    derive_expected_candidates,
    run_diagnostics_pipeline,
    verify_sanity_checks,
)
from ml_extension.models.evaluation import evaluate_candidate_phase_1, evaluate_candidate_phase_2
from ml_extension.models.grid_search import generate_param_grid, run_grid_search
from ml_extension.models.learning_curves import (
    classify_heuristic_bias_variance,
    compute_learning_curves,
    compute_normalized_pr_auc_lift,
    sample_grouped_training_fraction,
)
from ml_extension.models.metrics import compute_comprehensive_metrics
from ml_extension.models.statistical_analysis import (
    audit_chronological_grouped_assumptions,
    audit_repeated_random_assumptions,
    compute_descriptive_paired_differences,
    holm_bonferroni_correction,
    nadeau_bengio_ttest,
    run_chronological_statistical_report,
)


def _make_synthetic_grouped_dev(n_per_group: int = 80, seed: int = 42, attacks_per_group: list[int] | None = None):
    rng = np.random.default_rng(seed)
    cgs = ["CG_A", "CG_B", "CG_C"]
    if attacks_per_group is None:
        attacks_per_group = [10, 10, 10]
    X_list, y_list, cg_list, sid_list = [], [], [], []
    sid_counter = 0
    for cg, n_att in zip(cgs, attacks_per_group):
        X_g = rng.normal(size=(n_per_group, 6))
        y_g = np.zeros(n_per_group, dtype=int)
        y_g[-n_att:] = 1
        X_g[-n_att:, 0] += 1.5
        X_list.append(pd.DataFrame(X_g, columns=[f"F{i}" for i in range(6)]))
        y_list.append(pd.Series(y_g))
        cg_list.append(pd.Series([cg] * n_per_group))
        sid_list.append(pd.Series(range(sid_counter, sid_counter + n_per_group)))
        sid_counter += n_per_group
    X_dev = pd.concat(X_list, ignore_index=True)
    y_dev = pd.concat(y_list, ignore_index=True)
    cg_dev = pd.concat(cg_list, ignore_index=True)
    sid_dev = pd.concat(sid_list, ignore_index=True)
    fold_map = {1: ["CG_A"], 2: ["CG_B"], 3: ["CG_C"]}
    return X_dev, y_dev, cg_dev, sid_dev, fold_map


def _reference_select_threshold(y_true, y_probs, tie_break_order):
    y_true_arr = np.asarray(y_true, dtype=int)
    y_probs_arr = np.asarray(y_probs, dtype=float)
    _, _, thresholds = precision_recall_curve(y_true_arr, y_probs_arr)
    candidates = np.unique(thresholds)
    if candidates.size == 0:
        candidates = np.unique(y_probs_arr)
    candidates = candidates[(candidates >= 0.0) & (candidates <= 1.0)]
    n_pos = int((y_true_arr == 1).sum())
    n_neg = int((y_true_arr == 0).sum())

    best_key = None
    best_tau, best_f1 = 0.5, 0.0
    for tau in candidates:
        preds = (y_probs_arr >= tau).astype(int)
        tp = int(((preds == 1) & (y_true_arr == 1)).sum())
        fp = int(((preds == 1) & (y_true_arr == 0)).sum())
        fn = int(((preds == 0) & (y_true_arr == 1)).sum())
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        fnr = fn / n_pos if n_pos > 0 else 0.0
        fpr = fp / n_neg if n_neg > 0 else 0.0
        key = []
        for crit in tie_break_order:
            if crit == "max_f1":
                key.append(round(f1, 10))
            elif crit == "lower_fnr":
                key.append(-round(fnr, 10))
            elif crit == "lower_fpr":
                key.append(-round(fpr, 10))
            elif crit == "higher_threshold":
                key.append(round(float(tau), 10))
        key_t = tuple(key)
        if best_key is None or key_t > best_key:
            best_key = key_t
            best_tau = float(tau)
            best_f1 = float(f1)
    return best_tau, best_f1


def _reference_threshold_sensitivity(y_true_dev, y_prob_dev, y_true_val, y_prob_val, fc, cn):
    y_true_d = np.asarray(y_true_dev, dtype=int)
    y_prob_d = np.asarray(y_prob_dev, dtype=float)
    y_true_v = np.asarray(y_true_val, dtype=int)
    y_prob_v = np.asarray(y_prob_val, dtype=float)

    unique_probs = np.unique(y_prob_d)
    if len(unique_probs) > 2000:
        candidate_taus = np.quantile(unique_probs, np.linspace(0, 1, 2000))
    else:
        candidate_taus = unique_probs
    candidate_taus = np.unique(np.concatenate([[0.0, 1e-6, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.99, 1.0], candidate_taus]))

    best_f1_val = best_wf1_val = best_bal_val = -1.0
    tau_max_f1 = tau_max_wf1 = tau_max_bal = 0.5
    tau_fpr_001 = tau_fpr_005 = tau_fpr_010 = 1.0
    f001 = f005 = f010 = False

    for tau in candidate_taus:
        preds_d = (y_prob_d >= tau).astype(int)
        f1_d = float(f1_score(y_true_d, preds_d, pos_label=1, zero_division=0))
        wf1_d = float(f1_score(y_true_d, preds_d, average="weighted", zero_division=0))
        cm = sk_confusion_matrix(y_true_d, preds_d, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        bal_d = 0.5 * (tpr + tnr)
        if f1_d > best_f1_val:
            best_f1_val, tau_max_f1 = f1_d, float(tau)
        if wf1_d > best_wf1_val:
            best_wf1_val, tau_max_wf1 = wf1_d, float(tau)
        if bal_d > best_bal_val:
            best_bal_val, tau_max_bal = bal_d, float(tau)
        if fpr <= 0.01 and not f001:
            tau_fpr_001, f001 = float(tau), True
        if fpr <= 0.05 and not f005:
            tau_fpr_005, f005 = float(tau), True
        if fpr <= 0.10 and not f010:
            tau_fpr_010, f010 = float(tau), True

    rules = [
        ("max_attack_f1", tau_max_f1),
        ("max_weighted_f1", tau_max_wf1),
        ("max_balanced_accuracy", tau_max_bal),
        ("max_fpr_0.01", tau_fpr_001),
        ("max_fpr_0.05", tau_fpr_005),
        ("max_fpr_0.10", tau_fpr_010),
    ]
    rows = []
    for rname, tval in rules:
        md = compute_comprehensive_metrics(y_true_d, (y_prob_d >= tval).astype(int), y_prob_d)
        mv = compute_comprehensive_metrics(y_true_v, (y_prob_v >= tval).astype(int), y_prob_v)
        rows.append({
            "feature_config": fc, "classifier": cn, "threshold_rule": rname, "threshold_value": tval,
            "dev_attack_f1": md["attack_f1"], "dev_weighted_f1": md["weighted_f1"],
            "dev_balanced_accuracy": md["balanced_accuracy"], "dev_attack_precision": md["attack_precision"],
            "dev_attack_recall": md["attack_recall"], "dev_fpr": md["fpr"],
            "val_attack_f1": mv["attack_f1"], "val_weighted_f1": mv["weighted_f1"],
            "val_balanced_accuracy": mv["balanced_accuracy"], "val_attack_precision": mv["attack_precision"],
            "val_attack_recall": mv["attack_recall"], "val_fpr": mv["fpr"],
        })
    return rows


def test_vectorized_select_threshold_matches_reference_and_fast():
    rng = np.random.default_rng(123)
    y_true = rng.integers(0, 2, size=400)
    y_probs = np.round(rng.uniform(0.0, 1.0, size=400), 2)
    orders = [
        ("max_f1", "lower_fnr", "lower_fpr", "higher_threshold"),
        ("max_f1", "lower_fpr", "lower_fnr", "higher_threshold"),
        ("max_f1", "higher_threshold", "lower_fnr", "lower_fpr"),
    ]
    for order in orders:
        tau_vec, f1_vec = select_threshold(y_true, y_probs, tie_break_order=order)
        tau_ref, f1_ref = _reference_select_threshold(y_true, y_probs, order)
        assert np.isclose(tau_vec, tau_ref, atol=1e-12)
        assert np.isclose(f1_vec, f1_ref, atol=1e-12)

    y_big = (rng.random(50000) < 0.01).astype(int)
    p_big = rng.random(50000)
    t0 = time.perf_counter()
    tau_big, f1_big = select_threshold(y_big, p_big)
    elapsed = time.perf_counter() - t0
    assert 0.0 <= tau_big <= 1.0
    assert 0.0 <= f1_big <= 1.0
    assert elapsed < 1.0, f"Vectorized select_threshold too slow: {elapsed:.3f}s"


def test_vectorized_compute_threshold_sensitivity_matches_reference_and_fast():
    rng = np.random.default_rng(77)
    yd = (rng.random(600) < 0.05).astype(int)
    pd_scores = rng.random(600)
    yv = (rng.random(250) < 0.05).astype(int)
    pv_scores = rng.random(250)

    vec_rows = compute_threshold_sensitivity(yd, pd_scores, yv, pv_scores, "full_physical", "XGB")
    ref_rows = _reference_threshold_sensitivity(yd, pd_scores, yv, pv_scores, "full_physical", "XGB")
    assert len(vec_rows) == len(ref_rows) == 6
    for r_v, r_r in zip(vec_rows, ref_rows):
        assert r_v["threshold_rule"] == r_r["threshold_rule"]
        for k, val in r_r.items():
            if isinstance(val, float):
                assert np.isclose(r_v[k], val, atol=1e-12), f"Mismatch in {r_v['threshold_rule']}[{k}]"
            else:
                assert r_v[k] == val

    # Full-scale speed check (116,205 dev + 35,540 val rows in < 1.5s vs 47.6s previously)
    yd_full = (rng.random(116205) < 0.0075).astype(int)
    pd_full = rng.random(116205)
    yv_full = (rng.random(35540) < 0.012).astype(int)
    pv_full = rng.random(35540)
    t0 = time.perf_counter()
    full_rows = compute_threshold_sensitivity(yd_full, pd_full, yv_full, pv_full, "full_physical", "LogReg")
    elapsed = time.perf_counter() - t0
    assert len(full_rows) == 6
    assert elapsed < 1.5, f"compute_threshold_sensitivity too slow on full scale: {elapsed:.2f}s"


def _build_configured_run_fixture(tmp_path: Path, include_transformer: bool = True):
    run_dir = tmp_path / "outputs" / "milestone_3" / "run_test"
    run_dir.mkdir(parents=True, exist_ok=True)

    canon_dir = tmp_path / "dataset" / "canonical"
    canon_dir.mkdir(parents=True, exist_ok=True)
    c_path = canon_dir / "ciss_raw_canonical.parquet"
    df_c = pd.DataFrame({
        "sample_id": [101, 102, 103, 104, 201, 202, 999],
        "binary_label": [0, 1, 0, 1, 0, 1, 1],
        "model_eligible": [True] * 7,
    })
    df_c.to_parquet(c_path, index=False)

    splits_root = tmp_path / "dataset" / "splits"
    strat_dir = splits_root / "chronological_grouped_v2"
    strat_dir.mkdir(parents=True, exist_ok=True)
    with open(splits_root / "selected_split_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"freeze_status": "SEALED"}, f)
    df_sp = pd.DataFrame({
        "sample_id": [101, 102, 103, 104, 201, 202, 999],
        "partition": ["development", "development", "development", "development",
                      "attack_validation", "attack_validation", "final_test"],
        "model_eligible": [True] * 7,
        "continuity_group": ["CG1", "CG1", "CG2", "CG2", "CG3", "CG3", "CG4"],
    })
    df_sp.to_csv(strat_dir / "canonical_split.csv", index=False)

    clfs = ["LogReg"] + (["FeatureTokenTransformer"] if include_transformer else [])
    rc = {
        "milestone": 3,
        "model_config": {
            "strategy": "chronological_grouped_v2",
            "feature_configs": ["full_physical"],
            "active_classifiers": ["LogReg"],
            "enable_transformer": include_transformer,
            "allowed_partitions": {
                "phase_1": ["development"],
                "phase_2": ["development", "attack_validation"],
                "forbidden": ["final_test"],
            },
            "classifiers": {"LogReg": {}, "FeatureTokenTransformer": {}},
        },
    }
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(rc, f)

    lb_rows = []
    for idx, cn in enumerate(clfs):
        dev_dir = run_dir / "full_physical" / cn / "development"
        val_dir = run_dir / "full_physical" / cn / "attack_validation"
        dev_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        with open(dev_dir / "deployment_threshold.json", "w", encoding="utf-8") as f:
            json.dump({"tau_deploy": 0.5}, f)
        pd.DataFrame({
            "sample_id": [101, 102, 103, 104],
            "y_true": [0, 1, 0, 1],
            "y_prob": [0.1, 0.9, 0.2, 0.8],
            "y_pred": [0, 1, 0, 1],
        }).to_parquet(dev_dir / "oof_predictions.parquet", index=False)

        fold_1 = dev_dir / "fold_1"
        fold_1.mkdir(parents=True, exist_ok=True)
        with open(fold_1 / "train_sample_ids.json", "w", encoding="utf-8") as f:
            json.dump([101, 102], f)
        with open(fold_1 / "val_sample_ids.json", "w", encoding="utf-8") as f:
            json.dump([103, 104], f)
        with open(fold_1 / "retained_features.json", "w", encoding="utf-8") as f:
            json.dump(["FIT101", "LIT101"], f)

        pd.DataFrame({
            "sample_id": [201, 202],
            "y_true": [0, 1],
            "y_prob": [0.2, 0.85],
            "y_pred": [0, 1],
        }).to_parquet(val_dir / "predictions.parquet", index=False)
        with open(val_dir / "retained_features.json", "w", encoding="utf-8") as f:
            json.dump(["FIT101", "LIT101"], f)

        lb_rows.append({
            "feature_config": "full_physical",
            "classifier_name": cn,
            "cross_fitted_attack_f1": 0.9 - 0.1 * idx,
            "tau_deploy": 0.5,
            "attack_validation_f1": 0.8,
        })
    pd.DataFrame(lb_rows).to_csv(run_dir / "leaderboard.csv", index=False)
    return run_dir, c_path, strat_dir / "canonical_split.csv", splits_root / "selected_split_manifest.json"


def test_diagnostics_derives_transformer_and_requires_all_artifacts(tmp_path: Path):
    run_dir, c_path, _, _ = _build_configured_run_fixture(tmp_path, include_transformer=True)

    cands = derive_expected_candidates(run_dir)
    assert cands == [("full_physical", "LogReg"), ("full_physical", "FeatureTokenTransformer")]

    # Passes when all 2 candidates (including Transformer) and their artifacts exist
    diag_dir = run_diagnostics_pipeline(run_dir, c_path)
    df_sum = pd.read_csv(diag_dir / "diagnostic_summary.csv")
    assert set(df_sum["classifier"]) == {"LogReg", "FeatureTokenTransformer"}
    assert len(df_sum) == 4  # 2 candidates x (dev + attack_validation)

    # Removing Transformer OOF artifact must fail loudly with RuntimeError (never silently skipped!)
    (run_dir / "full_physical" / "FeatureTokenTransformer" / "development" / "oof_predictions.parquet").unlink()
    with pytest.raises(RuntimeError, match="Sanity checks failed"):
        run_diagnostics_pipeline(run_dir, c_path)


def test_diagnostics_fails_closed_when_split_manifest_missing(tmp_path: Path):
    run_dir, c_path, split_csv, sel_manifest = _build_configured_run_fixture(tmp_path, include_transformer=False)

    # 1. Missing selected_split_manifest.json fails closed
    sel_manifest.unlink()
    with pytest.raises(FileNotFoundError, match="selected_split_manifest.json"):
        run_diagnostics_pipeline(run_dir, c_path)

    # Restore selected_split_manifest.json, delete canonical_split.csv -> fails closed (no timestamp fallback!)
    with open(sel_manifest, "w", encoding="utf-8") as f:
        json.dump({"freeze_status": "SEALED"}, f)
    split_csv.unlink()
    with pytest.raises(FileNotFoundError, match="canonical_split.csv"):
        verify_sanity_checks(run_dir, c_path)


def test_generate_param_grid_deterministic():
    grid = generate_param_grid({"max_depth": [3, 6], "C": [0.1, 1.0]})
    assert len(grid) == 4
    assert grid[0] == {"C": 0.1, "max_depth": 3}
    assert grid[-1] == {"C": 1.0, "max_depth": 6}


def test_classifier_hyperparameters_applied():
    lr = get_classifier("LogReg", model_cfg_params={"C": 0.05})
    assert lr.C == 0.05

    dt = get_classifier("DT", model_cfg_params={"max_depth": 7, "min_samples_leaf": 12})
    assert dt.max_depth == 7
    assert dt.min_samples_leaf == 12

    rf = get_classifier("RF", model_cfg_params={"max_depth": 9, "min_samples_leaf": 5})
    assert rf.max_depth == 9
    assert rf.min_samples_leaf == 5

    xgb = get_classifier("XGB", scale_pos_weight=10.0, model_cfg_params={"reg_lambda": 7.5})
    assert xgb.reg_lambda == 7.5


def test_transformer_fair_grouped_es_and_refit():
    X_dev, y_dev, cg_dev, sid_dev, fold_map = _make_synthetic_grouped_dev(n_per_group=80)
    model_cfg = {
        "seed": 42,
        "preprocessing": {"correlation_method": "spearman", "correlation_threshold": 0.95},
        "threshold_calibration": {},
        "classifiers": {
            "LogReg": {"max_iter": 200, "class_weight": "balanced"},
            "FeatureTokenTransformer": {
                "d_model": 16, "n_heads": 2, "n_layers": 1, "dropout": 0.1,
                "lr": 0.001, "batch_size": 32, "max_epochs": 3, "patience": 1,
            },
        },
    }

    res_lr = evaluate_candidate_phase_1(
        {}, model_cfg, "full_physical", "LogReg", X_dev, y_dev, cg_dev, sid_dev, fold_map
    )
    res_tr = evaluate_candidate_phase_1(
        {}, model_cfg, "full_physical", "FeatureTokenTransformer", X_dev, y_dev, cg_dev, sid_dev, fold_map,
        refit_transformer_on_full_train=True,
    )

    for f_lr, f_tr in zip(res_lr["fold_results"], res_tr["fold_results"]):
        assert f_tr["retained_features"] == f_lr["retained_features"]
        assert f_tr["metrics"]["n_train_rows"] == f_lr["metrics"]["n_train_rows"]
        assert 1 <= f_tr["metrics"]["selected_best_epoch"] <= 3
        assert isinstance(f_tr["transformer_history"], dict)
        assert "es_history" in f_tr["transformer_history"]
        assert "refit_history" in f_tr["transformer_history"]

    X_val = X_dev.iloc[:40].copy()
    y_val = y_dev.iloc[:40].copy()
    sid_val = pd.Series(range(9000, 9040))
    cg_val = pd.Series(["CG_VAL"] * 40)
    res2 = evaluate_candidate_phase_2(
        {}, model_cfg, "full_physical", "FeatureTokenTransformer", res_tr["tau_deploy"],
        X_dev, y_dev, X_val, y_val, sid_val, cg_val,
        continuity_group_dev=cg_dev,
        refit_transformer_on_full_train=True,
    )
    assert 1 <= res2["val_metrics"]["selected_best_epoch"] <= 3
    assert res2["val_metrics"]["n_dev_train_rows"] == len(X_dev)


def test_grid_search_all_five_classifiers_synthetic(tmp_path: Path):
    X_dev, y_dev, cg_dev, _, fold_map = _make_synthetic_grouped_dev()
    cfg = {
        "seed": 42,
        "feature_configs": ["full_physical"],
        "active_classifiers": ["LogReg", "DT", "RF", "XGB", "FeatureTokenTransformer"],
        "enable_transformer": True,
        "classifiers": {
            "LogReg": {"max_iter": 200, "class_weight": "balanced"},
            "DT": {"max_depth": 5, "class_weight": "balanced"},
            "RF": {"n_estimators": 5, "class_weight": "balanced", "n_jobs": 1},
            "XGB": {"n_estimators": 5, "max_depth": 3, "n_jobs": 1},
            "FeatureTokenTransformer": {
                "d_model": 16, "n_heads": 2, "n_layers": 1, "dropout": 0.1,
                "lr": 0.001, "batch_size": 32, "max_epochs": 2, "patience": 1,
            },
        },
        "grid_search": {
            "selection_metric": "mean_cv_pr_auc",
            "param_grids": {
                "LogReg": {"C": [0.1, 1.0]},
                "DT": {"max_depth": [3, 5]},
                "RF": {"max_depth": [3]},
                "XGB": {"learning_rate": [0.05, 0.1]},
                "FeatureTokenTransformer": {"dropout": [0.1, 0.2]},
            },
        },
        "preprocessing": {"correlation_method": "spearman", "correlation_threshold": 0.95},
        "threshold_calibration": {},
    }

    res = run_grid_search(cfg, X_dev, y_dev, cg_dev, fold_map, output_dir=tmp_path)
    df = res["results_df"]
    assert len(df) == 9
    assert (df["is_best"].sum()) == 5
    assert (df["evaluation_role"] == "tuning_cv_development").all()
    assert df.loc[df["classifier_name"] == "FeatureTokenTransformer", "mean_selected_epochs"].notna().all()
    assert (tmp_path / "grid_search" / "grid_search_results.csv").exists()
    assert (tmp_path / "grid_search" / "best_hyperparameters.json").exists()


def test_sample_grouped_training_fraction_preserves_groups_and_classes():
    y = np.array([0] * 40 + [1] * 10 + [0] * 40 + [1] * 10)
    cg = np.array(["CG1"] * 50 + ["CG2"] * 50)
    idx = sample_grouped_training_fraction(y, cg, 0.25)
    assert len(idx) > 0
    assert set(cg[idx]) == {"CG1", "CG2"}
    assert set(y[idx]) == {0, 1}
    assert np.all(np.diff(idx) > 0)


def test_learning_curves_fold_specific_prevalence_and_heuristic_labels(tmp_path: Path):
    # Varying attack prevalence across folds: 4/80 (5%), 20/80 (25%), 40/80 (50%)
    X_dev, y_dev, cg_dev, _, fold_map = _make_synthetic_grouped_dev(
        n_per_group=80, attacks_per_group=[4, 20, 40]
    )
    cfg = {
        "seed": 42,
        "feature_configs": ["full_physical"],
        "active_classifiers": ["LogReg", "FeatureTokenTransformer"],
        "enable_transformer": True,
        "classifiers": {
            "LogReg": {"max_iter": 200, "class_weight": "balanced"},
            "FeatureTokenTransformer": {
                "d_model": 16, "n_heads": 2, "n_layers": 1, "dropout": 0.1,
                "lr": 0.001, "batch_size": 32, "max_epochs": 2, "patience": 1,
            },
        },
        "learning_curves": {"fractions": [0.25, 0.5, 1.0], "transformer_max_epochs": 2, "transformer_patience": 1},
        "preprocessing": {"correlation_method": "spearman", "correlation_threshold": 0.95},
        "threshold_calibration": {},
    }
    df_sum = compute_learning_curves(cfg, X_dev, y_dev, cg_dev, fold_map, output_dir=tmp_path)
    assert len(df_sum) == 6

    df_folds = pd.read_csv(tmp_path / "learning_curves" / "learning_curves_per_fold.csv")
    # Distinct fold-specific validation attack prevalences recorded and applied
    assert np.allclose(sorted(df_folds["val_attack_prevalence"].unique()), [0.05, 0.25, 0.50])
    for _, row in df_folds.iterrows():
        expected_lift = compute_normalized_pr_auc_lift(row["val_pr_auc"], row["val_attack_prevalence"])
        assert np.isclose(row["val_pr_auc_norm_lift"], expected_lift, atol=1e-12)

    for (fold_id, frac), grp in df_folds.groupby(["fold_id", "fraction"]):
        assert grp["n_train_samples"].nunique() == 1
        assert grp["retained_features_count"].nunique() == 1

    df_bv = pd.read_csv(tmp_path / "learning_curves" / "bias_variance_interpretation.csv")
    assert df_bv["is_heuristic"].all()
    for lbl in df_bv["heuristic_bias_variance_regime"]:
        assert str(lbl).startswith("heuristic_")
        assert "domain_shift" not in str(lbl)

    assert classify_heuristic_bias_variance(0.02, 0.01, 0.0) == "heuristic_high_bias_underfitting"
    assert classify_heuristic_bias_variance(0.85, 0.05, 0.02) == "heuristic_high_variance_overfitting"
    assert classify_heuristic_bias_variance(0.85, 0.05, 0.0) == "heuristic_high_variance_persistent_gap"
    assert classify_heuristic_bias_variance(0.50, 0.45, 0.01) == "heuristic_moderate_tradeoff"


def _make_fake_p1_candidate(fc: str, cn: str, f1s: list[float], praucs: list[float], n_feats: int = 52):
    fold_specs = [
        (1, list(range(100, 110)), list(range(0, 5)), 2),
        (2, list(range(0, 5)) + list(range(105, 110)), list(range(100, 105)), 1),
        (3, list(range(0, 10)), list(range(105, 110)), 2),
    ]
    fold_results = []
    for (fid, tr_ids, va_ids, att), f1, pr in zip(fold_specs, f1s, praucs):
        fold_results.append({
            "fold_id": fid,
            "train_sample_ids": tr_ids,
            "val_sample_ids": va_ids,
            "metrics": {
                "n_train_rows": len(tr_ids),
                "n_val_rows": len(va_ids),
                "retained_features_count": n_feats,
                "attack_f1": f1,
                "pr_auc": pr,
                "confusion_matrix": {"tp": 1, "fn": att - 1, "fp": 1, "tn": len(va_ids) - att - 1},
            },
        })
    return {
        "feature_config": fc,
        "classifier_name": cn,
        "pooled_oof_calibrated_f1": float(np.mean(f1s)),
        "fold_results": fold_results,
    }


def test_statistical_report_verifies_fold_and_sample_ids_and_feature_comparison(tmp_path: Path):
    train_counts = [82555, 84592, 96945, 103885, 104823]
    val_counts = [35645, 33608, 21255, 14315, 13377]
    attack_counts = [379, 98, 121, 147, 123]

    audit = audit_chronological_grouped_assumptions(train_counts, val_counts, attack_counts)
    assert audit["paired_t_test"]["valid"] is False
    assert audit["nadeau_bengio_corrected_t_test"]["valid"] is False
    assert audit["p_values_computed"] is False

    # Build aligned full_physical & refined_physical candidates across 2 classifiers
    c_lr_full = _make_fake_p1_candidate("full_physical", "LogReg", [0.10, 0.20, 0.15], [0.12, 0.18, 0.14], n_feats=52)
    c_xgb_full = _make_fake_p1_candidate("full_physical", "XGB", [0.20, 0.25, 0.25], [0.22, 0.28, 0.24], n_feats=52)
    c_lr_ref = _make_fake_p1_candidate("refined_physical", "LogReg", [0.12, 0.18, 0.15], [0.13, 0.17, 0.14], n_feats=41)
    # Shuffle fold order on c_xgb_ref to verify fold_id sorting prior to pairing
    c_xgb_ref = _make_fake_p1_candidate("refined_physical", "XGB", [0.18, 0.25, 0.20], [0.20, 0.27, 0.21], n_feats=41)
    c_xgb_ref["fold_results"] = list(reversed(c_xgb_ref["fold_results"]))

    p2 = [
        {"feature_config": "full_physical", "classifier_name": "XGB", "attack_validation_f1": 0.24, "attack_validation_pr_auc": 0.21},
        {"feature_config": "refined_physical", "classifier_name": "XGB", "attack_validation_f1": 0.22, "attack_validation_pr_auc": 0.19},
    ]

    out = run_chronological_statistical_report(
        [c_lr_full, c_xgb_full, c_lr_ref, c_xgb_ref], output_dir=tmp_path, phase_2_results=p2
    )
    assert out["audit"]["fold_and_sample_id_alignment_verified"] is True
    assert (tmp_path / "statistical_analysis" / "statistical_summary.md").exists()
    assert (tmp_path / "statistical_analysis" / "feature_config_paired_differences.csv").exists()

    df_fc = out["feature_config_differences_df"]
    assert len(df_fc) == 4  # 2 classifiers x 2 metrics
    xgb_f1 = df_fc[(df_fc["classifier_name"] == "XGB") & (df_fc["metric"] == "attack_f1")].iloc[0]
    # [0.20-0.18, 0.25-0.25, 0.25-0.20] = [0.02, 0.0, 0.05] -> wins_a=2, ties=1, mean_diff=0.07/3
    assert np.isclose(xgb_f1["mean_diff_a_minus_b"], 0.07 / 3.0)
    assert xgb_f1["wins_a"] == 2 and xgb_f1["ties"] == 1
    assert xgb_f1["attack_validation_a"] == 0.24 and xgb_f1["attack_validation_b"] == 0.22
    assert pd.isna(xgb_f1["p_value"]) and xgb_f1["status"] == "suppressed_assumptions_violated"

    # Corrupt val_sample_ids with same fold size -> must raise ValueError!
    bad_cand = _make_fake_p1_candidate("full_physical", "XGB", [0.2, 0.2, 0.2], [0.2, 0.2, 0.2])
    bad_cand["fold_results"][0]["val_sample_ids"] = [999, 998, 997, 996, 995]
    with pytest.raises(ValueError, match="val_sample_ids do not match"):
        run_chronological_statistical_report([c_lr_full, bad_cand])

    # Corrupt fold_id with same fold size -> must raise ValueError!
    bad_fid = _make_fake_p1_candidate("full_physical", "XGB", [0.2, 0.2, 0.2], [0.2, 0.2, 0.2])
    bad_fid["fold_results"][2]["fold_id"] = 99
    with pytest.raises(ValueError, match="fold_ids .* do not match"):
        run_chronological_statistical_report([c_lr_full, bad_fid])


def test_nadeau_bengio_and_holm_bonferroni_exact():
    audit_ok = audit_repeated_random_assumptions([18748] * 10, [6250] * 10, is_repeated_random_split=True)
    assert audit_ok["nadeau_bengio_corrected_t_test"]["valid"] is True
    assert audit_ok["paired_t_test"]["valid"] is False

    audit_small = audit_repeated_random_assumptions([18748] * 5, [6250] * 5, is_repeated_random_split=True)
    assert audit_small["nadeau_bengio_corrected_t_test"]["valid"] is False

    a = np.array([0.80, 0.82, 0.79, 0.81, 0.83, 0.80, 0.82, 0.81, 0.79, 0.82])
    b = np.array([0.70, 0.71, 0.70, 0.72, 0.71, 0.69, 0.71, 0.70, 0.70, 0.71])
    res = nadeau_bengio_ttest(a, b, n_train=18748, n_test=6250)
    assert res["df"] == 9
    assert res["t_stat"] > 5.0
    assert 0.0 < res["p_value"] < 0.01

    adj, rej = holm_bonferroni_correction([0.001, 0.04, 0.03], alpha=0.05)
    assert np.allclose(adj, [0.003, 0.06, 0.06])
    assert rej == [True, False, False]


def test_milestone3_config_defaults():
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "ciss_benchmark.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert "final_test" in cfg["allowed_partitions"]["forbidden"]
    assert cfg["enable_transformer"] is True
    assert cfg["refit_transformer_on_full_train"] is True
    assert cfg["active_classifiers"] == ["LogReg", "DT", "RF", "XGB", "FeatureTokenTransformer"]
    assert cfg["feature_configs"] == ["full_physical", "refined_physical"]
    assert cfg["learning_curves"]["fractions"] == [0.25, 0.5, 1.0]
    assert cfg["statistical_analysis"]["run_legacy_repeated_comparison"] is False
