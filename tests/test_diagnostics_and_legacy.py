"""Unit and integration tests for Milestone 2 diagnostic reporting and legacy protocol extension."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_extension.models.diagnostics import (
    classify_behavior,
    compute_threshold_sensitivity,
    generate_adversarial_schema,
    generate_curves_and_distributions,
    verify_sanity_checks,
)


def test_classify_behavior_precedence():
    """Verify strict behavior classification precedence rules."""
    # 1. Alarm-all overrides weakly discriminative
    res = classify_behavior(
        predicted_positive_rate=0.95,
        fpr=0.92,
        attack_recall=0.95,
        pr_auc=0.01,
        roc_auc=0.50,
        attack_base_rate=0.01,
    )
    assert res == "alarm-all"

    # 2. Miss-all overrides weakly discriminative
    res = classify_behavior(
        predicted_positive_rate=0.005,
        fpr=0.001,
        attack_recall=0.02,
        pr_auc=0.01,
        roc_auc=0.50,
        attack_base_rate=0.01,
    )
    assert res == "miss-all"

    # 3. Weakly discriminative check
    res = classify_behavior(
        predicted_positive_rate=0.05,
        fpr=0.04,
        attack_recall=0.20,
        pr_auc=0.011,  # near base rate 0.01
        roc_auc=0.51,  # near 0.50
        attack_base_rate=0.01,
    )
    assert res == "weakly_discriminative"

    # 4. Meaningfully discriminative
    res = classify_behavior(
        predicted_positive_rate=0.05,
        fpr=0.01,
        attack_recall=0.80,
        pr_auc=0.45,
        roc_auc=0.92,
        attack_base_rate=0.01,
    )
    assert res == "meaningfully_discriminative"


def test_compute_threshold_sensitivity():
    """Verify threshold sensitivity analysis on synthetic OOF predictions."""
    y_true_dev = np.array([0] * 90 + [1] * 10)
    y_prob_dev = np.concatenate([np.linspace(0.01, 0.2, 90), np.linspace(0.6, 0.99, 10)])
    y_true_val = np.array([0] * 45 + [1] * 5)
    y_prob_val = np.concatenate([np.linspace(0.01, 0.3, 45), np.linspace(0.5, 0.95, 5)])

    rows = compute_threshold_sensitivity(
        y_true_dev, y_prob_dev, y_true_val, y_prob_val,
        feature_config="full_physical", classifier_name="LogReg"
    )

    assert len(rows) == 6
    rules = [r["threshold_rule"] for r in rows]
    assert "max_attack_f1" in rules
    assert "max_weighted_f1" in rules
    assert "max_balanced_accuracy" in rules
    assert "max_fpr_0.01" in rules
    assert "max_fpr_0.05" in rules
    assert "max_fpr_0.10" in rules

    for r in rows:
        assert r["dev_fpr"] <= 1.0
        assert r["val_attack_f1"] >= 0.0


def test_generate_curves_and_distributions(tmp_path: Path):
    """Verify PR/ROC curve and score distribution generation (both CSV and PNG)."""
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.8, 0.9])

    generate_curves_and_distributions(
        y_true, y_prob, split_name="development",
        feature_config="full_physical", classifier_name="DT",
        output_dir=tmp_path
    )

    curves_dir = tmp_path / "curves"
    scores_dir = tmp_path / "score_distributions"

    prefix = "full_physical_DT_development"
    assert (curves_dir / f"pr_curve_{prefix}.csv").exists()
    assert (curves_dir / f"pr_curve_{prefix}.png").exists()
    assert (curves_dir / f"roc_curve_{prefix}.csv").exists()
    assert (curves_dir / f"roc_curve_{prefix}.png").exists()
    assert (scores_dir / f"score_dist_{prefix}.csv").exists()
    assert (scores_dir / f"score_dist_{prefix}.png").exists()


def test_generate_adversarial_schema(tmp_path: Path):
    """Verify exact 15-column adversarial schema template."""
    schema_path = generate_adversarial_schema(tmp_path)
    assert schema_path.exists()

    df = pd.read_csv(schema_path)
    expected_headers = [
        "Model", "Feature_Config", "Attack", "F1_clean", "F1_adv", "Drop",
        "Attack_Time_seconds", "Similarity", "ASR", "n_attempted", "n_successful",
        "mean_l0", "mean_l2", "mean_linf", "mean_queries"
    ]
    assert list(df.columns) == expected_headers


def _setup_clean_run(tmp_path: Path) -> tuple[Path, Path, list[tuple[str, str]]]:
    """Helper to set up a clean simulated run structure for sanity check testing."""
    run_dir = tmp_path / "run_test"
    run_dir.mkdir(exist_ok=True)

    df_c = pd.DataFrame({
        "sample_id": [101, 102, 103, 104, 999],
        "timestamp_raw": [
            "2020-07-28 10:00:00", "2020-07-28 10:01:00",
            "2020-07-28 10:02:00", "2020-07-28 10:03:00",
            "2020-08-05 12:00:00"  # final_test sample
        ],
        "binary_label": [0, 1, 0, 1, 1],
        "model_eligible": [True, True, True, True, True],
    })
    c_path = tmp_path / "ciss_raw_canonical.parquet"
    df_c.to_parquet(c_path, index=False)

    # Create canonical split CSV matching expectation with continuity_group [Item 2]
    splits_dir = tmp_path / "splits" / "chronological_grouped_v2"
    splits_dir.mkdir(parents=True, exist_ok=True)
    df_sp = pd.DataFrame({
        "sample_id": [101, 102, 103, 104, 999],
        "partition": ["development", "development", "development", "development", "final_test"],
        "model_eligible": [True, True, True, True, True],
        "continuity_group": ["CG1", "CG1", "CG2", "CG2", "CG3"],
    })
    df_sp.to_csv(splits_dir / "canonical_split.csv", index=False)

    cand_dir = run_dir / "full_physical" / "LogReg" / "development"
    cand_dir.mkdir(parents=True, exist_ok=True)

    with open(cand_dir / "deployment_threshold.json", "w", encoding="utf-8") as f:
        json.dump({"tau_deploy": 0.5}, f)

    df_lb = pd.DataFrame([{
        "feature_config": "full_physical",
        "classifier_name": "LogReg",
        "cross_fitted_attack_f1": 0.8,
        "tau_deploy": 0.5,
    }])
    df_lb.to_csv(run_dir / "leaderboard.csv", index=False)

    # Exact dev samples: 101, 102, 103, 104
    df_oof = pd.DataFrame({
        "sample_id": [101, 102, 103, 104],
        "y_true": [0, 1, 0, 1],
        "y_prob": [0.1, 0.9, 0.2, 0.8],
        "y_pred": [0, 1, 0, 1],
    })
    df_oof.to_parquet(cand_dir / "oof_predictions.parquet", index=False)

    fold_0 = cand_dir / "fold_0"
    fold_0.mkdir(parents=True, exist_ok=True)
    with open(fold_0 / "train_sample_ids.json", "w", encoding="utf-8") as f:
        json.dump([101, 102], f)
    with open(fold_0 / "val_sample_ids.json", "w", encoding="utf-8") as f:
        json.dump([103, 104], f)
    with open(fold_0 / "retained_features.json", "w", encoding="utf-8") as f:
        json.dump(["FIT101", "LIT101"], f)

    return run_dir, c_path, [("full_physical", "LogReg")]


def test_verify_sanity_checks_pass(tmp_path: Path):
    """Verify sanity checks pass on clean simulated run structure."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["all_passed"] is True
    assert report["checks"]["check_1_one_oof_prediction_per_dev_sample"]["passed"] is True
    assert report["checks"]["check_2_canonical_label_and_prediction_alignment"]["passed"] is True
    assert report["checks"]["check_3_zero_final_test_leakage"]["passed"] is True
    assert report["checks"]["check_4_zero_continuity_group_overlap"]["passed"] is True
    assert report["checks"]["check_5_every_fold_has_attack_rows"]["passed"] is True
    assert report["checks"]["check_6_retained_features_contain_no_metadata_or_leakage"]["passed"] is True
    assert report["checks"]["check_7_attack_validation_not_used_for_selection_or_ranking"]["passed"] is True


def test_verify_sanity_checks_fail_on_missing_or_duplicate_oof(tmp_path: Path):
    """Verify check 1 fails when an OOF sample is missing or duplicated."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)
    cand_dir = run_dir / "full_physical" / "LogReg" / "development"

    # Missing sample 104
    df_missing = pd.DataFrame({
        "sample_id": [101, 102, 103],
        "y_true": [0, 1, 0],
        "y_prob": [0.1, 0.9, 0.2],
        "y_pred": [0, 1, 0],
    })
    df_missing.to_parquet(cand_dir / "oof_predictions.parquet", index=False)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_1_one_oof_prediction_per_dev_sample"]["passed"] is False
    assert report["all_passed"] is False

    # Duplicate sample 101
    df_dup = pd.DataFrame({
        "sample_id": [101, 101, 102, 103, 104],
        "y_true": [0, 0, 1, 0, 1],
        "y_prob": [0.1, 0.1, 0.9, 0.2, 0.8],
        "y_pred": [0, 0, 1, 0, 1],
    })
    df_dup.to_parquet(cand_dir / "oof_predictions.parquet", index=False)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_1_one_oof_prediction_per_dev_sample"]["passed"] is False
    assert report["all_passed"] is False


def test_verify_sanity_checks_fail_on_label_mismatch(tmp_path: Path):
    """Verify check 2 fails when y_true does not match canonical binary_label."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)
    cand_dir = run_dir / "full_physical" / "LogReg" / "development"

    # Mismatch for sample 102 (true=1, corrupted=0)
    df_bad = pd.DataFrame({
        "sample_id": [101, 102, 103, 104],
        "y_true": [0, 0, 0, 1],
        "y_prob": [0.1, 0.1, 0.2, 0.8],
        "y_pred": [0, 0, 0, 1],
    })
    df_bad.to_parquet(cand_dir / "oof_predictions.parquet", index=False)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_2_canonical_label_and_prediction_alignment"]["passed"] is False
    assert report["all_passed"] is False


def test_verify_sanity_checks_fail_on_final_test_leakage(tmp_path: Path):
    """Verify check 3 fails when final_test sample ID 999 appears in OOF or fold JSON."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)
    cand_dir = run_dir / "full_physical" / "LogReg" / "development"

    # Leak final_test ID 999 into OOF parquet
    df_leak = pd.DataFrame({
        "sample_id": [101, 102, 103, 104, 999],
        "y_true": [0, 1, 0, 1, 1],
        "y_prob": [0.1, 0.9, 0.2, 0.8, 0.9],
        "y_pred": [0, 1, 0, 1, 1],
    })
    df_leak.to_parquet(cand_dir / "oof_predictions.parquet", index=False)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_3_zero_final_test_leakage"]["passed"] is False
    assert report["all_passed"] is False


def test_verify_sanity_checks_fail_on_fold_overlap_and_no_attack(tmp_path: Path):
    """Verify check 4 and 5 fail when fold train/val overlap or have zero attack rows."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)
    fold_0 = run_dir / "full_physical" / "LogReg" / "development" / "fold_0"

    # Overlap sample 102 between train and val
    with open(fold_0 / "train_sample_ids.json", "w", encoding="utf-8") as f:
        json.dump([101, 102], f)
    with open(fold_0 / "val_sample_ids.json", "w", encoding="utf-8") as f:
        json.dump([102, 104], f)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_4_zero_continuity_group_overlap"]["passed"] is False

    # Zero attack rows in train (only normal sample 101 and 103)
    with open(fold_0 / "train_sample_ids.json", "w", encoding="utf-8") as f:
        json.dump([101, 103], f)
    with open(fold_0 / "val_sample_ids.json", "w", encoding="utf-8") as f:
        json.dump([102, 104], f)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_5_every_fold_has_attack_rows"]["passed"] is False


def test_verify_sanity_checks_fail_on_forbidden_feature(tmp_path: Path):
    """Verify check 6 fails when a forbidden column appears in retained_features.json."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)
    fold_0 = run_dir / "full_physical" / "LogReg" / "development" / "fold_0"

    with open(fold_0 / "retained_features.json", "w", encoding="utf-8") as f:
        json.dump(["FIT101", "P1SA1", "timestamp_raw"], f)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_6_retained_features_contain_no_metadata_or_leakage"]["passed"] is False
    assert report["all_passed"] is False


def test_verify_sanity_checks_fail_on_tau_deploy_mismatch_or_missing(tmp_path: Path):
    """Verify check 7 fails when leaderboard tau_deploy mismatches or threshold file is missing."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)

    # Mismatch tau_deploy (0.9 vs 0.5) using classifier_name column
    df_lb = pd.DataFrame([{
        "feature_config": "full_physical",
        "classifier_name": "LogReg",
        "cross_fitted_attack_f1": 0.8,
        "tau_deploy": 0.9,
    }])
    df_lb.to_csv(run_dir / "leaderboard.csv", index=False)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_7_attack_validation_not_used_for_selection_or_ranking"]["passed"] is False
    assert report["all_passed"] is False

    # Missing deployment_threshold.json
    dev_tau_path = run_dir / "full_physical" / "LogReg" / "development" / "deployment_threshold.json"
    dev_tau_path.unlink()
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_7_attack_validation_not_used_for_selection_or_ranking"]["passed"] is False
    assert report["all_passed"] is False


def test_verify_sanity_checks_fail_on_continuity_group_disjointness(tmp_path: Path):
    """Verify check 4 fails when sample IDs are disjoint but belong to the same continuity group."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)
    fold_0 = run_dir / "full_physical" / "LogReg" / "development" / "fold_0"

    # Both 101 and 102 belong to CG1 in canonical_split.csv
    with open(fold_0 / "train_sample_ids.json", "w", encoding="utf-8") as f:
        json.dump([101], f)
    with open(fold_0 / "val_sample_ids.json", "w", encoding="utf-8") as f:
        json.dump([102], f)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_4_zero_continuity_group_overlap"]["passed"] is False
    assert report["all_passed"] is False


def test_verify_sanity_checks_fail_on_direct_leakage_feature(tmp_path: Path):
    """Verify check 6 fails when direct leakage column (Attack Id or Intent) appears in retained_features."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)
    fold_0 = run_dir / "full_physical" / "LogReg" / "development" / "fold_0"

    with open(fold_0 / "retained_features.json", "w", encoding="utf-8") as f:
        json.dump(["FIT101", "Attack Id"], f)
    report = verify_sanity_checks(run_dir, c_path, candidates)
    assert report["checks"]["check_6_retained_features_contain_no_metadata_or_leakage"]["passed"] is False
    assert report["all_passed"] is False


def test_run_diagnostics_pipeline_raises_runtime_error_on_failure(tmp_path: Path):
    """Verify run_diagnostics_pipeline fails loudly with RuntimeError when check fails."""
    run_dir, c_path, candidates = _setup_clean_run(tmp_path)
    fold_0 = run_dir / "full_physical" / "LogReg" / "development" / "fold_0"

    with open(fold_0 / "retained_features.json", "w", encoding="utf-8") as f:
        json.dump(["FIT101", "Attack Id"], f)

    from ml_extension.models.diagnostics import run_diagnostics_pipeline
    import pytest
    with pytest.raises(RuntimeError, match="Sanity checks failed"):
        run_diagnostics_pipeline(run_dir, c_path)
