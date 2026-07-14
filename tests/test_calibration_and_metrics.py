"""Tests for ml_extension.models.calibration and metrics ([C1] [C6] [C7] [C10]).

Verifies precision_recall_curve exact candidates, deterministic tie-breaking,
comprehensive metrics dict, and summary statistics without bootstrap CI.
"""

import pytest
import numpy as np
from sklearn.metrics import precision_recall_curve
from ml_extension.models.calibration import calibrate_deployment_threshold, select_threshold
from ml_extension.models.metrics import compute_comprehensive_metrics, aggregate_fold_metrics


def test_threshold_selection_real_tiebreak():
    """Verify exact real tie-breaking case where F1 is equal across thresholds.

    For example:
    y_true = [1, 0, 0, 1]
    y_probs = [0.1, 0.3666666667, 0.6333333333, 0.9]
    tau=0.1 and tau=0.9 both give F1=2/3, but tau=0.1 must win because it has lower FNR.
    """
    y_true = np.array([1, 0, 0, 1])
    y_probs = np.array([0.1, 0.3666666667, 0.6333333333, 0.9])
    tau, f1 = select_threshold(y_true, y_probs)
    # Both tau=0.1 and tau=0.9 give F1=2/3 (0.6666666667).
    # At tau=0.1, preds=[1, 1, 1, 1] -> TP=2, FN=0 -> FNR=0.0
    # At tau=0.9, preds=[0, 0, 0, 1] -> TP=1, FN=1 -> FNR=0.5
    # Lower FNR must win -> tau=0.1
    assert np.isclose(tau, 0.1), f"Expected tau=0.1 due to lower FNR tie-break, got {tau}"
    assert np.isclose(f1, 2.0 / 3.0), f"Expected F1=2/3, got {f1}"


def test_select_threshold_input_validation_and_edge_cases():
    """Verify input validations and edge cases (no pos, all pos, invalid labels, NaN/inf, mismatch, empty)."""
    # 1. Empty arrays
    with pytest.raises(ValueError, match="non-empty arrays"):
        select_threshold(np.array([]), np.array([]))

    # 2. Mismatched lengths
    with pytest.raises(ValueError, match="equal lengths"):
        select_threshold(np.array([0, 1]), np.array([0.5]))

    # 3. NaN / inf probabilities
    with pytest.raises(ValueError, match="non-finite values"):
        select_threshold(np.array([0, 1]), np.array([0.5, np.nan]))
    with pytest.raises(ValueError, match="non-finite values"):
        select_threshold(np.array([0, 1]), np.array([0.5, np.inf]))

    # 4. Probabilities out of range [0, 1]
    with pytest.raises(ValueError, match="in the range \\[0, 1\\]"):
        select_threshold(np.array([0, 1]), np.array([-0.1, 0.5]))
    with pytest.raises(ValueError, match="in the range \\[0, 1\\]"):
        select_threshold(np.array([0, 1]), np.array([0.5, 1.2]))

    # 5. Invalid labels (not exactly 0 or 1, or floats like 0.2/1.9)
    with pytest.raises(ValueError, match="labels must be exactly 0 or 1"):
        select_threshold(np.array([0, 2]), np.array([0.3, 0.8]))
    with pytest.raises(ValueError, match="labels must be exactly 0 or 1"):
        select_threshold(np.array([0.2, 1.9]), np.array([0.3, 0.8]))

    # 6. No positive labels -> warning and fallback to 0.5
    tau, f1 = select_threshold(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert tau == 0.5
    assert f1 == 0.0

    # 7. All positive labels -> should select threshold giving F1=1.0 and FNR=0.0
    tau, f1 = select_threshold(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.8]))
    assert np.isclose(f1, 1.0)
    assert tau <= 0.2


def test_calibrate_deployment_threshold():
    """Verify strictly cross-fitted deployment calibration returning exact required keys and values."""
    oof_y_true = np.array([0, 0, 1, 1])
    oof_y_probs = np.array([0.1, 0.2, 0.8, 0.9])
    res = calibrate_deployment_threshold(oof_y_true, oof_y_probs)
    assert res == {
        "tau_deploy": 0.8,
        "pooled_oof_calibrated_f1": 1.0,
        "n_samples": 4,
        "n_positive_samples": 2,
    }


def test_compute_comprehensive_metrics_input_validation():
    """Verify compute_comprehensive_metrics rejects invalid inputs without integer casting first."""
    # 1. Empty arrays
    with pytest.raises(ValueError, match="non-empty arrays"):
        compute_comprehensive_metrics(np.array([]), np.array([]), np.array([]))

    # 2. Mismatched lengths
    with pytest.raises(ValueError, match="equal lengths"):
        compute_comprehensive_metrics(np.array([0, 1]), np.array([0, 1, 0]), np.array([0.5, 0.6]))

    # 3. NaN / inf probabilities
    with pytest.raises(ValueError, match="non-finite values"):
        compute_comprehensive_metrics(np.array([0, 1]), np.array([0, 1]), np.array([0.5, np.nan]))

    # 4. Probabilities out of range [0, 1]
    with pytest.raises(ValueError, match="in the range \\[0, 1\\]"):
        compute_comprehensive_metrics(np.array([0, 1]), np.array([0, 1]), np.array([-0.1, 0.5]))

    # 5. Invalid float labels before int casting (e.g. 0.2, 1.9)
    with pytest.raises(ValueError, match="y_true labels must be exactly 0 or 1"):
        compute_comprehensive_metrics(np.array([0.2, 1.9]), np.array([0, 1]), np.array([0.3, 0.8]))
    with pytest.raises(ValueError, match="y_pred labels must be exactly 0 or 1"):
        compute_comprehensive_metrics(np.array([0, 1]), np.array([0.2, 1.9]), np.array([0.3, 0.8]))


def test_compute_comprehensive_metrics_complete_key_set():
    """Verify exactly computed 2x2 confusion matrix and the complete required metrics key set."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_probs = np.array([0.1, 0.7, 0.3, 0.9])

    metrics = compute_comprehensive_metrics(y_true, y_pred, y_probs)
    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}

    required_keys = {
        "attack_precision", "attack_recall", "attack_f1", "pr_auc", "roc_auc",
        "macro_f1", "weighted_f1", "balanced_accuracy", "accuracy",
        "fpr", "fnr", "confusion_matrix"
    }
    assert set(metrics.keys()) == required_keys, f"Missing or unexpected metric keys: {set(metrics.keys()) ^ required_keys}"
    assert np.isclose(metrics["attack_f1"], 0.5)
    assert np.isclose(metrics["accuracy"], 0.5)


def test_aggregate_fold_metrics_no_bootstrap_and_exact_stats():
    """Verify fold metrics aggregation computes mean, std, median, min, max without bootstrap CI."""
    folds = [
        {
            "attack_f1": 0.80, "pr_auc": 0.85, "attack_precision": 0.80, "attack_recall": 0.80,
            "fnr": 0.20, "fpr": 0.10, "balanced_accuracy": 0.85, "accuracy": 0.85,
            "macro_f1": 0.82, "weighted_f1": 0.83, "roc_auc": 0.90,
            "confusion_matrix": {"tn": 10, "fp": 1, "fn": 2, "tp": 8}
        },
        {
            "attack_f1": 0.90, "pr_auc": 0.95, "attack_precision": 0.90, "attack_recall": 0.90,
            "fnr": 0.10, "fpr": 0.05, "balanced_accuracy": 0.92, "accuracy": 0.92,
            "macro_f1": 0.91, "weighted_f1": 0.92, "roc_auc": 0.96,
            "confusion_matrix": {"tn": 11, "fp": 0, "fn": 1, "tp": 9}
        },
    ]
    agg = aggregate_fold_metrics(folds)
    assert agg["n_folds"] == 2
    assert agg["total_confusion_matrix"] == {"tn": 21, "fp": 1, "fn": 3, "tp": 17}

    for key in ["attack_f1", "pr_auc", "attack_precision", "attack_recall", "fnr", "fpr", "balanced_accuracy", "accuracy", "macro_f1", "weighted_f1", "roc_auc"]:
        stats = agg["metrics"][key]
        assert set(stats.keys()) == {"fold_values", "mean", "std", "median", "min", "max"}
        assert "bootstrap_ci" not in stats
        assert "ci_lower" not in stats
        assert "ci_upper" not in stats

    assert np.isclose(agg["metrics"]["attack_f1"]["mean"], 0.85)
    assert np.isclose(agg["metrics"]["attack_f1"]["min"], 0.80)
    assert np.isclose(agg["metrics"]["attack_f1"]["max"], 0.90)

