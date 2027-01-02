"""Comprehensive classification metrics and fold-level aggregation.

[C7] Does not compute bootstrap 95% confidence intervals from five folds.
     Reports all fold values plus mean, standard deviation, median, minimum,
     and maximum across folds.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix as sk_confusion_matrix,
    f1_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
) -> dict[str, Any]:
    """Compute primary and secondary evaluation metrics for binary classification.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels (0 = Normal, 1 = Attack).
    y_pred : np.ndarray
        Predicted binary labels at a chosen threshold.
    y_probs : np.ndarray
        Predicted probabilities for class 1 (Attack).

    Returns
    -------
    dict
        Comprehensive metrics dictionary.
    """
    y_true_raw = np.asarray(y_true)
    y_pred_raw = np.asarray(y_pred)
    y_probs_raw = np.asarray(y_probs)

    if y_true_raw.size == 0 or y_pred_raw.size == 0 or y_probs_raw.size == 0:
        raise ValueError("y_true, y_pred, and y_probs must be non-empty arrays.")
    if not (y_true_raw.shape[0] == y_pred_raw.shape[0] == y_probs_raw.shape[0]):
        raise ValueError(f"y_true, y_pred, and y_probs must have equal lengths, got {y_true_raw.shape[0]}, {y_pred_raw.shape[0]}, and {y_probs_raw.shape[0]}.")
    if not np.all(np.isfinite(y_probs_raw)):
        raise ValueError("y_probs contains non-finite values (NaN or Inf).")
    if np.any(y_probs_raw < 0.0) or np.any(y_probs_raw > 1.0):
        raise ValueError("y_probs must be in the range [0, 1].")

    if not np.all(np.isfinite(y_true_raw)) or not np.all(np.isfinite(y_pred_raw)):
        raise ValueError("y_true and y_pred contain non-finite values (NaN or Inf).")
    if not np.all((y_true_raw == 0) | (y_true_raw == 1)):
        raise ValueError(f"y_true labels must be exactly 0 or 1, got {np.unique(y_true_raw)}.")
    if not np.all((y_pred_raw == 0) | (y_pred_raw == 1)):
        raise ValueError(f"y_pred labels must be exactly 0 or 1, got {np.unique(y_pred_raw)}.")

    y_true_arr = y_true_raw.astype(int)
    y_pred_arr = y_pred_raw.astype(int)
    y_probs_arr = y_probs_raw.astype(float)

    n_pos = int((y_true_arr == 1).sum())
    n_neg = int((y_true_arr == 0).sum())

    # Confusion matrix: [TN, FP, FN, TP]
    cm = sk_confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    # Primary metric: attack_f1 (binary F1 for class 1)
    attack_f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))

    # Secondary metrics
    attack_precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    attack_recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    tpr = attack_recall
    tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    balanced_accuracy = float(0.5 * (tpr + tnr))
    total_samples = tp + tn + fp + fn
    accuracy = float((tp + tn) / total_samples) if total_samples > 0 else 0.0

    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))

    # PR-AUC and ROC-AUC (only defined if both classes are present)
    if n_pos > 0 and n_neg > 0:
        pr_auc = float(average_precision_score(y_true_arr, y_probs_arr))
        try:
            roc_auc = float(roc_auc_score(y_true_arr, y_probs_arr))
        except ValueError:
            roc_auc = 0.5
    elif n_pos > 0:
        pr_auc = 1.0
        roc_auc = 0.5
    else:
        pr_auc = 0.0
        roc_auc = 0.5

    return {
        "attack_f1": attack_f1,
        "pr_auc": pr_auc,
        "attack_precision": attack_precision,
        "attack_recall": attack_recall,
        "fnr": fnr,
        "fpr": fpr,
        "balanced_accuracy": balanced_accuracy,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def aggregate_fold_metrics(fold_metrics_list: list[dict[str, Any]]) -> dict[str, Any]:
    """[C7] Aggregate metrics across folds: reports all fold values plus summary statistics.

    Does NOT compute bootstrap 95% confidence intervals from five folds.
    Computes: mean, std (sample std, ddof=1), median, min, max.
    """
    if not fold_metrics_list:
        return {}

    n_folds = len(fold_metrics_list)
    keys_numeric = [
        "attack_f1", "pr_auc", "attack_precision", "attack_recall",
        "fnr", "fpr", "balanced_accuracy", "accuracy", "macro_f1", "weighted_f1", "roc_auc"
    ]

    agg: dict[str, Any] = {
        "n_folds": n_folds,
        "metrics": {},
    }

    for key in keys_numeric:
        vals = [float(fm[key]) for fm in fold_metrics_list if key in fm]
        if not vals:
            continue
        arr = np.array(vals, dtype=float)
        agg["metrics"][key] = {
            "fold_values": vals,
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    # Aggregate confusion matrices by summing across folds
    cm_sum = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    for fm in fold_metrics_list:
        cm = fm.get("confusion_matrix", {})
        for k in cm_sum:
            cm_sum[k] += int(cm.get(k, 0))
    agg["total_confusion_matrix"] = cm_sum

    return agg
