"""Threshold calibration module using precision-recall curve exact candidates.

[C1] Supports cross-fitted threshold selection.
[C6] Replaces the 0.01 threshold grid with exact candidates from precision_recall_curve
     or sorted unique probabilities, with deterministic tie-break:
     1. Maximum F1
     2. Lower FNR (fewer missed attacks)
     3. Lower FPR (fewer false alarms)
     4. Higher threshold (more conservative)
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from sklearn.metrics import precision_recall_curve

logger = logging.getLogger(__name__)


def select_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    tie_break_order: Sequence[str] | None = None,
) -> tuple[float, float]:
    """Select optimal decision threshold maximizing Attack-class F1.

    [C6] Replaces the 0.01 threshold grid with exact candidates from precision_recall_curve
         or sorted unique probabilities, supporting configurable deterministic tie-break order [Item 4].

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels (0 = Normal, 1 = Attack).
    y_probs : np.ndarray
        Predicted probabilities for class 1 (Attack).
    tie_break_order : sequence of str, optional
        Order of criteria to break F1 ties. Supported values:
        'max_f1', 'lower_fnr', 'lower_fpr', 'higher_threshold'.

    Returns
    -------
    optimal_threshold : float
        Selected decision threshold.
    optimal_f1 : float
        F1 score achieved at the optimal threshold.
    """
    if tie_break_order is None:
        tie_break_order = ("max_f1", "lower_fnr", "lower_fpr", "higher_threshold")
    tie_break_order = tuple(tie_break_order)
    valid_keys = {"max_f1", "lower_fnr", "lower_fpr", "higher_threshold"}
    if set(tie_break_order) != valid_keys or len(tie_break_order) != 4:
        raise ValueError(
            f"tie_break_order must contain exactly {valid_keys} in some permutation, got {tie_break_order}"
        )

    y_true_raw = np.asarray(y_true)
    y_probs_raw = np.asarray(y_probs)

    # Explicit input validation before casting
    if y_true_raw.size == 0 or y_probs_raw.size == 0:
        raise ValueError("y_true and y_probs must be non-empty arrays.")
    if y_true_raw.shape[0] != y_probs_raw.shape[0]:
        raise ValueError(f"y_true and y_probs must have equal lengths, got {y_true_raw.shape[0]} and {y_probs_raw.shape[0]}.")
    if not np.all(np.isfinite(y_probs_raw)):
        raise ValueError("y_probs contains non-finite values (NaN or Inf).")
    if np.any(y_probs_raw < 0.0) or np.any(y_probs_raw > 1.0):
        raise ValueError("y_probs must be in the range [0, 1].")

    if not np.all(np.isfinite(y_true_raw)):
        raise ValueError("y_true contains non-finite values (NaN or Inf).")
    if not np.all((y_true_raw == 0) | (y_true_raw == 1)):
        raise ValueError(f"y_true labels must be exactly 0 or 1, got {np.unique(y_true_raw)}.")

    y_true_arr = y_true_raw.astype(int)
    y_probs_arr = y_probs_raw.astype(float)

    # Edge case check: if no positive labels
    if (y_true_arr == 1).sum() == 0:
        logger.warning("No positive labels in y_true for threshold selection; defaulting to 0.5")
        return 0.5, 0.0

    # Extract exact candidate thresholds from precision_recall_curve.
    # The calibration protocol uses only the thresholds exposed by the curve,
    # not a fixed grid or ad hoc fallback values.
    _, _, thresholds = precision_recall_curve(y_true_arr, y_probs_arr)
    candidates = np.unique(thresholds)

    # Degenerate case: if the curve exposes no thresholds, fall back to the
    # observed unique probabilities so the selection still remains exact.
    if candidates.size == 0:
        candidates = np.unique(y_probs_arr)

    candidates = candidates[(candidates >= 0.0) & (candidates <= 1.0)]
    if candidates.size == 0:
        candidates = np.array([0.5], dtype=float)

    n_pos = int((y_true_arr == 1).sum())
    n_neg = int((y_true_arr == 0).sum())

    # Exact O(N log N) vectorized evaluation over all candidate thresholds.
    # Produces identical TP/FP/FN/TN, F1, FNR, FPR and tie-breaking to a full loop.
    order = np.argsort(y_probs_arr, kind="mergesort")
    sorted_probs = y_probs_arr[order]
    sorted_y = y_true_arr[order]

    # Suffix sums: cum_pos_right[i] = count of y==1 in sorted_y[i:]
    cum_pos_right = np.empty(len(sorted_y) + 1, dtype=np.int64)
    cum_pos_right[-1] = 0
    cum_pos_right[:-1] = np.cumsum(sorted_y[::-1], dtype=np.int64)[::-1]

    cum_neg_right = np.empty(len(sorted_y) + 1, dtype=np.int64)
    cum_neg_right[-1] = 0
    cum_neg_right[:-1] = np.cumsum((1 - sorted_y)[::-1], dtype=np.int64)[::-1]

    # For each tau, elements at index >= idx satisfy y_probs >= tau
    idxs = np.searchsorted(sorted_probs, candidates, side="left")
    tp = cum_pos_right[idxs].astype(float)
    fp = cum_neg_right[idxs].astype(float)
    fn = float(n_pos) - tp

    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0.0, (2.0 * tp) / denom, 0.0)
    fnr = fn / float(n_pos) if n_pos > 0 else np.zeros_like(tp)
    fpr = fp / float(n_neg) if n_neg > 0 else np.zeros_like(fp)

    # Lexicographic argmax matching tie_break_order (np.lexsort sorts ascending
    # with the last key as primary, so [-1] gives the exact maximum tuple).
    key_map = {
        "max_f1": np.round(f1, 10),
        "lower_fnr": -np.round(fnr, 10),
        "lower_fpr": -np.round(fpr, 10),
        "higher_threshold": np.round(candidates, 10),
    }
    lex_keys = tuple(key_map[crit] for crit in reversed(tie_break_order))
    best_idx = int(np.lexsort(lex_keys)[-1])

    best_thresh = float(candidates[best_idx])
    best_f1 = float(f1[best_idx])
    best_fnr = float(fnr[best_idx])
    best_fpr = float(fpr[best_idx])

    logger.debug(
        "Selected threshold tau=%.6f (F1=%.6f, FNR=%.6f, FPR=%.6f) from %d candidates",
        best_thresh, best_f1, best_fnr, best_fpr, len(candidates)
    )
    return best_thresh, best_f1


def calibrate_deployment_threshold(
    oof_y_true: np.ndarray,
    oof_y_probs: np.ndarray,
    tie_break_order: Sequence[str] | None = None,
) -> dict[str, float | int]:
    """Select true deployment threshold strictly from development out-of-fold probabilities.

    Must not use attack_validation or final_test data.

    Parameters
    ----------
    oof_y_true : np.ndarray
        True binary labels from development out-of-fold predictions.
    oof_y_probs : np.ndarray
        Predicted probabilities for class 1 (Attack) from development out-of-fold predictions.
    tie_break_order : sequence of str, optional
        Order of criteria to break F1 ties.

    Returns
    -------
    dict
        Metadata containing:
        - 'tau_deploy': frozen decision threshold
        - 'pooled_oof_calibrated_f1': exact F1 score achieved across pooled OOF predictions
        - 'n_samples': number of development OOF samples used for calibration
        - 'n_positive_samples': number of positive attack samples in development OOF
    """
    tau_deploy, pooled_f1 = select_threshold(oof_y_true, oof_y_probs, tie_break_order=tie_break_order)
    oof_y_true_arr = np.asarray(oof_y_true, dtype=int)
    return {
        "tau_deploy": float(tau_deploy),
        "pooled_oof_calibrated_f1": float(pooled_f1),
        "n_samples": int(oof_y_true_arr.shape[0]),
        "n_positive_samples": int((oof_y_true_arr == 1).sum()),
    }

