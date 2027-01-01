"""Comprehensive IDS classification metrics and subgroup breakdowns."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute imbalance-aware binary IDS metrics (prioritizing Attack F1, Recall, MCC, PR/ROC-AUC)."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred = np.asarray(y_pred, dtype=np.int8)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "overall_acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "attack_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "attack_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "attack_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "normal_precision": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "normal_recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "normal_f1": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
    }

    if y_score is not None and len(np.unique(y_true)) == 2:
        scores = np.asarray(y_score, dtype=np.float64)
        if np.isfinite(scores).all():
            metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
            metrics["pr_auc"] = float(average_precision_score(y_true, scores))

    return metrics


def compute_subgroup_breakdown(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
    meta: pd.DataFrame,
    group_cols: list[str],
) -> list[dict[str, Any]]:
    """Compute per-subtype, per-protocol (GOOSE/SV), and fault-condition metrics."""
    rows: list[dict[str, Any]] = []
    if meta is None or len(meta) == 0:
        return rows

    for col in group_cols:
        if col not in meta.columns:
            continue
        for val in sorted(meta[col].dropna().unique().tolist(), key=str):
            mask = (meta[col] == val).to_numpy()
            if not np.any(mask):
                continue
            yt = y_true[mask]
            yp = y_pred[mask]
            ys = y_score[mask] if y_score is not None else None
            entry: dict[str, Any] = {
                "group_col": col,
                "group_val": str(val),
                "n_samples": int(mask.sum()),
                "n_attack": int((yt == 1).sum()),
                "n_normal": int((yt == 0).sum()),
                "accuracy": float(accuracy_score(yt, yp)),
                "attack_recall": float(recall_score(yt, yp, pos_label=1, zero_division=0))
                if (yt == 1).any()
                else float("nan"),
                "normal_recall": float(recall_score(yt, yp, pos_label=0, zero_division=0))
                if (yt == 0).any()
                else float("nan"),
                "attack_f1": float(f1_score(yt, yp, pos_label=1, zero_division=0))
                if (yt == 1).any()
                else float("nan"),
                "mcc": float(matthews_corrcoef(yt, yp)) if len(np.unique(yt)) == 2 else float("nan"),
                "roc_auc": float(roc_auc_score(yt, ys))
                if (ys is not None and len(np.unique(yt)) == 2 and np.isfinite(ys).all())
                else float("nan"),
                "pr_auc": float(average_precision_score(yt, ys))
                if (ys is not None and len(np.unique(yt)) == 2 and np.isfinite(ys).all())
                else float("nan"),
            }
            rows.append(entry)
    return rows
