"""Rigorous adversarial evaluation metrics following itasec.pdf Section 3.6."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score


def compute_evasion_masks(
    y_true: np.ndarray,
    y_pred_clean: np.ndarray,
    y_pred_adv: np.ndarray,
    X_adv: np.ndarray,
    clip_values: tuple[float, float] = (0.0, 1.0),
    tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks (detected_mask, evaded_mask, valid_domain_mask).

    Follows itasec.pdf Equations (5)-(7):
      - detected_mask: attack observations (y == 1) initially detected as Attack (f(x) == 1)
      - valid_domain_mask: perturbed sample x' is finite and within [lo, hi]^d
      - evaded_mask: detected_mask & valid_domain_mask & (f(x') == 0)
    """
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred_clean = np.asarray(y_pred_clean, dtype=np.int8)
    y_pred_adv = np.asarray(y_pred_adv, dtype=np.int8)
    X_adv = np.asarray(X_adv, dtype=np.float64)

    lo, hi = float(clip_values[0]) - tol, float(clip_values[1]) + tol
    finite_mask = np.isfinite(X_adv).all(axis=1)
    bounds_mask = (X_adv >= lo).all(axis=1) & (X_adv <= hi).all(axis=1)
    valid_domain_mask = finite_mask & bounds_mask

    detected_mask = (y_true == 1) & (y_pred_clean == 1)
    evaded_mask = detected_mask & valid_domain_mask & (y_pred_adv == 0)
    return detected_mask, evaded_mask, valid_domain_mask


def compute_asr(detected_mask: np.ndarray, evaded_mask: np.ndarray) -> float:
    """Compute ASR strictly over initially detected attack samples D_{c,a} (itasec.pdf Eq. 7)."""
    detected = np.asarray(detected_mask, dtype=bool)
    evaded = np.asarray(evaded_mask, dtype=bool) & detected
    n_det = int(detected.sum())
    if n_det == 0:
        return float("nan")
    return float(evaded.sum()) / float(n_det)


def compute_delta_f1(
    y_true: np.ndarray,
    y_pred_clean: np.ndarray,
    y_pred_adv: np.ndarray,
) -> dict[str, float]:
    """Compute clean, adversarial, and Delta F1 (both Weighted F1 and Attack F1)."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_pred_clean = np.asarray(y_pred_clean, dtype=np.int8)
    y_pred_adv = np.asarray(y_pred_adv, dtype=np.int8)

    w_clean = float(f1_score(y_true, y_pred_clean, average="weighted", zero_division=0))
    w_adv = float(f1_score(y_true, y_pred_adv, average="weighted", zero_division=0))
    a_clean = float(f1_score(y_true, y_pred_clean, pos_label=1, zero_division=0))
    a_adv = float(f1_score(y_true, y_pred_adv, pos_label=1, zero_division=0))

    return {
        "weighted_f1_clean": w_clean,
        "weighted_f1_adv": w_adv,
        "delta_weighted_f1": w_clean - w_adv,
        "attack_f1_clean": a_clean,
        "attack_f1_adv": a_adv,
        "delta_attack_f1": a_clean - a_adv,
    }


def compute_perturbation_norms(
    X_clean: np.ndarray,
    X_adv: np.ndarray,
    mask: np.ndarray | None = None,
    l0_eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute per-sample and summary L0, L2, L_inf norms and cosine similarity."""
    Xc = np.asarray(X_clean, dtype=np.float64)
    Xa = np.asarray(X_adv, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        Xc = Xc[m]
        Xa = Xa[m]

    if len(Xc) == 0:
        return {
            "count": 0,
            "mean_l0": float("nan"),
            "mean_l2": float("nan"),
            "mean_linf": float("nan"),
            "mean_cosine_sim": float("nan"),
            "l0_per_sample": np.array([], dtype=np.float64),
            "l2_per_sample": np.array([], dtype=np.float64),
            "linf_per_sample": np.array([], dtype=np.float64),
        }

    diff = Xa - Xc
    l0 = (np.abs(diff) > l0_eps).sum(axis=1).astype(np.float64)
    l2 = np.linalg.norm(diff, ord=2, axis=1)
    linf = np.max(np.abs(diff), axis=1)

    norm_c = np.linalg.norm(Xc, axis=1) + 1e-10
    norm_a = np.linalg.norm(Xa, axis=1) + 1e-10
    cos = np.sum(Xc * Xa, axis=1) / (norm_c * norm_a)

    return {
        "count": int(len(Xc)),
        "mean_l0": float(np.mean(l0)),
        "mean_l2": float(np.mean(l2)),
        "mean_linf": float(np.mean(linf)),
        "mean_cosine_sim": float(np.mean(cos)),
        "l0_per_sample": l0,
        "l2_per_sample": l2,
        "linf_per_sample": linf,
    }


def compute_paired_success_timing(
    evaded_processed: np.ndarray,
    times_processed: np.ndarray,
    evaded_refined: np.ndarray,
    times_refined: np.ndarray,
) -> dict[str, float | int]:
    """Compute paired attack execution times strictly over S^succ_{c,a} (itasec.pdf Eq. 13-14)."""
    paired_mask = np.asarray(evaded_processed, dtype=bool) & np.asarray(evaded_refined, dtype=bool)
    n_paired = int(paired_mask.sum())
    if n_paired == 0:
        return {
            "paired_success_count": 0,
            "paired_time_processed_sum_s": float("nan"),
            "paired_time_refined_sum_s": float("nan"),
            "paired_time_processed_mean_s": float("nan"),
            "paired_time_refined_mean_s": float("nan"),
            "delta_time_sum_s": float("nan"),
            "delta_time_pct": float("nan"),
        }

    tp = np.asarray(times_processed, dtype=np.float64)[paired_mask]
    tr = np.asarray(times_refined, dtype=np.float64)[paired_mask]
    sum_p = float(tp.sum())
    sum_r = float(tr.sum())
    delta = sum_p - sum_r
    pct = (100.0 * delta / sum_p) if sum_p > 0 else float("nan")

    return {
        "paired_success_count": n_paired,
        "paired_time_processed_sum_s": sum_p,
        "paired_time_refined_sum_s": sum_r,
        "paired_time_processed_mean_s": float(tp.mean()),
        "paired_time_refined_mean_s": float(tr.mean()),
        "delta_time_sum_s": delta,
        "delta_time_pct": pct,
    }
