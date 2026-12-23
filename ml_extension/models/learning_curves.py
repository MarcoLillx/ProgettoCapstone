"""Leakage-safe grouped Learning Curve analysis for Milestone 3.

Evaluates training vs. outer-validation performance across increasing training
fractions strictly within `development` grouped CV folds, characterizing the
bias-variance trade-off of each architecture without touching `attack_validation`
or `final_test`.

Key design properties:
- Preprocessing (`FoldLocalPreprocessor`) is fitted ONCE per `(feature_config,
  fold, fraction)` and shared identically across all 5 architectures.
- `FeatureTokenTransformer` uses grouped early stopping inside the training
  subset to pick `best_epoch_`, then refits on 100% of that training subset so
  every model sees the exact same `n_train_samples` and retained features.
- Fold-specific attack prevalence: every fold's training and validation PR-AUC
  is normalized against THAT fold's own attack prevalence (`(pr_auc - pi) / (1 - pi)`)
  before cross-fold aggregation, accounting for 3.6x attack-rate variation across
  the 5 chronological days.
- Heuristic bias-variance labels: regime tags are explicitly marked as
  descriptive heuristics (`heuristic_*`) and avoid claiming domain shift from
  learning curves alone.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from ml_extension.models.calibration import select_threshold
from ml_extension.models.classifiers import (
    compute_scale_pos_weight,
    fit_transformer_with_grouped_es_and_refit,
    get_classifier,
)
from ml_extension.models.evaluation import validate_fold_map
from ml_extension.models.preprocessing import FoldLocalPreprocessor

logger = logging.getLogger(__name__)


def sample_grouped_training_fraction(
    y_train: np.ndarray,
    cg_train: pd.Series | np.ndarray,
    fraction: float,
) -> np.ndarray:
    """Select deterministic positional indices for a training fraction.

    Preserves continuity-group representation and class balance across all
    fractions without introducing empty-class subsets or leaking outer-val rows.
    """
    if fraction <= 0.0 or fraction > 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1.0:
        return np.arange(len(y_train), dtype=int)

    y_arr = np.asarray(y_train)
    cg_arr = np.asarray(cg_train)
    selected_indices: list[np.ndarray] = []

    for cg in np.unique(cg_arr):
        for cls in (0, 1):
            idx = np.flatnonzero((cg_arr == cg) & (y_arr == cls))
            if len(idx) == 0:
                continue
            n_keep = max(1 if cls == 1 else 2, int(np.floor(len(idx) * fraction)))
            n_keep = min(n_keep, len(idx))
            pos = np.linspace(0, len(idx) - 1, num=n_keep, dtype=int)
            selected_indices.append(idx[np.unique(pos)])

    return np.sort(np.concatenate(selected_indices))


def compute_normalized_pr_auc_lift(pr_auc: float, prevalence: float) -> float:
    """Compute prevalence-adjusted PR-AUC lift `(pr_auc - pi) / (1 - pi)` for one split."""
    denom = max(1e-6, 1.0 - float(prevalence))
    return float((float(pr_auc) - float(prevalence)) / denom)


def classify_heuristic_bias_variance(
    train_norm_lift_mean: float,
    val_norm_lift_mean: float,
    val_norm_lift_gain_min_to_max: float,
) -> str:
    """Return a purely descriptive heuristic bias-variance label from prevalence-normalized PR-AUC lifts.

    Intentionally avoids claiming domain/distribution shift, because learning curves
    alone only observe train-vs-validation generalization gaps and curve slopes.
    """
    lift_gap = float(train_norm_lift_mean - val_norm_lift_mean)

    if train_norm_lift_mean < 0.15 and val_norm_lift_mean < 0.15:
        return "heuristic_high_bias_underfitting"
    if lift_gap >= 0.15:
        if val_norm_lift_gain_min_to_max > 0.005:
            return "heuristic_high_variance_overfitting"
        return "heuristic_high_variance_persistent_gap"
    return "heuristic_moderate_tradeoff"


def compute_learning_curves(
    model_cfg: dict[str, Any],
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    cg_dev: pd.Series,
    fold_map: dict[int, list[str]],
    best_params_by_fc: dict[str, dict[str, dict[str, Any]]] | None = None,
    output_dir: Path | None = None,
    generate_plots: bool = True,
) -> pd.DataFrame:
    """Compute grouped-CV learning curves across all active classifiers and feature configs."""
    validate_fold_map(fold_map, cg_dev, y_dev)
    seed = int(model_cfg.get("seed", 42))
    prep_cfg = model_cfg.get("preprocessing", {})
    lc_cfg = model_cfg.get("learning_curves", {})
    fractions = sorted(float(f) for f in lc_cfg.get("fractions", [0.25, 0.5, 1.0]))
    tie_break_order = model_cfg.get("threshold_calibration", {}).get("tie_break_order", None)

    feature_configs = list(model_cfg.get("feature_configs", ["full_physical", "refined_physical"]))
    active_classifiers = list(model_cfg.get("active_classifiers", ["LogReg", "DT", "RF", "XGB"]))
    if model_cfg.get("enable_transformer", False) and "FeatureTokenTransformer" not in active_classifiers:
        active_classifiers.append("FeatureTokenTransformer")

    has_transformer = "FeatureTokenTransformer" in active_classifiers
    base_classifiers_cfg = model_cfg.get("classifiers", {})
    fold_ids = sorted(fold_map.keys())
    per_fold_rows: list[dict[str, Any]] = []
    t_lc_start = time.perf_counter()
    lc_prep_seconds = 0.0
    lc_model_fit_seconds = 0.0

    for fc in feature_configs:
        logger.info("── Learning Curves [%s] across fractions %s and %d classifiers ──",
                    fc, fractions, len(active_classifiers))

        for k in fold_ids:
            outer_val_cgs = set(fold_map[k])
            inner_fold_ids = [j for j in fold_ids if j != k]
            outer_train_cgs = {cg for j in inner_fold_ids for cg in fold_map[j]}

            mask_val = cg_dev.isin(outer_val_cgs)
            mask_train = cg_dev.isin(outer_train_cgs)

            X_outer_train = X_dev[mask_train].reset_index(drop=True)
            y_outer_train = y_dev[mask_train].to_numpy()
            cg_outer_train = cg_dev[mask_train].reset_index(drop=True)

            X_outer_val = X_dev[mask_val].reset_index(drop=True)
            y_outer_val = y_dev[mask_val].to_numpy()
            n_val_attacks = int((y_outer_val == 1).sum())
            val_prevalence = float(n_val_attacks / len(y_outer_val))
            es_holdout_cgs = set(fold_map[inner_fold_ids[-1]])

            for frac in fractions:
                sub_idx = sample_grouped_training_fraction(y_outer_train, cg_outer_train, frac)
                X_tr_sub = X_outer_train.iloc[sub_idx].copy()
                y_tr_sub = y_outer_train[sub_idx]
                cg_tr_sub = cg_outer_train.iloc[sub_idx].reset_index(drop=True)
                n_train_attacks = int((y_tr_sub == 1).sum())
                train_prevalence = float(n_train_attacks / len(y_tr_sub))

                # Fit FoldLocalPreprocessor ONCE per (fc, fold, fraction) and share across all 5 models
                t_p_lc = time.perf_counter()
                prep = FoldLocalPreprocessor(
                    feature_config=fc,
                    correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
                    correlation_method=prep_cfg.get("correlation_method", "spearman"),
                    missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
                    raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
                )
                prep.fit(X_tr_sub)
                X_tr_prep = prep.transform(X_tr_sub)
                X_va_prep = prep.transform(X_outer_val)
                lc_prep_seconds += time.perf_counter() - t_p_lc

                # Precompute inner grouped ES split for Transformer on this exact training subset
                X_es_tr_prep = y_es_tr = X_es_va_prep = y_es_va = None
                if has_transformer:
                    es_val_mask = cg_tr_sub.isin(es_holdout_cgs).to_numpy()
                    es_train_mask = ~es_val_mask
                    if es_val_mask.any() and es_train_mask.any():
                        t_p_es_lc = time.perf_counter()
                        prep_es = FoldLocalPreprocessor(
                            feature_config=fc,
                            correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
                            correlation_method=prep_cfg.get("correlation_method", "spearman"),
                            missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
                            raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
                        )
                        prep_es.fit(X_tr_sub.iloc[es_train_mask].copy())
                        X_es_tr_prep = prep_es.transform(X_tr_sub.iloc[es_train_mask].copy())
                        y_es_tr = y_tr_sub[es_train_mask]
                        X_es_va_prep = prep_es.transform(X_tr_sub.iloc[es_val_mask].copy())
                        y_es_va = y_tr_sub[es_val_mask]
                        lc_prep_seconds += time.perf_counter() - t_p_es_lc

                for cn in active_classifiers:
                    params = dict(
                        (best_params_by_fc or {}).get(fc, {}).get(cn)
                        or base_classifiers_cfg.get(cn, {})
                    )
                    if cn == "FeatureTokenTransformer":
                        if lc_cfg.get("transformer_max_epochs") is not None:
                            params["max_epochs"] = int(lc_cfg["transformer_max_epochs"])
                        if lc_cfg.get("transformer_patience") is not None:
                            params["patience"] = int(lc_cfg["transformer_patience"])

                    selected_ep: int | None = None
                    t_f_lc = time.perf_counter()
                    if cn == "FeatureTokenTransformer" and X_es_tr_prep is not None:
                        clf, t_meta_lc = fit_transformer_with_grouped_es_and_refit(
                            X_es_train=X_es_tr_prep,
                            y_es_train=y_es_tr,
                            X_es_val=X_es_va_prep,
                            y_es_val=y_es_va,
                            X_full_train=X_tr_prep,
                            y_full_train=y_tr_sub,
                            model_cfg_params=params,
                            seed=seed,
                        )
                        selected_ep = int(t_meta_lc["selected_best_epoch"])
                    else:
                        spw = compute_scale_pos_weight(y_tr_sub) if cn == "XGB" else None
                        clf = get_classifier(cn, seed=seed, scale_pos_weight=spw, model_cfg_params=params)
                        clf.fit(X_tr_prep, y_tr_sub)
                    dt_f_lc = time.perf_counter() - t_f_lc
                    lc_model_fit_seconds += dt_f_lc

                    tr_probs = clf.predict_proba(X_tr_prep)[:, 1]
                    va_probs = clf.predict_proba(X_va_prep)[:, 1]

                    tr_pr_auc = float(average_precision_score(y_tr_sub, tr_probs))
                    va_pr_auc = float(average_precision_score(y_outer_val, va_probs))

                    tr_norm_lift = compute_normalized_pr_auc_lift(tr_pr_auc, train_prevalence)
                    va_norm_lift = compute_normalized_pr_auc_lift(va_pr_auc, val_prevalence)

                    # Thresholded F1 using training-selected threshold (in-sample calibration;
                    # prevalence-normalized PR-AUC lift above is primary for bias-variance diagnosis).
                    tau_tr, tr_f1 = select_threshold(y_tr_sub, tr_probs, tie_break_order=tie_break_order)
                    va_preds = (va_probs >= tau_tr).astype(int)
                    va_f1 = float(f1_score(y_outer_val, va_preds, pos_label=1, zero_division=0))

                    per_fold_rows.append({
                        "feature_config": fc,
                        "classifier_name": cn,
                        "fold_id": k,
                        "fraction": frac,
                        "n_train_samples": int(len(y_tr_sub)),
                        "n_train_attacks": n_train_attacks,
                        "train_attack_prevalence": train_prevalence,
                        "n_val_samples": int(len(y_outer_val)),
                        "n_val_attacks": n_val_attacks,
                        "val_attack_prevalence": val_prevalence,
                        "retained_features_count": int(len(prep.retained_features_)),
                        "train_pr_auc": tr_pr_auc,
                        "val_pr_auc": va_pr_auc,
                        "train_pr_auc_norm_lift": tr_norm_lift,
                        "val_pr_auc_norm_lift": va_norm_lift,
                        "norm_lift_gap": tr_norm_lift - va_norm_lift,
                        "train_attack_f1": float(tr_f1),
                        "val_attack_f1": va_f1,
                        "pr_auc_gap": tr_pr_auc - va_pr_auc,
                        "attack_f1_gap": float(tr_f1) - va_f1,
                        "model_fit_seconds": float(dt_f_lc),
                        "selected_best_epoch": selected_ep,
                    })

    df_folds = pd.DataFrame(per_fold_rows)
    df_summary = (
        df_folds.groupby(["feature_config", "classifier_name", "fraction"], as_index=False)
        .agg(
            n_train_samples_mean=("n_train_samples", "mean"),
            train_attack_prevalence_mean=("train_attack_prevalence", "mean"),
            val_attack_prevalence_mean=("val_attack_prevalence", "mean"),
            train_pr_auc_mean=("train_pr_auc", "mean"),
            train_pr_auc_std=("train_pr_auc", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            val_pr_auc_mean=("val_pr_auc", "mean"),
            val_pr_auc_std=("val_pr_auc", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            train_pr_auc_norm_lift_mean=("train_pr_auc_norm_lift", "mean"),
            train_pr_auc_norm_lift_std=("train_pr_auc_norm_lift", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            val_pr_auc_norm_lift_mean=("val_pr_auc_norm_lift", "mean"),
            val_pr_auc_norm_lift_std=("val_pr_auc_norm_lift", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            norm_lift_gap_mean=("norm_lift_gap", "mean"),
            train_attack_f1_mean=("train_attack_f1", "mean"),
            train_attack_f1_std=("train_attack_f1", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            val_attack_f1_mean=("val_attack_f1", "mean"),
            val_attack_f1_std=("val_attack_f1", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
            pr_auc_gap_mean=("pr_auc_gap", "mean"),
            attack_f1_gap_mean=("attack_f1_gap", "mean"),
        )
    )

    # Heuristic bias-variance summary table at max fraction (using fold-specific prevalence normalization)
    bv_rows = []
    f_min, f_max = min(fractions), max(fractions)
    for (fc, cn), grp in df_summary.groupby(["feature_config", "classifier_name"]):
        row_min = grp[grp["fraction"] == f_min].iloc[0]
        row_max = grp[grp["fraction"] == f_max].iloc[0]
        val_lift_gain = float(row_max["val_pr_auc_norm_lift_mean"] - row_min["val_pr_auc_norm_lift_mean"])
        heuristic_label = classify_heuristic_bias_variance(
            train_norm_lift_mean=float(row_max["train_pr_auc_norm_lift_mean"]),
            val_norm_lift_mean=float(row_max["val_pr_auc_norm_lift_mean"]),
            val_norm_lift_gain_min_to_max=val_lift_gain,
        )
        bv_rows.append({
            "feature_config": fc,
            "classifier_name": cn,
            "is_heuristic": True,
            "heuristic_bias_variance_regime": heuristic_label,
            "train_attack_prevalence_mean": float(row_max["train_attack_prevalence_mean"]),
            "val_attack_prevalence_mean": float(row_max["val_attack_prevalence_mean"]),
            "train_pr_auc_at_100pct": float(row_max["train_pr_auc_mean"]),
            "val_pr_auc_at_100pct": float(row_max["val_pr_auc_mean"]),
            "train_pr_auc_norm_lift_at_100pct": float(row_max["train_pr_auc_norm_lift_mean"]),
            "val_pr_auc_norm_lift_at_100pct": float(row_max["val_pr_auc_norm_lift_mean"]),
            "norm_lift_gap_at_100pct": float(row_max["norm_lift_gap_mean"]),
            "val_norm_lift_gain_min_to_max": val_lift_gain,
            "train_attack_f1_at_100pct": float(row_max["train_attack_f1_mean"]),
            "val_attack_f1_at_100pct": float(row_max["val_attack_f1_mean"]),
            "interpretation_caveat": (
                "Heuristic descriptive summary computed from fold-prevalence-normalized PR-AUC lifts "
                "((PR-AUC - pi_fold)/(1 - pi_fold)). Learning curves characterize train-vs-validation "
                "generalization gaps and sample-size slopes only; they do not by themselves establish "
                "covariate or concept shift without dedicated distribution-shift analysis. Attack F1 "
                "uses in-sample training thresholds, which can amplify train-val gaps on tree models."
            ),
        })
    df_bv = pd.DataFrame(bv_rows)

    if output_dir is not None:
        lc_dir = output_dir / "learning_curves"
        lc_dir.mkdir(parents=True, exist_ok=True)
        df_folds.to_csv(lc_dir / "learning_curves_per_fold.csv", index=False)
        df_summary.to_csv(lc_dir / "learning_curves_summary.csv", index=False)
        df_bv.to_csv(lc_dir / "bias_variance_interpretation.csv", index=False)
        lc_total_seconds = time.perf_counter() - t_lc_start
        with open(lc_dir / "learning_curves_timings.json", "w", encoding="utf-8") as f:
            json.dump({
                "preprocessing_seconds": round(lc_prep_seconds, 4),
                "model_fit_seconds": round(lc_model_fit_seconds, 4),
                "inference_and_eval_seconds": round(max(0.0, lc_total_seconds - lc_prep_seconds - lc_model_fit_seconds), 4),
                "total_seconds": round(lc_total_seconds, 4),
            }, f, indent=2)
        if generate_plots:
            for fc in feature_configs:
                _plot_learning_curves(
                    df_summary[df_summary["feature_config"] == fc],
                    metric_prefix="pr_auc",
                    metric_label="PR-AUC",
                    feature_config=fc,
                    out_path=lc_dir / f"learning_curves_pr_auc_{fc}.png",
                )
                _plot_learning_curves(
                    df_summary[df_summary["feature_config"] == fc],
                    metric_prefix="attack_f1",
                    metric_label="Attack F1 (train-calibrated tau)",
                    feature_config=fc,
                    out_path=lc_dir / f"learning_curves_attack_f1_{fc}.png",
                )
        logger.info("Saved Learning Curve artifacts to %s", lc_dir)

    return df_summary


def _plot_learning_curves(
    df_fc: pd.DataFrame,
    metric_prefix: str,
    metric_label: str,
    feature_config: str,
    out_path: Path,
) -> None:
    """Plot grid of Train vs. Grouped-CV Validation learning curves for one feature config."""
    classifiers = df_fc["classifier_name"].unique().tolist()
    n_clf = len(classifiers)
    ncols = min(3, max(1, n_clf))
    nrows = int(np.ceil(n_clf / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    for idx, cn in enumerate(classifiers):
        ax = axes[idx // ncols, idx % ncols]
        sub = df_fc[df_fc["classifier_name"] == cn].sort_values("fraction")
        x = sub["n_train_samples_mean"].to_numpy()

        tr_m = sub[f"train_{metric_prefix}_mean"].to_numpy()
        tr_s = sub[f"train_{metric_prefix}_std"].to_numpy()
        va_m = sub[f"val_{metric_prefix}_mean"].to_numpy()
        va_s = sub[f"val_{metric_prefix}_std"].to_numpy()
        va_prev = float(sub["val_attack_prevalence_mean"].mean()) if "val_attack_prevalence_mean" in sub.columns else None

        ax.plot(x, tr_m, marker="o", label="Train (grouped subset)", color="tab:blue")
        ax.fill_between(x, np.clip(tr_m - tr_s, 0, 1), np.clip(tr_m + tr_s, 0, 1), alpha=0.15, color="tab:blue")
        ax.plot(x, va_m, marker="s", label="Grouped CV Val", color="tab:orange")
        ax.fill_between(x, np.clip(va_m - va_s, 0, 1), np.clip(va_m + va_s, 0, 1), alpha=0.15, color="tab:orange")
        if metric_prefix == "pr_auc" and va_prev is not None:
            ax.axhline(va_prev, linestyle="--", linewidth=1.0, color="gray", label=f"Mean Val Prevalence ({va_prev:.3f})")

        ax.set_title(cn)
        ax.set_xlabel("Training Rows")
        ax.set_ylabel(metric_label)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    for idx in range(n_clf, nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")

    fig.suptitle(f"Grouped-CV Learning Curves ({metric_label} — {feature_config})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
