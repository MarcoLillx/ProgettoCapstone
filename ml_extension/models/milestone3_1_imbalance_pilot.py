"""Milestone 3.1B — Development-Only Class Imbalance Sensitivity Pilot.

Compares four training-only class-imbalance treatments on static `full_physical`
features (chronological_grouped_v2 development partition, k=5 grouped folds) with
fixed official Milestone 3 hyperparameters for LogReg, RF, and XGB:

- B0: Existing weighted baseline (reused only after fail-closed verification
      against official Milestone 3 artifacts).
- B1: Unweighted training (class_weight=None / scale_pos_weight=1.0).
- B2: Training-only random majority undersampling at 1:10 (attack:normal),
      unweighted, with B2 majority sample_ids a strict subset of B3.
- B3: Training-only random majority undersampling at 1:30 (attack:normal),
      unweighted.

Preprocessing (FoldLocalPreprocessor) is fitted on the complete natural training
partition BEFORE undersampling, independently for every inner and outer fold.
Validation partitions (inner and outer) remain at untouched natural prevalence.

Note on data access: reading the canonical parquet and split CSV at the file level
touches the underlying files for hash verification and partition filtering, after
which `attack_validation` and `final_test` rows are immediately excluded and are
never used in preprocessing, sampling, training, calibration, or evaluation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from ml_extension.models.calibration import calibrate_deployment_threshold, select_threshold
from ml_extension.models.classifiers import get_classifier
from ml_extension.models.evaluation import validate_fold_map
from ml_extension.models.loader import get_development_folds, load_and_verify_dataset
from ml_extension.models.milestone3_1_temporal_pilot import verify_t0_reproduces_m3
from ml_extension.models.preprocessing import FoldLocalPreprocessor

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PILOT_CLASSIFIERS = ("LogReg", "RF", "XGB")
PILOT_CONDITIONS = ("B0", "B1", "B2", "B3")
FPR_BUDGETS = (0.001, 0.01, 0.05)


def make_fold_sampling_seed(base_seed: int, outer_fold_k: int, inner_fold_j: int = 0) -> int:
    """Deterministic seed uniquely identifying (base_seed, outer_fold_k, inner_fold_j)."""
    return int(base_seed) * 10000 + int(outer_fold_k) * 100 + int(inner_fold_j)


def compute_sample_id_hash(sample_ids: np.ndarray | list[str]) -> str:
    """Deterministic SHA-256 hash of sorted sample_ids."""
    joined = "\n".join(sorted(str(x) for x in sample_ids)).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()


def undersample_majority_subset_nested(
    y_train: np.ndarray,
    sample_ids_train: np.ndarray,
    ratio_neg_per_pos: int | None,
    fold_seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically undersample majority class so smaller ratios are strict subsets.

    Permutes majority indices once using `fold_seed`, then takes the first
    `ratio_neg_per_pos * n_pos` majority indices (sorted back into original
    relative order). Thus for any two ratios r1 < r2 with the same `fold_seed`,
    the sampled majority IDs for r1 are a strict subset of those for r2.
    """
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train == 0)
    n_pos = int(len(pos_idx))
    n_neg_natural = int(len(neg_idx))

    if ratio_neg_per_pos is None:
        keep_idx = np.arange(len(y_train), dtype=int)
    else:
        target_neg = min(n_neg_natural, int(ratio_neg_per_pos) * n_pos)
        rng = np.random.default_rng(fold_seed)
        perm_neg = rng.permutation(neg_idx)
        chosen_neg = perm_neg[:target_neg]
        keep_idx = np.sort(np.concatenate([pos_idx, chosen_neg]))

    sampled_ids = sample_ids_train[keep_idx]
    sampled_neg_ids = sample_ids_train[keep_idx[y_train[keep_idx] == 0]]
    info = {
        "n_natural_total": int(len(y_train)),
        "n_natural_pos": n_pos,
        "n_natural_neg": n_neg_natural,
        "n_sampled_total": int(len(keep_idx)),
        "n_sampled_pos": int((y_train[keep_idx] == 1).sum()),
        "n_sampled_neg": int((y_train[keep_idx] == 0).sum()),
        "ratio_neg_per_pos": ratio_neg_per_pos,
        "sampling_seed": int(fold_seed),
        "sampled_all_ids_hash": compute_sample_id_hash(sampled_ids),
        "sampled_neg_ids_hash": compute_sample_id_hash(sampled_neg_ids),
    }
    return keep_idx, info


def compute_retrospective_recall_at_fpr_budgets(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    budgets: tuple[float, ...] = FPR_BUDGETS,
) -> dict[str, float]:
    """Compute retrospective ROC operating-point recall at fixed FPR budgets (not deployable thresholds)."""
    fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
    out: dict[str, float] = {}
    for b in budgets:
        mask = fpr_arr <= b
        rec = float(np.max(tpr_arr[mask])) if np.any(mask) else 0.0
        pct_str = f"{b * 100:.1f}pct".replace(".", "_")
        out[f"retrospective_recall_at_fpr_{pct_str}"] = rec
    return out


def compute_dummy_baselines(y_true: np.ndarray, seed: int = 42) -> dict[str, float]:
    """Compute fold-specific dummy baselines (AlwaysAttack, AlwaysNormal, Stratified)."""
    n = len(y_true)
    n_pos = int((y_true == 1).sum())
    pi = float(n_pos / n)
    always_attack_f1 = float(2.0 * pi / (1.0 + pi)) if pi > 0 else 0.0

    # Stratified dummy expectation & seeded draw
    rng = np.random.default_rng(seed)
    strat_pred = (rng.random(n) < pi).astype(int)
    strat_f1 = float(f1_score(y_true, strat_pred, zero_division=0))

    return {
        "ap_prevalence_baseline": pi,
        "always_attack_f1_baseline": always_attack_f1,
        "always_normal_f1_baseline": 0.0,
        "stratified_dummy_f1_seeded": strat_f1,
        "stratified_dummy_expected_f1": pi,
    }


def _build_unweighted_model_cfg(base_model_cfg: dict[str, Any], m3_full_params: dict[str, Any]) -> dict[str, Any]:
    """Clone M3 full_physical hyperparameters with all class weighting explicitly disabled."""
    cfg = copy.deepcopy(base_model_cfg)
    for clf in PILOT_CLASSIFIERS:
        p = copy.deepcopy(m3_full_params[clf])
        if clf in ("LogReg", "RF"):
            p["class_weight"] = None
        cfg["classifiers"][clf] = p
    return cfg


def _load_and_verify_b0_from_m3_and_31a(
    m3_run_dir: Path,
    m31a_dir: Path,
    m3_full_params: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fail-closed reuse of B0 from verified Milestone 3.1A T0 and official Milestone 3."""
    b0_results: dict[str, dict[str, Any]] = {}
    for clf in PILOT_CLASSIFIERS:
        t0_dir = m31a_dir / "T0" / clf
        m3_dev_dir = m3_run_dir / "full_physical" / clf / "development"
        oof_p = t0_dir / "oof_predictions.parquet"
        agg_p = t0_dir / "aggregate_metrics.json"
        tau_p = t0_dir / "deployment_threshold.json"
        if not (oof_p.exists() and agg_p.exists() and tau_p.exists()):
            raise RuntimeError(f"Missing Milestone 3.1A T0 artifacts for B0 reuse at {t0_dir}")

        oof_df = pd.read_parquet(oof_p)
        with open(agg_p, encoding="utf-8") as f:
            agg = json.load(f)
        with open(tau_p, encoding="utf-8") as f:
            tau = float(json.load(f)["tau_deploy"])

        fold_meta: dict[int, dict[str, Any]] = {}
        for fid in range(1, 6):
            fm_p = m3_dev_dir / f"fold_{fid}" / "fold_metrics.json"
            if not fm_p.exists():
                raise RuntimeError(f"Missing M3 fold_metrics.json at {fm_p} for fail-closed B0 verification.")
            with open(fm_p, encoding="utf-8") as f:
                fm = json.load(f)
            fold_meta[fid] = {
                "fold_threshold": float(fm["threshold_tau_k"]),
                "n_retained_features": int(fm["retained_features_count"]),
                "scale_pos_weight": float(fm["scale_pos_weight"]),
            }

        b0_results[clf] = {
            "oof_predictions_df": oof_df,
            "cross_fitted_attack_f1": float(agg["cross_fitted_attack_f1"]),
            "pooled_oof_calibrated_f1": float(agg["pooled_oof_calibrated_f1"]),
            "tau_deploy": tau,
            "fold_meta": fold_meta,
            "effective_weighting": (
                "per_fold_scale_pos_weight" if clf == "XGB" else m3_full_params[clf].get("class_weight", "balanced")
            ),
            "elapsed_seconds": 0.0,
            "reused_from": str(t0_dir),
        }

    b0_verif = verify_t0_reproduces_m3(b0_results, m3_run_dir=m3_run_dir)
    if not b0_verif["all_matched"]:
        raise RuntimeError(f"Fail-closed B0 verification against official Milestone 3 failed: {b0_verif}")
    return b0_results, b0_verif


def evaluate_imbalance_condition_phase_1(
    condition: str,
    ratio_neg_per_pos: int | None,
    classifier_name: str,
    model_cfg: dict[str, Any],
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    cg_dev: pd.Series,
    sid_dev: pd.Series,
    fold_map: dict[int, list[str]],
    prep_cfg: dict[str, Any],
    tie_break_order: list[str] | None,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Run Phase 1 grouped CV for one (condition, classifier) with preprocessing before undersampling."""
    validate_fold_map(fold_map, cg_dev, y_dev)
    fold_ids = sorted(fold_map.keys())
    y_dev_arr = y_dev.to_numpy(dtype=int)
    sid_dev_arr = sid_dev.to_numpy()

    fold_meta: dict[int, dict[str, Any]] = {}
    sampling_records: list[dict[str, Any]] = []
    oof_parts: list[pd.DataFrame] = []
    fold_f1s: list[float] = []

    for k in fold_ids:
        outer_val_cgs = set(fold_map[k])
        mask_outer_val = cg_dev.isin(outer_val_cgs).to_numpy()
        mask_outer_train = ~mask_outer_val

        # Strict disjointness check
        train_ids_set = set(sid_dev_arr[mask_outer_train])
        val_ids_set = set(sid_dev_arr[mask_outer_val])
        if train_ids_set & val_ids_set:
            raise RuntimeError(f"Outer train/val sample_id overlap in fold {k}!")

        X_outer_train = X_dev.iloc[mask_outer_train].copy()
        y_outer_train = y_dev_arr[mask_outer_train]
        cg_outer_train = cg_dev.iloc[mask_outer_train].copy()
        sid_outer_train = sid_dev_arr[mask_outer_train]

        X_outer_val = X_dev.iloc[mask_outer_val].copy()
        y_outer_val = y_dev_arr[mask_outer_val]
        sid_outer_val = sid_dev_arr[mask_outer_val]
        cg_outer_val = cg_dev.iloc[mask_outer_val].to_numpy()

        # ── Inner cross-fitting on untouched inner_val, preprocessing BEFORE undersampling ──
        inner_fold_ids = [j for j in fold_ids if j != k]
        inner_oof_probs = np.full(len(X_outer_train), np.nan, dtype=float)

        for j in inner_fold_ids:
            inner_val_mask_rel = cg_outer_train.isin(set(fold_map[j])).to_numpy()
            inner_train_mask_rel = ~inner_val_mask_rel

            X_in_train = X_outer_train.iloc[inner_train_mask_rel].copy()
            y_in_train = y_outer_train[inner_train_mask_rel]
            sid_in_train = sid_outer_train[inner_train_mask_rel]
            X_in_val = X_outer_train.iloc[inner_val_mask_rel].copy()

            # Step A: Fit preprocessor on COMPLETE natural inner training partition
            prep_in = FoldLocalPreprocessor(
                feature_config="full_physical",
                correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
                correlation_method=prep_cfg.get("correlation_method", "spearman"),
                missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
                raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
            )
            prep_in.fit(X_in_train)
            X_in_train_prep = prep_in.transform(X_in_train)
            X_in_val_prep = prep_in.transform(X_in_val)

            # Step B: Undersample AFTER preprocessing (training-only)
            in_seed = make_fold_sampling_seed(base_seed, outer_fold_k=k, inner_fold_j=j)
            keep_in, in_info = undersample_majority_subset_nested(
                y_train=y_in_train,
                sample_ids_train=sid_in_train,
                ratio_neg_per_pos=ratio_neg_per_pos,
                fold_seed=in_seed,
            )
            in_info.update({
                "condition": condition,
                "classifier": classifier_name,
                "outer_fold": int(k),
                "inner_fold": int(j),
                "stage": "inner",
                "n_retained_features": int(len(prep_in.retained_features_)),
            })
            sampling_records.append(in_info)

            clf_in = get_classifier(
                classifier_name,
                seed=base_seed,
                scale_pos_weight=1.0,
                model_cfg_params=model_cfg["classifiers"][classifier_name],
            )
            clf_in.fit(X_in_train_prep[keep_in], y_in_train[keep_in])
            inner_oof_probs[inner_val_mask_rel] = clf_in.predict_proba(X_in_val_prep)[:, 1]

        if np.isnan(inner_oof_probs).any():
            raise RuntimeError(f"NaN in inner_oof_probs for {condition}/{classifier_name} fold {k}")

        tau_k, _ = select_threshold(y_outer_train, inner_oof_probs, tie_break_order=tie_break_order)

        # ── Outer fit: preprocess COMPLETE natural outer_train BEFORE undersampling ──
        prep_out = FoldLocalPreprocessor(
            feature_config="full_physical",
            correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
            correlation_method=prep_cfg.get("correlation_method", "spearman"),
            missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
            raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
        )
        prep_out.fit(X_outer_train)
        X_outer_train_prep = prep_out.transform(X_outer_train)
        X_outer_val_prep = prep_out.transform(X_outer_val)

        out_seed = make_fold_sampling_seed(base_seed, outer_fold_k=k, inner_fold_j=0)
        keep_out, out_info = undersample_majority_subset_nested(
            y_train=y_outer_train,
            sample_ids_train=sid_outer_train,
            ratio_neg_per_pos=ratio_neg_per_pos,
            fold_seed=out_seed,
        )
        out_info.update({
            "condition": condition,
            "classifier": classifier_name,
            "outer_fold": int(k),
            "inner_fold": 0,
            "stage": "outer",
            "n_retained_features": int(len(prep_out.retained_features_)),
        })
        sampling_records.append(out_info)

        clf_out = get_classifier(
            classifier_name,
            seed=base_seed,
            scale_pos_weight=1.0,
            model_cfg_params=model_cfg["classifiers"][classifier_name],
        )
        # Verify effective class weights are unweighted
        if hasattr(clf_out, "class_weight") and clf_out.class_weight is not None:
            raise RuntimeError(f"Expected class_weight=None for {condition}/{classifier_name}, got {clf_out.class_weight}")
        if hasattr(clf_out, "scale_pos_weight") and float(clf_out.scale_pos_weight) != 1.0:
            raise RuntimeError(f"Expected scale_pos_weight=1.0 for {condition}/{classifier_name}, got {clf_out.scale_pos_weight}")

        clf_out.fit(X_outer_train_prep[keep_out], y_outer_train[keep_out])
        probs_val = clf_out.predict_proba(X_outer_val_prep)[:, 1]
        preds_val = (probs_val >= tau_k).astype(int)

        fold_f1s.append(float(f1_score(y_outer_val, preds_val, zero_division=0)))
        fold_meta[int(k)] = {
            "fold_threshold": float(tau_k),
            "n_retained_features": int(len(prep_out.retained_features_)),
            "scale_pos_weight": 1.0,
        }
        oof_parts.append(pd.DataFrame({
            "sample_id": sid_outer_val,
            "continuity_group": cg_outer_val,
            "fold_id": int(k),
            "y_true": y_outer_val,
            "y_prob": probs_val,
            "y_pred": preds_val,
        }))

    oof_df = pd.concat(oof_parts, axis=0).reset_index(drop=True)
    cal_meta = calibrate_deployment_threshold(
        oof_df["y_true"].to_numpy(),
        oof_df["y_prob"].to_numpy(),
        tie_break_order=tie_break_order,
    )
    tau_deploy = float(cal_meta["tau_deploy"])
    pooled_oof_calibrated_f1 = float(cal_meta["pooled_oof_calibrated_f1"])
    pooled_cross_fitted_f1 = float(f1_score(oof_df["y_true"], oof_df["y_pred"], zero_division=0))

    return {
        "oof_predictions_df": oof_df,
        "cross_fitted_attack_f1": float(np.mean(fold_f1s)),
        "pooled_cross_fitted_f1": pooled_cross_fitted_f1,
        "pooled_oof_calibrated_f1": pooled_oof_calibrated_f1,
        "tau_deploy": tau_deploy,
        "fold_meta": fold_meta,
        "sampling_records": sampling_records,
        "effective_weighting": "unweighted (scale_pos_weight=1.0)" if classifier_name == "XGB" else "unweighted (class_weight=None)",
    }


def run_imbalance_pilot(
    output_dir: Path | None = None,
    m3_run_dir: Path | None = None,
    m31a_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the Milestone 3.1B development-only class imbalance sensitivity pilot."""
    t_total_start = time.perf_counter()

    if output_dir is None:
        output_dir = _PROJECT_ROOT / "outputs" / "milestone_3_1" / "imbalance_pilot"
    if m3_run_dir is None:
        m3_run_dir = _PROJECT_ROOT / "outputs" / "milestone_3" / "run_official"
    if m31a_dir is None:
        m31a_dir = _PROJECT_ROOT / "outputs" / "milestone_3_1" / "temporal_pilot"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(_PROJECT_ROOT / "configs" / "model.yaml", encoding="utf-8") as f:
        base_model_cfg = yaml.safe_load(f)
    with open(m3_run_dir / "grid_search" / "best_hyperparameters.json", encoding="utf-8") as f:
        m3_full_params = json.load(f)["best_params"]["full_physical"]

    unweighted_model_cfg = _build_unweighted_model_cfg(base_model_cfg, m3_full_params)
    prep_cfg = unweighted_model_cfg.get("preprocessing", {})
    tie_break_order = unweighted_model_cfg.get("threshold_calibration", {}).get("tie_break_order", None)
    base_seed = int(unweighted_model_cfg.get("seed", 42))

    # ── 1. Fail-closed reuse of B0 ──
    b0_results, b0_verif = _load_and_verify_b0_from_m3_and_31a(
        m3_run_dir=m3_run_dir,
        m31a_dir=m31a_dir,
        m3_full_params=m3_full_params,
    )
    with open(output_dir / "b0_baseline_verification.json", "w", encoding="utf-8") as f:
        json.dump(b0_verif, f, indent=2)

    # ── 2. Load DEVELOPMENT partition ONLY ──
    t_load = time.perf_counter()
    X_dev, y_dev, part_dev, cg_dev, sid_dev = load_and_verify_dataset(
        data_cfg, unweighted_model_cfg, allowed_partitions=("development",)
    )
    assert set(part_dev.unique()) == {"development"}, "Only development partition may be used."
    strategy = data_cfg["splitting"]["strategy"]
    fold_map = get_development_folds(data_cfg, strategy=strategy, k="auto")
    load_elapsed = time.perf_counter() - t_load

    # ── 3. Execute B1, B2, B3 across LogReg, RF, XGB ──
    all_results: dict[tuple[str, str], dict[str, Any]] = {}
    for clf in PILOT_CLASSIFIERS:
        all_results[("B0", clf)] = b0_results[clf]

    sampling_records_all: list[dict[str, Any]] = []
    fit_timings: dict[str, dict[str, float]] = {"B0": {c: 0.0 for c in PILOT_CLASSIFIERS}}

    condition_ratios: dict[str, int | None] = {"B1": None, "B2": 10, "B3": 30}
    for cond, ratio in condition_ratios.items():
        fit_timings[cond] = {}
        for clf in PILOT_CLASSIFIERS:
            t_run = time.perf_counter()
            res = evaluate_imbalance_condition_phase_1(
                condition=cond,
                ratio_neg_per_pos=ratio,
                classifier_name=clf,
                model_cfg=unweighted_model_cfg,
                X_dev=X_dev,
                y_dev=y_dev,
                cg_dev=cg_dev,
                sid_dev=sid_dev,
                fold_map=fold_map,
                prep_cfg=prep_cfg,
                tie_break_order=tie_break_order,
                base_seed=base_seed,
            )
            elapsed = time.perf_counter() - t_run
            res["elapsed_seconds"] = float(elapsed)
            fit_timings[cond][clf] = float(elapsed)
            all_results[(cond, clf)] = res
            sampling_records_all.extend(res["sampling_records"])
            logger.info(
                "Completed [%s / %s] in %.2fs | cross_fitted_f1=%.6f | tau_deploy=%.6f",
                cond, clf, elapsed, res["cross_fitted_attack_f1"], res["tau_deploy"],
            )

    # ── 4. Verify B2 subset-of-B3 & cross-classifier sampling hash parity ──
    samp_df = pd.DataFrame(sampling_records_all)
    samp_df.to_csv(output_dir / "sampling_audit.csv", index=False)

    # Verify identical sampled_all_ids_hash across LogReg, RF, XGB for every (condition, stage, outer_fold, inner_fold)
    for (cond, stage, ofold, ifold), g in samp_df.groupby(["condition", "stage", "outer_fold", "inner_fold"]):
        n_hashes = g["sampled_all_ids_hash"].nunique()
        if n_hashes != 1:
            raise RuntimeError(f"Sampling hash mismatch across classifiers at {(cond, stage, ofold, ifold)}!")

    # ── 5. Persist OOFs, verify 12-candidate OOF parity, and compute all metrics & baselines ──
    ref_oof = all_results[("B0", "LogReg")]["oof_predictions_df"].sort_values("sample_id").reset_index(drop=True)
    oof_parity_ok = True
    summary_rows: list[dict[str, Any]] = []
    per_fold_rows: list[dict[str, Any]] = []
    per_fold_map: dict[tuple[str, str], pd.DataFrame] = {}

    for cond in PILOT_CONDITIONS:
        for clf in PILOT_CLASSIFIERS:
            res = all_results[(cond, clf)]
            oof_df = res["oof_predictions_df"].sort_values("sample_id").reset_index(drop=True)
            same_id = bool((oof_df["sample_id"].to_numpy() == ref_oof["sample_id"].to_numpy()).all())
            same_y = bool((oof_df["y_true"].to_numpy() == ref_oof["y_true"].to_numpy()).all())
            same_f = bool((oof_df["fold_id"].to_numpy() == ref_oof["fold_id"].to_numpy()).all())
            if not (same_id and same_y and same_f):
                oof_parity_ok = False
                raise RuntimeError(f"OOF parity mismatch at {cond}/{clf}: id={same_id}, y={same_y}, fold={same_f}")

            cand_dir = output_dir / cond / clf
            cand_dir.mkdir(parents=True, exist_ok=True)
            oof_df.to_parquet(cand_dir / "oof_predictions.parquet", index=False)

            tn, fp, fn, tp = confusion_matrix(oof_df["y_true"], oof_df["y_pred"], labels=[0, 1]).ravel()
            pooled_fpr = float(fp / (fp + tn))
            pooled_ppr = float((tp + fp) / len(oof_df))
            pooled_prec = float(precision_score(oof_df["y_true"], oof_df["y_pred"], zero_division=0))
            pooled_rec = float(recall_score(oof_df["y_true"], oof_df["y_pred"], zero_division=0))
            pooled_pr = float(average_precision_score(oof_df["y_true"], oof_df["y_prob"]))
            pooled_roc = float(roc_auc_score(oof_df["y_true"], oof_df["y_prob"]))
            pooled_retro = compute_retrospective_recall_at_fpr_budgets(oof_df["y_true"].to_numpy(), oof_df["y_prob"].to_numpy())

            cand_fold_rows: list[dict[str, Any]] = []
            for fid, fg in oof_df.groupby("fold_id"):
                fid_int = int(fid)
                yt = fg["y_true"].to_numpy()
                yp = fg["y_prob"].to_numpy()
                yhat = fg["y_pred"].to_numpy()
                ftn, ffp, ffn, ftp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
                dummies = compute_dummy_baselines(yt, seed=base_seed + fid_int)
                retro = compute_retrospective_recall_at_fpr_budgets(yt, yp)
                fm = res["fold_meta"][fid_int]
                row = {
                    "condition": cond,
                    "classifier": clf,
                    "fold_id": fid_int,
                    "n_rows": int(len(fg)),
                    "n_attacks": int((yt == 1).sum()),
                    "n_retained_features": int(fm["n_retained_features"]),
                    "fold_threshold": float(fm["fold_threshold"]),
                    "ap_prevalence_baseline": dummies["ap_prevalence_baseline"],
                    "always_attack_f1_baseline": dummies["always_attack_f1_baseline"],
                    "always_normal_f1_baseline": dummies["always_normal_f1_baseline"],
                    "stratified_dummy_f1_seeded": dummies["stratified_dummy_f1_seeded"],
                    "pr_auc": float(average_precision_score(yt, yp)),
                    "roc_auc": float(roc_auc_score(yt, yp)),
                    "attack_f1": float(f1_score(yt, yhat, zero_division=0)),
                    "attack_precision": float(precision_score(yt, yhat, zero_division=0)),
                    "attack_recall": float(recall_score(yt, yhat, zero_division=0)),
                    "fpr": float(ffp / (ffp + ftn)),
                    "predicted_positive_rate": float((ftp + ffp) / len(fg)),
                    "tn": int(ftn),
                    "fp": int(ffp),
                    "fn": int(ffn),
                    "tp": int(ftp),
                    **retro,
                }
                per_fold_rows.append(row)
                cand_fold_rows.append(row)

            cf_df = pd.DataFrame(cand_fold_rows).set_index("fold_id")
            per_fold_map[(cond, clf)] = cf_df

            agg_payload = {
                "condition": cond,
                "classifier": clf,
                "effective_weighting": res["effective_weighting"],
                "mean_retained_features": float(cf_df["n_retained_features"].mean()),
                "cross_fitted_attack_f1": float(res["cross_fitted_attack_f1"]),
                "std_fold_attack_f1": float(cf_df["attack_f1"].std(ddof=1)),
                "pooled_cross_fitted_f1": float(f1_score(oof_df["y_true"], oof_df["y_pred"], zero_division=0)),
                "pooled_oof_calibrated_f1": float(res["pooled_oof_calibrated_f1"]),
                "tau_deploy": float(res["tau_deploy"]),
                "mean_fold_pr_auc": float(cf_df["pr_auc"].mean()),
                "std_fold_pr_auc": float(cf_df["pr_auc"].std(ddof=1)),
                "pooled_oof_pr_auc": pooled_pr,
                "mean_fold_roc_auc": float(cf_df["roc_auc"].mean()),
                "std_fold_roc_auc": float(cf_df["roc_auc"].std(ddof=1)),
                "pooled_oof_roc_auc": pooled_roc,
                "mean_fold_precision": float(cf_df["attack_precision"].mean()),
                "mean_fold_recall": float(cf_df["attack_recall"].mean()),
                "mean_fold_fpr": float(cf_df["fpr"].mean()),
                "mean_fold_ppr": float(cf_df["predicted_positive_rate"].mean()),
                "pooled_oof_precision": pooled_prec,
                "pooled_oof_recall": pooled_rec,
                "pooled_oof_fpr": pooled_fpr,
                "pooled_oof_ppr": pooled_ppr,
                "pooled_tn": int(tn),
                "pooled_fp": int(fp),
                "pooled_fn": int(fn),
                "pooled_tp": int(tp),
                "mean_fold_retro_recall_at_fpr_0_1pct": float(cf_df["retrospective_recall_at_fpr_0_1pct"].mean()),
                "mean_fold_retro_recall_at_fpr_1_0pct": float(cf_df["retrospective_recall_at_fpr_1_0pct"].mean()),
                "mean_fold_retro_recall_at_fpr_5_0pct": float(cf_df["retrospective_recall_at_fpr_5_0pct"].mean()),
                "pooled_retro_recall_at_fpr_0_1pct": pooled_retro["retrospective_recall_at_fpr_0_1pct"],
                "pooled_retro_recall_at_fpr_1_0pct": pooled_retro["retrospective_recall_at_fpr_1_0pct"],
                "pooled_retro_recall_at_fpr_5_0pct": pooled_retro["retrospective_recall_at_fpr_5_0pct"],
                "elapsed_seconds": float(res["elapsed_seconds"]),
            }
            with open(cand_dir / "aggregate_metrics.json", "w", encoding="utf-8") as f:
                json.dump(agg_payload, f, indent=2)
            with open(cand_dir / "deployment_threshold.json", "w", encoding="utf-8") as f:
                json.dump({"tau_deploy": float(res["tau_deploy"])}, f, indent=2)
            summary_rows.append(agg_payload)

    # ── 6. Paired descriptive differences against B0 and B1 (no significance tests) ──
    paired_rows: list[dict[str, Any]] = []
    for ref_cond in ("B0", "B1"):
        for cond in PILOT_CONDITIONS:
            if cond == ref_cond or (ref_cond == "B1" and cond == "B0"):
                continue
            for clf in PILOT_CLASSIFIERS:
                d = per_fold_map[(cond, clf)][["pr_auc", "roc_auc", "attack_f1", "fpr"]] - per_fold_map[(ref_cond, clf)][["pr_auc", "roc_auc", "attack_f1", "fpr"]]
                for met in ("pr_auc", "roc_auc", "attack_f1", "fpr"):
                    vals = d[met].to_numpy(dtype=float)
                    wins = int((vals > 1e-12).sum())
                    losses = int((vals < -1e-12).sum())
                    paired_rows.append({
                        "comparison": f"{cond}_minus_{ref_cond}",
                        "classifier": clf,
                        "metric": met,
                        "n_folds": len(vals),
                        "mean_diff": float(np.mean(vals)),
                        "std_diff": float(np.std(vals, ddof=1)),
                        "min_diff": float(np.min(vals)),
                        "max_diff": float(np.max(vals)),
                        "wins": wins,
                        "losses": losses,
                        "ties": int(len(vals) - wins - losses),
                    })

    pd.DataFrame(summary_rows).to_csv(output_dir / "pilot_summary.csv", index=False)
    pd.DataFrame(per_fold_rows).to_csv(output_dir / "per_fold_metrics.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output_dir / "paired_differences.csv", index=False)

    total_elapsed = time.perf_counter() - t_total_start
    verification_payload = {
        "strategy": strategy,
        "partition": "development_only",
        "n_dev_rows": int(len(X_dev)),
        "n_dev_attacks": int((y_dev == 1).sum()),
        "k_folds": len(fold_map),
        "b0_reused_and_verified_against_m3": bool(b0_verif["all_matched"]),
        "oof_parity_verified_across_all_12_candidates": oof_parity_ok,
        "sampling_hashes_identical_across_classifiers": True,
        "preprocessing_order": "FoldLocalPreprocessor fitted on complete natural training fold BEFORE undersampling",
        "validation_distribution": "untouched natural prevalence in both inner and outer validation folds",
        "hyperparameters_used": {clf: unweighted_model_cfg["classifiers"][clf] for clf in PILOT_CLASSIFIERS},
        "fit_counts": {
            "b0_reused_fits": 75,
            "new_candidates": 9,
            "new_model_fits": 225,
        },
        "timings_seconds": {
            "data_load_and_hash_verify": round(load_elapsed, 3),
            "model_fits_by_cond_clf": {
                c: {k: round(v, 3) for k, v in d.items()} for c, d in fit_timings.items()
            },
            "total_wall_clock": round(total_elapsed, 3),
        },
    }
    with open(output_dir / "verification_and_runtime.json", "w", encoding="utf-8") as f:
        json.dump(verification_payload, f, indent=2)

    logger.info("Milestone 3.1B Imbalance Pilot completed in %.2fs -> %s", total_elapsed, output_dir)
    return verification_payload


def recompute_thresholds_and_audit_from_saved(
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Archive pre-fix artifacts, recompute tau_deploy & pooled_oof_calibrated_f1 from saved OOFs,
    verify B2 subset-of-B3 across all 25 training partitions, and document all corrections without retraining.
    """
    import shutil

    if output_dir is None:
        output_dir = _PROJECT_ROOT / "outputs" / "milestone_3_1" / "imbalance_pilot"

    with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(_PROJECT_ROOT / "configs" / "model.yaml", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    tie_break_order = model_cfg.get("threshold_calibration", {}).get("tie_break_order", None)
    base_seed = int(model_cfg.get("seed", 42))

    # 1. Archive original pre-fix artifacts for auditability (only if archive does not already exist)
    archive_dir = output_dir / "_pre_threshold_fix_archive"
    if not archive_dir.exists():
        archive_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("pilot_summary.csv", "verification_and_runtime.json"):
            src = output_dir / fname
            if src.exists():
                shutil.copy2(src, archive_dir / fname)
        for cond in PILOT_CONDITIONS:
            for clf in PILOT_CLASSIFIERS:
                cand_src = output_dir / cond / clf
                cand_dst = archive_dir / cond / clf
                cand_dst.mkdir(parents=True, exist_ok=True)
                for jname in ("aggregate_metrics.json", "deployment_threshold.json"):
                    if (cand_src / jname).exists():
                        shutil.copy2(cand_src / jname, cand_dst / jname)

    # 2. Recompute tau_deploy, pooled_oof_calibrated_f1, and pooled_cross_fitted_f1 from saved OOFs only
    corrections: list[dict[str, Any]] = []
    updated_summary_rows: list[dict[str, Any]] = []
    ref_oof = pd.read_parquet(output_dir / "B0" / "LogReg" / "oof_predictions.parquet").sort_values("sample_id").reset_index(drop=True)

    for cond in PILOT_CONDITIONS:
        for clf in PILOT_CLASSIFIERS:
            cand_dir = output_dir / cond / clf
            oof_df = pd.read_parquet(cand_dir / "oof_predictions.parquet").sort_values("sample_id").reset_index(drop=True)
            assert (oof_df["sample_id"].to_numpy() == ref_oof["sample_id"].to_numpy()).all()
            assert (oof_df["y_true"].to_numpy() == ref_oof["y_true"].to_numpy()).all()
            assert (oof_df["fold_id"].to_numpy() == ref_oof["fold_id"].to_numpy()).all()

            with open(cand_dir / "aggregate_metrics.json", encoding="utf-8") as f:
                agg = json.load(f)
            with open(cand_dir / "deployment_threshold.json", encoding="utf-8") as f:
                old_tau = float(json.load(f)["tau_deploy"])

            old_pooled_f1 = float(agg["pooled_oof_calibrated_f1"])
            pooled_cf_f1 = float(f1_score(oof_df["y_true"], oof_df["y_pred"], zero_division=0))

            cal_meta = calibrate_deployment_threshold(
                oof_df["y_true"].to_numpy(),
                oof_df["y_prob"].to_numpy(),
                tie_break_order=tie_break_order,
            )
            new_tau = float(cal_meta["tau_deploy"])
            new_pooled_f1 = float(cal_meta["pooled_oof_calibrated_f1"])

            if cond == "B0":
                # Verify B0 already matched official M3 calibrate_deployment_threshold
                if abs(new_tau - old_tau) > 1e-12 or abs(new_pooled_f1 - old_pooled_f1) > 1e-12:
                    raise RuntimeError(f"B0/{clf} mismatch during recompute: {old_tau} vs {new_tau}")

            agg["pooled_cross_fitted_f1"] = pooled_cf_f1
            agg["pooled_oof_calibrated_f1"] = new_pooled_f1
            agg["tau_deploy"] = new_tau

            with open(cand_dir / "aggregate_metrics.json", "w", encoding="utf-8") as f:
                json.dump(agg, f, indent=2)
            with open(cand_dir / "deployment_threshold.json", "w", encoding="utf-8") as f:
                json.dump({"tau_deploy": new_tau}, f, indent=2)

            updated_summary_rows.append(agg)
            corrections.append({
                "condition": cond,
                "classifier": clf,
                "old_tau_deploy_mean_fold_tau": old_tau,
                "new_tau_deploy_pooled_oof_opt": new_tau,
                "old_pooled_oof_calibrated_f1": old_pooled_f1,
                "new_pooled_oof_calibrated_f1": new_pooled_f1,
                "pooled_cross_fitted_f1": pooled_cf_f1,
                "cross_fitted_attack_f1_unchanged": float(agg["cross_fitted_attack_f1"]),
            })

    pd.DataFrame(updated_summary_rows).to_csv(output_dir / "pilot_summary.csv", index=False)

    # 3. Verify actual B2 majority sample_ids are a strict subset of B3 across all 25 training partitions
    _, y_dev, _, cg_dev, sid_dev = load_and_verify_dataset(
        data_cfg, model_cfg, allowed_partitions=("development",)
    )
    fold_map = get_development_folds(data_cfg, strategy=data_cfg["splitting"]["strategy"], k="auto")
    y_dev_arr = y_dev.to_numpy(dtype=int)
    sid_dev_arr = sid_dev.to_numpy()
    fold_ids = sorted(fold_map.keys())

    subset_checks = []
    for k in fold_ids:
        mask_outer_train = ~cg_dev.isin(set(fold_map[k])).to_numpy()
        y_outer_train = y_dev_arr[mask_outer_train]
        cg_outer_train = cg_dev.iloc[mask_outer_train].copy()
        sid_outer_train = sid_dev_arr[mask_outer_train]

        # Outer partition (inner_fold=0)
        out_seed = make_fold_sampling_seed(base_seed, outer_fold_k=k, inner_fold_j=0)
        keep_b2_out, _ = undersample_majority_subset_nested(y_outer_train, sid_outer_train, 10, out_seed)
        keep_b3_out, _ = undersample_majority_subset_nested(y_outer_train, sid_outer_train, 30, out_seed)
        b2_neg = set(sid_outer_train[keep_b2_out][y_outer_train[keep_b2_out] == 0])
        b3_neg = set(sid_outer_train[keep_b3_out][y_outer_train[keep_b3_out] == 0])
        subset_checks.append(b2_neg.issubset(b3_neg))

        for j in [x for x in fold_ids if x != k]:
            in_train_mask = ~cg_outer_train.isin(set(fold_map[j])).to_numpy()
            y_in_train = y_outer_train[in_train_mask]
            sid_in_train = sid_outer_train[in_train_mask]
            in_seed = make_fold_sampling_seed(base_seed, outer_fold_k=k, inner_fold_j=j)
            keep_b2_in, _ = undersample_majority_subset_nested(y_in_train, sid_in_train, 10, in_seed)
            keep_b3_in, _ = undersample_majority_subset_nested(y_in_train, sid_in_train, 30, in_seed)
            b2_in_neg = set(sid_in_train[keep_b2_in][y_in_train[keep_b2_in] == 0])
            b3_in_neg = set(sid_in_train[keep_b3_in][y_in_train[keep_b3_in] == 0])
            subset_checks.append(b2_in_neg.issubset(b3_in_neg))

    if not all(subset_checks) or len(subset_checks) != 25:
        raise RuntimeError(f"B2 subset-of-B3 verification failed: {sum(subset_checks)}/{len(subset_checks)}")

    audit_payload = {
        "correction_summary": (
            "Recomputed tau_deploy and pooled_oof_calibrated_f1 for B1-B3 from saved OOF probabilities "
            "using official Milestone 3 calibrate_deployment_threshold (matching tie_break_order); "
            "preserved cross-fitted predictions, fold thresholds, AP, ROC-AUC, confusion matrices, and paired differences; "
            "explicitly separated pooled_cross_fitted_f1 from pooled_oof_calibrated_f1."
        ),
        "pre_fix_archive_dir": str(archive_dir),
        "b2_majority_subset_of_b3_verified_partitions": len(subset_checks),
        "b2_majority_subset_of_b3_all_passed": all(subset_checks),
        "corrections": corrections,
    }
    with open(output_dir / "threshold_correction_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    with open(output_dir / "verification_and_runtime.json", encoding="utf-8") as f:
        verif = json.load(f)
    verif["b2_majority_subset_of_b3_verified_partitions"] = len(subset_checks)
    verif["b2_majority_subset_of_b3_all_passed"] = True
    verif["threshold_calibration_method"] = "official M3 calibrate_deployment_threshold on pooled OOF probabilities"
    verif["paired_differences_fpr_sign_convention"] = (
        "wins counts diff > 0 (higher FPR) and losses counts diff < 0 (lower FPR / improvement)"
    )
    verif["conclusion"] = (
        "The tested class-imbalance treatments (B1 unweighted, B2 1:10, B3 1:30) did not consistently "
        "improve discrimination over the weighted baseline B0 under the tested configurations."
    )
    with open(output_dir / "verification_and_runtime.json", "w", encoding="utf-8") as f:
        json.dump(verif, f, indent=2)

    logger.info("Completed threshold recomputation & B2 subset-of-B3 audit -> %s", output_dir)
    return audit_payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Milestone 3.1B Development-Only Class Imbalance Pilot")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "outputs" / "milestone_3_1" / "imbalance_pilot",
    )
    parser.add_argument("--recompute-thresholds-from-saved", action="store_true")
    args = parser.parse_args()
    if args.recompute_thresholds_from_saved:
        recompute_thresholds_and_audit_from_saved(output_dir=args.output_dir)
    else:
        run_imbalance_pilot(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
