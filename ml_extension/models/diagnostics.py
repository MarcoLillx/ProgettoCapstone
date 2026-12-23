"""Comprehensive diagnostic reporting, curve & score distribution generation, threshold sensitivity, and verification suite for Milestone 2.

Does not alter primary leaderboard rankings or threshold calibration protocol.
Outputs are cleanly placed inside `diagnostics/` and `adversarial_schema/` within the target run directory.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix as sk_confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from ml_extension.models.metrics import compute_comprehensive_metrics

logger = logging.getLogger(__name__)


def classify_behavior(
    predicted_positive_rate: float,
    fpr: float,
    attack_recall: float,
    pr_auc: float,
    roc_auc: float,
    attack_base_rate: float,
) -> str:
    """Classify model behavior enforcing strict precedence:

    1. alarm-all / near alarm-all: if predicted_positive_rate > 0.90 or fpr > 0.90
    2. miss-all / near miss-all: if predicted_positive_rate < 0.01 or attack_recall < 0.05
    3. weakly_discriminative: if abs(pr_auc - attack_base_rate) < 0.02 (or pr_auc < 1.5 * attack_base_rate) or abs(roc_auc - 0.50) < 0.05
    4. meaningfully_discriminative: otherwise
    """
    # 1. Alarm-all check
    if predicted_positive_rate > 0.90 or fpr > 0.90:
        return "alarm-all"

    # 2. Miss-all check
    if predicted_positive_rate < 0.01 or attack_recall < 0.05:
        return "miss-all"

    # 3. Weakly discriminative check
    pr_diff = abs(pr_auc - attack_base_rate)
    roc_diff = abs(roc_auc - 0.50)
    if pr_diff < 0.02 or (pr_auc < 1.5 * attack_base_rate) or roc_diff < 0.05:
        return "weakly_discriminative"

    # 4. Meaningfully discriminative
    return "meaningfully_discriminative"


def generate_curves_and_distributions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    split_name: str,
    feature_config: str,
    classifier_name: str,
    output_dir: Path,
    generate_plots: bool = True,
) -> None:
    """Generate CSV datasets (and optional PNG plots) for PR curve, ROC curve, and score distribution."""
    curves_dir = output_dir / "curves"
    scores_dir = output_dir / "score_distributions"
    curves_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{feature_config}_{classifier_name}_{split_name}"

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    n_pos = int((y_true_arr == 1).sum())
    n_neg = int((y_true_arr == 0).sum())

    # 1. PR Curve
    if n_pos > 0:
        prec, rec, th_pr = precision_recall_curve(y_true_arr, y_prob_arr)
        th_pr_padded = np.append(th_pr, 1.0)
        df_pr = pd.DataFrame({"precision": prec, "recall": rec, "threshold": th_pr_padded})
        df_pr.to_csv(curves_dir / f"pr_curve_{prefix}.csv", index=False)

        if generate_plots:
            plt.figure(figsize=(6, 5))
            plt.plot(rec, prec, label=f"PR curve (n_pos={n_pos})", color="blue")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(f"Precision-Recall Curve - {prefix}")
            plt.grid(True, alpha=0.3)
            plt.legend(loc="best")
            plt.tight_layout()
            plt.savefig(curves_dir / f"pr_curve_{prefix}.png", dpi=150)
            plt.close()
    else:
        df_pr = pd.DataFrame({"precision": [0.0], "recall": [0.0], "threshold": [0.0]})
        df_pr.to_csv(curves_dir / f"pr_curve_{prefix}.csv", index=False)

    # 2. ROC Curve
    if n_pos > 0 and n_neg > 0:
        fpr_arr, tpr_arr, th_roc = roc_curve(y_true_arr, y_prob_arr)
        df_roc = pd.DataFrame({"fpr": fpr_arr, "tpr": tpr_arr, "threshold": th_roc})
        df_roc.to_csv(curves_dir / f"roc_curve_{prefix}.csv", index=False)

        if generate_plots:
            plt.figure(figsize=(6, 5))
            plt.plot(fpr_arr, tpr_arr, label="ROC curve", color="darkorange")
            plt.plot([0, 1], [0, 1], "k--", label="Random (0.5)")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curve - {prefix}")
            plt.grid(True, alpha=0.3)
            plt.legend(loc="best")
            plt.tight_layout()
            plt.savefig(curves_dir / f"roc_curve_{prefix}.png", dpi=150)
            plt.close()
    else:
        df_roc = pd.DataFrame({"fpr": [0.0], "tpr": [0.0], "threshold": [0.0]})
        df_roc.to_csv(curves_dir / f"roc_curve_{prefix}.csv", index=False)

    # 3. Score Distribution
    df_scores = pd.DataFrame({"y_true": y_true_arr, "y_prob": y_prob_arr})
    df_scores.to_csv(scores_dir / f"score_dist_{prefix}.csv", index=False)

    if generate_plots:
        plt.figure(figsize=(7, 4.5))
        probs_neg = y_prob_arr[y_true_arr == 0]
        probs_pos = y_prob_arr[y_true_arr == 1]
        if len(probs_neg) > 0:
            plt.hist(probs_neg, bins=50, range=(0, 1), alpha=0.6, color="blue", label=f"Normal (n={len(probs_neg)})", density=True)
        if len(probs_pos) > 0:
            plt.hist(probs_pos, bins=50, range=(0, 1), alpha=0.6, color="red", label=f"Attack (n={len(probs_pos)})", density=True)
        plt.xlabel("Predicted Probability (Attack)")
        plt.ylabel("Density")
        plt.title(f"Score Distribution - {prefix}")
        plt.yscale("log")
        plt.grid(True, alpha=0.3)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(scores_dir / f"score_dist_{prefix}.png", dpi=150)
        plt.close()


def compute_threshold_sensitivity(
    y_true_dev: np.ndarray,
    y_prob_dev: np.ndarray,
    y_true_val: np.ndarray,
    y_prob_val: np.ndarray,
    feature_config: str,
    classifier_name: str,
) -> list[dict[str, Any]]:
    """Compute candidate thresholds solely from development OOF predictions and evaluate on attack_validation."""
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

    # Vectorized confusion-matrix counts across all candidate_taus in O(N log N + M log N),
    # preserving exact behavior of the per-threshold sklearn loop (~4,000x faster on 116k rows).
    n_total = len(y_true_d)
    n_pos = int((y_true_d == 1).sum())
    n_neg = int((y_true_d == 0).sum())

    order = np.argsort(y_prob_d, kind="mergesort")
    sorted_probs = y_prob_d[order]
    sorted_y = y_true_d[order]

    cum_pos_right = np.empty(n_total + 1, dtype=np.int64)
    cum_pos_right[-1] = 0
    cum_pos_right[:-1] = np.cumsum(sorted_y[::-1], dtype=np.int64)[::-1]

    cum_neg_right = np.empty(n_total + 1, dtype=np.int64)
    cum_neg_right[-1] = 0
    cum_neg_right[:-1] = np.cumsum((1 - sorted_y)[::-1], dtype=np.int64)[::-1]

    idxs = np.searchsorted(sorted_probs, candidate_taus, side="left")
    tp_arr = cum_pos_right[idxs].astype(float)
    fp_arr = cum_neg_right[idxs].astype(float)
    fn_arr = float(n_pos) - tp_arr
    tn_arr = float(n_neg) - fp_arr

    # Match sklearn f1_score(pos_label=1, zero_division=0) & average="weighted"
    with np.errstate(divide="ignore", invalid="ignore"):
        prec_1 = np.where((tp_arr + fp_arr) > 0, tp_arr / (tp_arr + fp_arr), 0.0)
        rec_1 = np.where((tp_arr + fn_arr) > 0, tp_arr / (tp_arr + fn_arr), 0.0)
        f1_arr = np.where((prec_1 + rec_1) > 0, 2.0 * prec_1 * rec_1 / (prec_1 + rec_1), 0.0)

        prec_0 = np.where((tn_arr + fn_arr) > 0, tn_arr / (tn_arr + fn_arr), 0.0)
        rec_0 = np.where((tn_arr + fp_arr) > 0, tn_arr / (tn_arr + fp_arr), 0.0)
        f0_arr = np.where((prec_0 + rec_0) > 0, 2.0 * prec_0 * rec_0 / (prec_0 + rec_0), 0.0)

        wf1_arr = (
            (float(n_neg) * f0_arr + float(n_pos) * f1_arr) / float(n_total)
            if n_total > 0 else np.zeros_like(f1_arr)
        )
        tpr_arr = tp_arr / float(n_pos) if n_pos > 0 else np.zeros_like(tp_arr)
        tnr_arr = tn_arr / float(n_neg) if n_neg > 0 else np.zeros_like(tn_arr)
        fpr_arr = fp_arr / float(n_neg) if n_neg > 0 else np.zeros_like(fp_arr)
        bal_arr = 0.5 * (tpr_arr + tnr_arr)

    # np.argmax returns the first index achieving the strict maximum (matching `if score > best`)
    tau_max_f1 = float(candidate_taus[int(np.argmax(f1_arr))]) if len(candidate_taus) > 0 else 0.5
    tau_max_wf1 = float(candidate_taus[int(np.argmax(wf1_arr))]) if len(candidate_taus) > 0 else 0.5
    tau_max_bal = float(candidate_taus[int(np.argmax(bal_arr))]) if len(candidate_taus) > 0 else 0.5

    idx_001 = np.flatnonzero(fpr_arr <= 0.01)
    tau_fpr_001 = float(candidate_taus[int(idx_001[0])]) if len(idx_001) > 0 else 1.0
    idx_005 = np.flatnonzero(fpr_arr <= 0.05)
    tau_fpr_005 = float(candidate_taus[int(idx_005[0])]) if len(idx_005) > 0 else 1.0
    idx_010 = np.flatnonzero(fpr_arr <= 0.10)
    tau_fpr_010 = float(candidate_taus[int(idx_010[0])]) if len(idx_010) > 0 else 1.0

    rules = [
        ("max_attack_f1", tau_max_f1),
        ("max_weighted_f1", tau_max_wf1),
        ("max_balanced_accuracy", tau_max_bal),
        ("max_fpr_0.01", tau_fpr_001),
        ("max_fpr_0.05", tau_fpr_005),
        ("max_fpr_0.10", tau_fpr_010),
    ]

    rows = []
    for rule_name, tau_val in rules:
        preds_d = (y_prob_d >= tau_val).astype(int)
        m_dev = compute_comprehensive_metrics(y_true_d, preds_d, y_prob_d)

        preds_v = (y_prob_v >= tau_val).astype(int)
        m_val = compute_comprehensive_metrics(y_true_v, preds_v, y_prob_v)

        rows.append({
            "feature_config": feature_config,
            "classifier": classifier_name,
            "threshold_rule": rule_name,
            "threshold_value": tau_val,
            "dev_attack_f1": m_dev["attack_f1"],
            "dev_weighted_f1": m_dev["weighted_f1"],
            "dev_balanced_accuracy": m_dev["balanced_accuracy"],
            "dev_attack_precision": m_dev["attack_precision"],
            "dev_attack_recall": m_dev["attack_recall"],
            "dev_fpr": m_dev["fpr"],
            "val_attack_f1": m_val["attack_f1"],
            "val_weighted_f1": m_val["weighted_f1"],
            "val_balanced_accuracy": m_val["balanced_accuracy"],
            "val_attack_precision": m_val["attack_precision"],
            "val_attack_recall": m_val["attack_recall"],
            "val_fpr": m_val["fpr"],
        })
    return rows


def derive_expected_candidates(run_dir: Path) -> list[tuple[str, str]]:
    """Derive the ordered list of expected (feature_config, classifier_name) pairs.

    Reads from `run_dir / run_config.json` (`model_config`) when present, so
    5-classifier runs including `FeatureTokenTransformer` are automatically
    validated alongside 4-classifier classical runs. Falls back to
    `leaderboard.csv` only for minimal unit-test fixtures lacking `run_config.json`,
    and fails closed if neither source defines candidates.
    """
    rc_path = run_dir / "run_config.json"
    if rc_path.exists():
        with open(rc_path, encoding="utf-8") as f:
            rc = json.load(f)
        mcfg = rc.get("model_config", {})
        fcs = list(mcfg.get("feature_configs", []))
        clfs = list(mcfg.get("active_classifiers", []))
        if mcfg.get("enable_transformer", False) and "FeatureTokenTransformer" not in clfs:
            clfs.append("FeatureTokenTransformer")
        defined_clfs = mcfg.get("classifiers")
        if isinstance(defined_clfs, dict) and defined_clfs:
            clfs = [c for c in clfs if c in defined_clfs]
        candidates = [(str(fc), str(cn)) for fc in fcs for cn in clfs]
        if not candidates:
            raise ValueError(f"run_config.json in {run_dir} defines 0 expected candidates.")
        return candidates

    lb_path = run_dir / "leaderboard.csv"
    if lb_path.exists():
        df_lb = pd.read_csv(lb_path)
        cn_col = "classifier_name" if "classifier_name" in df_lb.columns else "classifier"
        candidates = [(str(r["feature_config"]), str(r[cn_col])) for _, r in df_lb.iterrows()]
        if not candidates:
            raise ValueError(f"leaderboard.csv in {run_dir} defines 0 expected candidates.")
        return candidates

    raise FileNotFoundError(
        f"Cannot derive expected candidates for diagnostics: neither run_config.json nor leaderboard.csv found in {run_dir}"
    )


def _resolve_split_manifest_fail_closed(run_dir: Path, canonical_parquet_path: Path) -> Path:
    """Resolve `canonical_split.csv` (and `selected_split_manifest.json` for configured runs) or fail closed."""
    if not canonical_parquet_path.exists():
        raise FileNotFoundError(f"Canonical parquet missing at {canonical_parquet_path}")

    strategy = "chronological_grouped_v2"
    rc_path = run_dir / "run_config.json"
    has_run_config = rc_path.exists()
    if has_run_config:
        with open(rc_path, encoding="utf-8") as f:
            rc = json.load(f)
        strategy = str(rc.get("model_config", {}).get("strategy", strategy))

    candidate_paths = [
        canonical_parquet_path.parent.parent / "splits" / strategy / "canonical_split.csv",
        canonical_parquet_path.parent / "splits" / strategy / "canonical_split.csv",
    ]
    df_split_path = next((p for p in candidate_paths if p.exists()), None)
    if df_split_path is None:
        raise FileNotFoundError(
            f"Split manifest canonical_split.csv for strategy '{strategy}' not found at expected locations: "
            f"{[str(p) for p in candidate_paths]}"
        )

    if has_run_config:
        selected_manifest_path = df_split_path.parent.parent / "selected_split_manifest.json"
        if not selected_manifest_path.exists():
            raise FileNotFoundError(
                f"Split manifest selected_split_manifest.json missing at {selected_manifest_path}"
            )

    return df_split_path


def _is_attack_validation_expected(run_dir: Path) -> bool:
    """Determine whether attack_validation artifacts are required for every candidate."""
    rc_path = run_dir / "run_config.json"
    if rc_path.exists():
        with open(rc_path, encoding="utf-8") as f:
            rc = json.load(f)
        p2 = rc.get("model_config", {}).get("allowed_partitions", {}).get("phase_2", [])
        return "attack_validation" in p2
    lb_path = run_dir / "leaderboard.csv"
    if lb_path.exists():
        df_lb = pd.read_csv(lb_path)
        return "attack_validation_f1" in df_lb.columns
    return False


def verify_sanity_checks(
    run_dir: Path,
    canonical_parquet_path: Path,
    candidates: list[tuple[str, str]] | None = None,
    data_yaml_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the 7 mandatory sanity checks including direct canonical label reloading and fold verification.

    Fails closed if the split manifest or canonical parquet is missing, and fails checks
    loudly if any expected candidate or required candidate artifact is missing.
    """
    logger.info("Executing 7 mandatory sanity checks on run: %s", run_dir)
    if candidates is None:
        candidates = derive_expected_candidates(run_dir)
    if not candidates:
        raise ValueError("candidates list for verify_sanity_checks must be non-empty.")

    df_split_path = _resolve_split_manifest_fail_closed(run_dir, canonical_parquet_path)

    report: dict[str, Any] = {
        "all_passed": True,
        "expected_candidates_count": len(candidates),
        "missing_artifacts": [],
        "checks": {},
    }

    _PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    df_sp = pd.read_csv(df_split_path, usecols=["sample_id", "partition", "model_eligible", "continuity_group"])
    final_test_ids = set(df_sp[df_sp["partition"] == "final_test"]["sample_id"])
    expected_dev_sample_ids = set(
        df_sp[(df_sp["partition"] == "development") & (df_sp["model_eligible"] == True)]["sample_id"]
    )
    sid_to_cg: dict[Any, str] = dict(zip(df_sp["sample_id"], df_sp["continuity_group"]))

    df_lbl = pd.read_parquet(canonical_parquet_path, columns=["sample_id", "binary_label"])
    canonical_labels = dict(zip(df_lbl["sample_id"], df_lbl["binary_label"]))

    expect_attack_val = _is_attack_validation_expected(run_dir)

    leakage_violations = 0
    sample_id_mismatches = 0
    oof_count_checks = []
    oof_exact_match_checks = []
    fold_overlap_violations = 0
    fold_no_attack_violations = 0
    forbidden_feature_violations = 0
    missing_artifacts: list[str] = []
    forbidden_columns = {"binary_label", "sample_id", "timestamp_raw", "P1SA1", "Plant", "Attack Id", "Intent"} | {f"PLC{i}" for i in range(1, 7)}

    if data_yaml_path is None:
        data_yaml_path = canonical_parquet_path.parent.parent.parent / "configs" / "data.yaml"
        if not data_yaml_path.exists():
            data_yaml_path = _PROJECT_ROOT / "configs" / "data.yaml"

    if data_yaml_path.exists():
        try:
            with open(data_yaml_path, encoding="utf-8") as f:
                data_cfg = yaml.safe_load(f)
            feats_cfg = data_cfg.get("features", {})
            for k in ("audit_metadata", "direct_leakage", "potentially_indirect_leakage", "ambiguous_audit_only"):
                forbidden_columns.update(feats_cfg.get(k, []))
            fs_path = data_yaml_path.parent.parent / data_cfg.get("output", {}).get("manifests_dir", "dataset/manifests") / "feature_schema.csv"
            if not fs_path.exists():
                fs_path = _PROJECT_ROOT / "dataset" / "manifests" / "feature_schema.csv"
            if fs_path.exists():
                fs_df = pd.read_csv(fs_path)
                forbidden_columns.update(fs_df.loc[fs_df["allowed_as_model_feature"] == False, "feature_name"].tolist())
        except Exception as e:
            logger.warning("Could not parse data.yaml or feature_schema.csv for forbidden features: %s", e)

    for fc, cn in candidates:
        cand_dir = run_dir / fc / cn
        dev_dir = cand_dir / "development"
        val_dir = cand_dir / "attack_validation"

        if not dev_dir.exists():
            missing_artifacts.append(f"{fc}/{cn}/development")
            oof_exact_match_checks.append(False)
            continue

        oof_path = dev_dir / "oof_predictions.parquet"
        if not oof_path.exists():
            missing_artifacts.append(f"{fc}/{cn}/development/oof_predictions.parquet")
            oof_exact_match_checks.append(False)
        else:
            df_oof = pd.read_parquet(oof_path)
            oof_count_checks.append(len(df_oof))
            if "sample_id" in df_oof.columns:
                oof_sids = set(df_oof["sample_id"])
                is_exact = (len(df_oof) == len(oof_sids)) and (oof_sids == expected_dev_sample_ids)
                oof_exact_match_checks.append(is_exact)

                sids = df_oof["sample_id"]
                leakage_violations += int(sids.isin(final_test_ids).sum())
                mapped = sids.map(canonical_labels)
                valid_mask = mapped.notna()
                sample_id_mismatches += int(
                    (df_oof.loc[valid_mask, "y_true"].astype(int) != mapped[valid_mask].astype(int)).sum()
                )
            else:
                oof_exact_match_checks.append(False)

        # Require at least one fold_* directory and required fold JSON artifacts
        fold_dirs = sorted([p for p in dev_dir.glob("fold_*") if p.is_dir()])
        if not fold_dirs:
            missing_artifacts.append(f"{fc}/{cn}/development/fold_*")
        for fold_p in fold_dirs:
            tr_json = fold_p / "train_sample_ids.json"
            va_json = fold_p / "val_sample_ids.json"
            if not tr_json.exists() or not va_json.exists():
                missing_artifacts.append(f"{fc}/{cn}/development/{fold_p.name}/train_or_val_sample_ids.json")
            else:
                with open(tr_json, encoding="utf-8") as f:
                    tr_ids = set(json.load(f))
                with open(va_json, encoding="utf-8") as f:
                    va_ids = set(json.load(f))
                if not tr_ids.isdisjoint(va_ids):
                    fold_overlap_violations += 1
                if sid_to_cg:
                    tr_cgs = {sid_to_cg[sid] for sid in tr_ids if sid in sid_to_cg}
                    va_cgs = {sid_to_cg[sid] for sid in va_ids if sid in sid_to_cg}
                    if not tr_cgs.isdisjoint(va_cgs):
                        fold_overlap_violations += 1
                if any(sid in final_test_ids for sid in tr_ids | va_ids):
                    leakage_violations += 1
                if sum(canonical_labels.get(sid, 0) == 1 for sid in tr_ids) == 0:
                    fold_no_attack_violations += 1
                if sum(canonical_labels.get(sid, 0) == 1 for sid in va_ids) == 0:
                    fold_no_attack_violations += 1

            feat_json = fold_p / "retained_features.json"
            if not feat_json.exists():
                missing_artifacts.append(f"{fc}/{cn}/development/{fold_p.name}/retained_features.json")
            else:
                with open(feat_json, encoding="utf-8") as f:
                    feats = json.load(f)
                if any(f_col in forbidden_columns for f_col in feats):
                    forbidden_feature_violations += 1

        if expect_attack_val or val_dir.exists():
            val_pred_path = val_dir / "predictions.parquet"
            val_feat_json = val_dir / "retained_features.json"
            if not val_pred_path.exists():
                missing_artifacts.append(f"{fc}/{cn}/attack_validation/predictions.parquet")
            else:
                df_val = pd.read_parquet(val_pred_path)
                if "sample_id" in df_val.columns:
                    sids_v = df_val["sample_id"]
                    leakage_violations += int(sids_v.isin(final_test_ids).sum())
                    mapped_v = sids_v.map(canonical_labels)
                    valid_mask_v = mapped_v.notna()
                    sample_id_mismatches += int(
                        (df_val.loc[valid_mask_v, "y_true"].astype(int) != mapped_v[valid_mask_v].astype(int)).sum()
                    )
            if not val_feat_json.exists():
                missing_artifacts.append(f"{fc}/{cn}/attack_validation/retained_features.json")
            else:
                with open(val_feat_json, encoding="utf-8") as f:
                    val_feats = json.load(f)
                if any(f_col in forbidden_columns for f_col in val_feats):
                    forbidden_feature_violations += 1

    # Check 7: Leaderboard exists, covers all expected candidates, is sorted descending by
    # cross_fitted_attack_f1, and tau_deploy matches each candidate's deployment_threshold.json.
    lb_path = run_dir / "leaderboard.csv"
    lb_passed = True
    lb_details = "leaderboard.csv verified monotonic, complete across expected candidates, and tau_deploy matched development."
    if not lb_path.exists():
        lb_passed = False
        lb_details = "leaderboard.csv is missing."
        missing_artifacts.append("leaderboard.csv")
    else:
        df_lb = pd.read_csv(lb_path)
        cn_col = "classifier_name" if "classifier_name" in df_lb.columns else "classifier"
        lb_pairs = [(str(r["feature_config"]), str(r[cn_col])) for _, r in df_lb.iterrows()]
        if set(lb_pairs) != set(candidates) or len(lb_pairs) != len(candidates):
            lb_passed = False
            lb_details = f"leaderboard.csv candidate set {lb_pairs} does not match expected candidates {candidates}."
        elif "cross_fitted_attack_f1" in df_lb.columns:
            scores = df_lb["cross_fitted_attack_f1"].tolist()
            if scores != sorted(scores, reverse=True):
                lb_passed = False
                lb_details = "leaderboard.csv is not sorted descending by cross_fitted_attack_f1."
        if lb_passed:
            for _, row in df_lb.iterrows():
                fc = row.get("feature_config")
                cn = row.get("classifier_name", row.get("classifier"))
                tau_lb = float(row.get("tau_deploy", -1.0))
                dev_tau_path = run_dir / str(fc) / str(cn) / "development" / "deployment_threshold.json"
                if not dev_tau_path.exists():
                    lb_passed = False
                    lb_details = f"deployment_threshold.json missing for {fc}/{cn}"
                    missing_artifacts.append(f"{fc}/{cn}/development/deployment_threshold.json")
                    break
                with open(dev_tau_path, encoding="utf-8") as f:
                    dev_tau_data = json.load(f)
                tau_dev = float(dev_tau_data.get("tau_deploy", -2.0))
                if abs(tau_lb - tau_dev) > 1e-6:
                    lb_passed = False
                    lb_details = f"tau_deploy mismatch between leaderboard and dev artifact for {fc}/{cn}"
                    break

    report["missing_artifacts"] = missing_artifacts
    no_missing = len(missing_artifacts) == 0

    report["checks"]["check_1_one_oof_prediction_per_dev_sample"] = {
        "passed": len(oof_exact_match_checks) == len(candidates) and all(oof_exact_match_checks),
        "details": (
            f"All {len(candidates)} expected OOF predictions present and match development sample IDs: "
            f"{len(oof_exact_match_checks) == len(candidates) and all(oof_exact_match_checks)} "
            f"(counts: {oof_count_checks}; missing_artifacts: {missing_artifacts})"
        ),
    }
    report["checks"]["check_2_canonical_label_and_prediction_alignment"] = {
        "passed": no_missing and sample_id_mismatches == 0,
        "details": f"Found {sample_id_mismatches} rows where prediction y_true did not match reloaded canonical binary_label.",
    }
    report["checks"]["check_3_zero_final_test_leakage"] = {
        "passed": no_missing and leakage_violations == 0,
        "details": f"Found {leakage_violations} final_test sample IDs across all prediction and fold ID artifacts.",
    }
    report["checks"]["check_4_zero_continuity_group_overlap"] = {
        "passed": no_missing and fold_overlap_violations == 0,
        "details": f"Found {fold_overlap_violations} train/val sample ID or continuity group overlaps across fold directories.",
    }
    report["checks"]["check_5_every_fold_has_attack_rows"] = {
        "passed": no_missing and fold_no_attack_violations == 0,
        "details": f"Found {fold_no_attack_violations} train/val folds containing 0 attack instances.",
    }
    report["checks"]["check_6_retained_features_contain_no_metadata_or_leakage"] = {
        "passed": no_missing and forbidden_feature_violations == 0,
        "details": f"Found {forbidden_feature_violations} fold/val models retaining forbidden metadata or leakage columns.",
    }
    report["checks"]["check_7_attack_validation_not_used_for_selection_or_ranking"] = {
        "passed": lb_passed and no_missing,
        "details": lb_details,
    }

    if not all(c["passed"] for c in report["checks"].values()) or not no_missing:
        report["all_passed"] = False

    return report


def generate_adversarial_schema(output_dir: Path) -> Path:
    """Create empty/schema-only CSV template for future adversarial evaluation without running attacks."""
    schema_dir = output_dir / "adversarial_schema"
    schema_dir.mkdir(parents=True, exist_ok=True)
    schema_path = schema_dir / "adversarial_metrics_schema.csv"

    headers = [
        "Model", "Feature_Config", "Attack", "F1_clean", "F1_adv", "Drop",
        "Attack_Time_seconds", "Similarity", "ASR", "n_attempted", "n_successful",
        "mean_l0", "mean_l2", "mean_linf", "mean_queries"
    ]
    with open(schema_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
    logger.info("Created adversarial metrics schema at: %s", schema_path)
    return schema_path


def run_diagnostics_pipeline(
    run_dir: Path,
    canonical_parquet_path: Path | None = None,
    data_yaml_path: Path | None = None,
    generate_plots: bool = True,
    include_adversarial_schema: bool = True,
) -> Path:
    """Orchestrate full diagnostic summary, curves, threshold sensitivity, and verification report.

    Places all outputs non-destructively under `run_dir/diagnostics/` (and `run_dir/adversarial_schema/`
    when `include_adversarial_schema=True`).
    """
    if canonical_parquet_path is None:
        canonical_parquet_path = run_dir.parent.parent.parent / "dataset" / "canonical" / "ciss_raw_canonical.parquet"

    diag_dir = run_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    # Fail closed upfront if split manifest / canonical parquet is missing,
    # and derive expected candidates dynamically from run_config.json (including Transformer when enabled).
    _resolve_split_manifest_fail_closed(run_dir, canonical_parquet_path)
    candidates = derive_expected_candidates(run_dir)
    expect_attack_val = _is_attack_validation_expected(run_dir)

    summary_rows = []
    sensitivity_rows = []

    for fc, cn in candidates:
        cand_dir = run_dir / fc / cn
        dev_dir = cand_dir / "development"
        val_dir = cand_dir / "attack_validation"

        if not (dev_dir / "oof_predictions.parquet").exists():
            continue

        df_oof = pd.read_parquet(dev_dir / "oof_predictions.parquet")
        y_true_d = df_oof["y_true"].to_numpy(dtype=int)
        y_prob_d = df_oof["y_prob"].to_numpy(dtype=float)
        y_pred_d = df_oof["y_pred"].to_numpy(dtype=int)

        m_dev = compute_comprehensive_metrics(y_true_d, y_pred_d, y_prob_d)
        m_dev["attack_base_rate"] = float((y_true_d == 1).sum() / len(y_true_d))
        m_dev["predicted_positive_rate"] = float((y_pred_d == 1).sum() / len(y_pred_d))
        b_dev = classify_behavior(
            m_dev["predicted_positive_rate"], m_dev["fpr"], m_dev["attack_recall"],
            m_dev["pr_auc"], m_dev["roc_auc"], m_dev["attack_base_rate"]
        )

        summary_rows.append({
            "feature_config": fc,
            "classifier": cn,
            "partition": "development_OOF",
            "attack_base_rate": m_dev["attack_base_rate"],
            "predicted_positive_rate": m_dev["predicted_positive_rate"],
            "accuracy": m_dev["accuracy"],
            "weighted_f1": m_dev["weighted_f1"],
            "macro_f1": m_dev["macro_f1"],
            "attack_precision": m_dev["attack_precision"],
            "attack_recall": m_dev["attack_recall"],
            "attack_f1": m_dev["attack_f1"],
            "balanced_accuracy": m_dev["balanced_accuracy"],
            "fpr": m_dev["fpr"],
            "fnr": m_dev["fnr"],
            "pr_auc": m_dev["pr_auc"],
            "roc_auc": m_dev["roc_auc"],
            "confusion_matrix": json.dumps(m_dev["confusion_matrix"]),
            "behavior_classification": b_dev,
        })

        generate_curves_and_distributions(
            y_true_d, y_prob_d, "development", fc, cn, diag_dir, generate_plots=generate_plots
        )

        if val_dir.exists() and (val_dir / "predictions.parquet").exists():
            df_val = pd.read_parquet(val_dir / "predictions.parquet")
            y_true_v = df_val["y_true"].to_numpy(dtype=int)
            y_prob_v = df_val["y_prob"].to_numpy(dtype=float)
            y_pred_v = df_val["y_pred"].to_numpy(dtype=int)

            m_val = compute_comprehensive_metrics(y_true_v, y_pred_v, y_prob_v)
            m_val["attack_base_rate"] = float((y_true_v == 1).sum() / len(y_true_v))
            m_val["predicted_positive_rate"] = float((y_pred_v == 1).sum() / len(y_pred_v))
            b_val = classify_behavior(
                m_val["predicted_positive_rate"], m_val["fpr"], m_val["attack_recall"],
                m_val["pr_auc"], m_val["roc_auc"], m_val["attack_base_rate"]
            )

            summary_rows.append({
                "feature_config": fc,
                "classifier": cn,
                "partition": "attack_validation",
                "attack_base_rate": m_val["attack_base_rate"],
                "predicted_positive_rate": m_val["predicted_positive_rate"],
                "accuracy": m_val["accuracy"],
                "weighted_f1": m_val["weighted_f1"],
                "macro_f1": m_val["macro_f1"],
                "attack_precision": m_val["attack_precision"],
                "attack_recall": m_val["attack_recall"],
                "attack_f1": m_val["attack_f1"],
                "balanced_accuracy": m_val["balanced_accuracy"],
                "fpr": m_val["fpr"],
                "fnr": m_val["fnr"],
                "pr_auc": m_val["pr_auc"],
                "roc_auc": m_val["roc_auc"],
                "confusion_matrix": json.dumps(m_val["confusion_matrix"]),
                "behavior_classification": b_val,
            })

            generate_curves_and_distributions(
                y_true_v, y_prob_v, "attack_validation", fc, cn, diag_dir, generate_plots=generate_plots
            )

            sens_rows = compute_threshold_sensitivity(y_true_d, y_prob_d, y_true_v, y_prob_v, fc, cn)
            sensitivity_rows.extend(sens_rows)

    if summary_rows:
        df_sum = pd.DataFrame(summary_rows)
        df_sum.to_csv(diag_dir / "diagnostic_summary.csv", index=False)
        logger.info("Saved diagnostic summary table to: %s", diag_dir / "diagnostic_summary.csv")

    if sensitivity_rows:
        df_sens = pd.DataFrame(sensitivity_rows)
        df_sens.to_csv(diag_dir / "threshold_sensitivity.csv", index=False)
        logger.info("Saved threshold sensitivity table to: %s", diag_dir / "threshold_sensitivity.csv")

    report = verify_sanity_checks(
        run_dir, canonical_parquet_path, candidates, data_yaml_path=data_yaml_path
    )
    with open(diag_dir / "sanity_check_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if not report["all_passed"]:
        failed_checks = [k for k, v in report["checks"].items() if not v["passed"]]
        raise RuntimeError(
            f"Sanity checks failed during diagnostics generation: {failed_checks} "
            f"(missing_artifacts={report.get('missing_artifacts', [])})"
        )

    if len(summary_rows) < len(candidates) * (2 if expect_attack_val else 1):
        raise RuntimeError(
            f"Incomplete diagnostic summary rows ({len(summary_rows)}) for {len(candidates)} expected candidates."
        )

    if include_adversarial_schema:
        generate_adversarial_schema(run_dir)

    logger.info("All diagnostic outputs successfully generated inside %s", diag_dir)
    return diag_dir
