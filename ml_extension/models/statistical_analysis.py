"""Statistical comparison and assumption-verification module for Milestone 3.

Checks the methodological assumptions of the standard paired t-test and
Nadeau-Bengio corrected resampled t-test BEFORE computing p-values:
- On `chronological_grouped_v2` (5 heterogeneous chronological days), both
  tests' assumptions are violated; p-values are suppressed and descriptive
  paired differences, fold variability, and limitations are reported instead.
- Only when assumptions hold (e.g., on a separate repeated i.i.d. stratified
  legacy resampling track with fixed train/test sizes and J >= 10) are
  Nadeau-Bengio p-values and Holm-Bonferroni corrections computed.
"""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def audit_chronological_grouped_assumptions(
    fold_train_counts: list[int],
    fold_val_counts: list[int],
    fold_attack_counts: list[int],
    strategy_label: str = "chronological_grouped_v2",
) -> dict[str, Any]:
    """Audit paired t-test and Nadeau-Bengio assumptions for chronological grouped CV."""
    k_folds = len(fold_val_counts)
    assert len(fold_train_counts) == k_folds == len(fold_attack_counts)

    ratios = [v / t for v, t in zip(fold_val_counts, fold_train_counts)]
    ratio_min, ratio_max = float(min(ratios)), float(max(ratios))
    ratio_spread = ratio_max - ratio_min
    val_size_ratio = float(max(fold_val_counts) / max(1, min(fold_val_counts)))
    attack_size_ratio = float(max(fold_attack_counts) / max(1, min(fold_attack_counts)))
    train_overlap_frac = (k_folds - 2) / (k_folds - 1) if k_folds > 2 else 0.0

    paired_t_checks = {
        "independent_fold_estimates": {
            "passed": False,
            "observed": f"k={k_folds} CV folds share ~{train_overlap_frac:.1%} of training continuity groups per fold pair",
            "reason": "Overlapping training folds violate the independence assumption of the standard paired t-test (Dietterich, 1998).",
        },
        "homogeneous_exchangeable_folds": {
            "passed": val_size_ratio <= 1.25 and attack_size_ratio <= 1.5,
            "observed": (
                f"val_rows range [{min(fold_val_counts)}, {max(fold_val_counts)}] "
                f"(max/min={val_size_ratio:.2f}x); "
                f"attack_rows range [{min(fold_attack_counts)}, {max(fold_attack_counts)}] "
                f"(max/min={attack_size_ratio:.2f}x)"
            ),
            "reason": "Chronological days are non-exchangeable and strongly heterogeneous in size and attack prevalence.",
        },
    }

    nadeau_bengio_checks = {
        "repeated_iid_random_resampling": {
            "passed": False,
            "observed": "Single deterministic partition of chronological continuity groups (not J repeated random subsamples)",
            "reason": "Nadeau & Bengio (2003) derived the variance correction for J repeated i.i.d. random train/test splits.",
        },
        "constant_test_to_train_ratio": {
            "passed": ratio_spread <= 0.02,
            "observed": f"n_val/n_train varies from {ratio_min:.4f} to {ratio_max:.4f} (spread={ratio_spread:.4f})",
            "reason": "The Nadeau-Bengio factor (1/J + n_test/n_train) assumes a constant test-to-train ratio across splits.",
        },
        "adequate_degrees_of_freedom": {
            "passed": k_folds >= 10,
            "observed": f"k={k_folds} folds (df={max(0, k_folds - 1)})",
            "reason": "With df=4 and non-i.i.d. daily blocks, parametric t-tests lack statistical power and normal-difference justification.",
        },
    }

    paired_t_valid = all(c["passed"] for c in paired_t_checks.values())
    nadeau_bengio_valid = all(c["passed"] for c in nadeau_bengio_checks.values())

    return {
        "protocol": strategy_label,
        "k_folds": k_folds,
        "paired_t_test": {
            "valid": paired_t_valid,
            "checks": paired_t_checks,
        },
        "nadeau_bengio_corrected_t_test": {
            "valid": nadeau_bengio_valid,
            "checks": nadeau_bengio_checks,
        },
        "p_values_computed": paired_t_valid or nadeau_bengio_valid,
        "recommended_reporting": (
            f"Suppress p-values on {strategy_label}; report per-fold Attack F1 and Average Precision (AP; column pr_auc), "
            "paired differences (mean, std, median, min, max), win/loss/tie counts, and methodological limitations."
        ),
    }


def audit_repeated_random_assumptions(
    n_train_list: list[int],
    n_test_list: list[int],
    is_repeated_random_split: bool = True,
) -> dict[str, Any]:
    """Audit assumptions for a separate repeated random stratified split benchmark."""
    j_splits = len(n_train_list)
    assert j_splits == len(n_test_list) and j_splits > 0
    ratios = [te / tr for te, tr in zip(n_test_list, n_train_list)]
    ratio_spread = float(max(ratios) - min(ratios))

    checks = {
        "repeated_random_resampling": {
            "passed": bool(is_repeated_random_split),
            "observed": f"is_repeated_random_split={is_repeated_random_split}, J={j_splits}",
        },
        "constant_test_to_train_ratio": {
            "passed": ratio_spread <= 1e-4,
            "observed": f"n_test/n_train spread={ratio_spread:.6f} (n_train={n_train_list[0]}, n_test={n_test_list[0]})",
        },
        "adequate_repeats": {
            "passed": j_splits >= 10,
            "observed": f"J={j_splits} (df={j_splits - 1})",
        },
    }
    nb_valid = all(c["passed"] for c in checks.values())
    return {
        "protocol": "legacy_repeated_stratified",
        "J_splits": j_splits,
        "paired_t_test": {
            "valid": False,
            "reason": "Repeated random splits share training/test observations across iterations; uncorrected paired t-test inflates Type I error.",
        },
        "nadeau_bengio_corrected_t_test": {
            "valid": nb_valid,
            "checks": checks,
        },
        "p_values_computed": nb_valid,
        "scope_limitation": (
            "Applies ONLY to the secondary legacy random-split benchmark (which exhibits 1 Hz temporal autocorrelation leakage) "
            "and must not be extrapolated to chronological deployment generalization."
        ),
    }


def compute_descriptive_paired_differences(
    per_fold_scores: dict[str, list[float]],
    metric_name: str = "attack_f1",
) -> pd.DataFrame:
    """Compute descriptive pairwise differences across folds without invalid p-values."""
    models = list(per_fold_scores.keys())
    rows = []
    for m_a, m_b in itertools.combinations(models, 2):
        arr_a = np.asarray(per_fold_scores[m_a], dtype=float)
        arr_b = np.asarray(per_fold_scores[m_b], dtype=float)
        if len(arr_a) != len(arr_b):
            raise ValueError(f"Fold count mismatch between {m_a} ({len(arr_a)}) and {m_b} ({len(arr_b)})")
        diffs = arr_a - arr_b
        rows.append({
            "model_a": m_a,
            "model_b": m_b,
            "metric": metric_name,
            "n_folds": len(diffs),
            "mean_a": float(np.mean(arr_a)),
            "mean_b": float(np.mean(arr_b)),
            "mean_diff_a_minus_b": float(np.mean(diffs)),
            "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "median_diff": float(np.median(diffs)),
            "min_diff": float(np.min(diffs)),
            "max_diff": float(np.max(diffs)),
            "wins_a": int(np.sum(diffs > 0)),
            "wins_b": int(np.sum(diffs < 0)),
            "ties": int(np.sum(diffs == 0)),
            "fold_diffs_json": json.dumps([float(x) for x in diffs]),
            "p_value": None,
            "p_value_holm": None,
            "significant_at_alpha": None,
            "status": "suppressed_assumptions_violated",
        })
    return pd.DataFrame(rows)


def nadeau_bengio_ttest(
    scores_a: np.ndarray | list[float],
    scores_b: np.ndarray | list[float],
    n_train: int,
    n_test: int,
) -> dict[str, float]:
    """Compute Nadeau & Bengio (2003) corrected resampled paired t-test."""
    arr_a = np.asarray(scores_a, dtype=float)
    arr_b = np.asarray(scores_b, dtype=float)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError("scores_a and scores_b must be 1D arrays of equal length.")
    j_splits = len(arr_a)
    if j_splits < 2:
        raise ValueError("Need at least 2 splits for Nadeau-Bengio t-test.")
    if n_train <= 0 or n_test <= 0:
        raise ValueError("n_train and n_test must be positive.")

    diffs = arr_a - arr_b
    mean_diff = float(np.mean(diffs))
    var_diff = float(np.var(diffs, ddof=1))
    std_diff = float(np.sqrt(var_diff))
    correction = (1.0 / j_splits) + (n_test / n_train)
    se_nb = float(np.sqrt(correction * var_diff))

    if np.isclose(se_nb, 0.0):
        t_stat = 0.0
        p_val = 1.0
    else:
        t_stat = float(mean_diff / se_nb)
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=j_splits - 1))

    return {
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "se_nadeau_bengio": se_nb,
        "t_stat": t_stat,
        "df": j_splits - 1,
        "p_value": p_val,
    }


def holm_bonferroni_correction(
    p_values: list[float] | np.ndarray,
    alpha: float = 0.05,
) -> tuple[list[float], list[bool]]:
    """Apply step-down Holm-Bonferroni multiple-comparison correction."""
    p_arr = np.asarray(p_values, dtype=float)
    m = len(p_arr)
    if m == 0:
        return [], []
    order = np.argsort(p_arr)
    sorted_p = p_arr[order]

    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for i in range(m):
        raw_adj = (m - i) * sorted_p[i]
        running_max = max(running_max, raw_adj)
        adjusted_sorted[i] = min(1.0, running_max)

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    rejected = [bool(p < alpha) for p in adjusted]
    return [float(p) for p in adjusted], rejected


def _verify_and_align_phase1_folds(
    phase_1_results: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[int], list[int], list[int], list[int]]:
    """Verify exact fold_id, train_sample_ids, and val_sample_ids alignment across all candidates.

    Returns aligned copies of phase_1_results (with fold_results sorted by fold_id)
    along with reference fold_ids, fold_train_counts, fold_val_counts, and fold_attack_counts.
    """
    if not phase_1_results:
        raise ValueError("phase_1_results must be non-empty for statistical comparison.")

    aligned_results: list[dict[str, Any]] = []
    ref_fold_ids: list[int] | None = None
    ref_train_sids: list[list[Any]] | None = None
    ref_val_sids: list[list[Any]] | None = None
    ref_train_counts: list[int] = []
    ref_val_counts: list[int] = []
    ref_attack_counts: list[int] = []
    ref_oof_key: pd.DataFrame | None = None

    for idx, res in enumerate(phase_1_results):
        cand_label = f"{res.get('feature_config')}/{res.get('classifier_name')}"
        raw_folds = res.get("fold_results", [])
        if not raw_folds:
            raise ValueError(f"Candidate {cand_label} has empty fold_results.")

        for fr in raw_folds:
            if "fold_id" not in fr:
                raise ValueError(f"Candidate {cand_label} is missing 'fold_id' in fold_results.")
            if "train_sample_ids" not in fr or "val_sample_ids" not in fr:
                raise ValueError(
                    f"Candidate {cand_label} fold {fr.get('fold_id')} is missing "
                    "'train_sample_ids' or 'val_sample_ids' required for sample-level pairing."
                )

        sorted_folds = sorted(raw_folds, key=lambda x: int(x["fold_id"]))
        fold_ids = [int(fr["fold_id"]) for fr in sorted_folds]
        if len(fold_ids) != len(set(fold_ids)):
            raise ValueError(f"Candidate {cand_label} contains duplicate fold_ids: {fold_ids}")

        train_sids = [list(fr["train_sample_ids"]) for fr in sorted_folds]
        val_sids = [list(fr["val_sample_ids"]) for fr in sorted_folds]
        train_counts = [int(fr["metrics"]["n_train_rows"]) for fr in sorted_folds]
        val_counts = [int(fr["metrics"]["n_val_rows"]) for fr in sorted_folds]

        for f_id, tr_s, va_s, tr_n, va_n in zip(fold_ids, train_sids, val_sids, train_counts, val_counts):
            if len(tr_s) != tr_n or len(va_s) != va_n:
                raise ValueError(
                    f"Candidate {cand_label} fold {f_id} sample_id list lengths "
                    f"({len(tr_s)}, {len(va_s)}) do not match recorded row counts ({tr_n}, {va_n})."
                )

        if idx == 0:
            ref_fold_ids = fold_ids
            ref_train_sids = train_sids
            ref_val_sids = val_sids
            ref_train_counts = train_counts
            ref_val_counts = val_counts
            ref_attack_counts = [
                int(fr["metrics"]["confusion_matrix"]["tp"] + fr["metrics"]["confusion_matrix"]["fn"])
                for fr in sorted_folds
            ]
        else:
            if fold_ids != ref_fold_ids:
                raise ValueError(
                    f"Candidate {cand_label} fold_ids {fold_ids} do not match reference {ref_fold_ids}."
                )
            assert ref_train_sids is not None and ref_val_sids is not None
            for f_idx, f_id in enumerate(fold_ids):
                if train_sids[f_idx] != ref_train_sids[f_idx]:
                    raise ValueError(
                        f"Candidate {cand_label} fold {f_id} train_sample_ids do not match reference."
                    )
                if val_sids[f_idx] != ref_val_sids[f_idx]:
                    raise ValueError(
                        f"Candidate {cand_label} fold {f_id} val_sample_ids do not match reference."
                    )

        oof_df = res.get("oof_predictions_df")
        if isinstance(oof_df, pd.DataFrame) and {"fold_id", "sample_id", "y_true"}.issubset(oof_df.columns):
            cand_key = (
                oof_df[["fold_id", "sample_id", "y_true"]]
                .sort_values(["fold_id", "sample_id"])
                .reset_index(drop=True)
            )
            if ref_oof_key is None:
                ref_oof_key = cand_key
            elif not cand_key.equals(ref_oof_key):
                raise ValueError(
                    f"Candidate {cand_label} oof_predictions_df (fold_id, sample_id, y_true) "
                    "alignment differs from reference candidate."
                )

        res_copy = dict(res)
        res_copy["fold_results"] = sorted_folds
        aligned_results.append(res_copy)

    assert ref_fold_ids is not None
    return aligned_results, ref_fold_ids, ref_train_counts, ref_val_counts, ref_attack_counts


def compute_feature_config_paired_differences(
    aligned_phase_1_results: list[dict[str, Any]],
    phase_2_results: list[dict[str, Any]] | None = None,
    fc_a: str = "full_physical",
    fc_b: str = "refined_physical",
) -> pd.DataFrame:
    """Compute descriptive paired full_physical vs refined_physical differences per classifier without retraining."""
    p1_lookup: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["feature_config"]), str(r["classifier_name"])): r for r in aligned_phase_1_results
    }
    p2_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    if phase_2_results:
        for r2 in phase_2_results:
            p2_lookup[(str(r2["feature_config"]), str(r2["classifier_name"]))] = r2

    classifiers_ordered: list[str] = []
    for r in aligned_phase_1_results:
        cn = str(r["classifier_name"])
        if cn not in classifiers_ordered:
            classifiers_ordered.append(cn)

    rows: list[dict[str, Any]] = []
    for cn in classifiers_ordered:
        if (fc_a, cn) not in p1_lookup or (fc_b, cn) not in p1_lookup:
            continue
        r_a = p1_lookup[(fc_a, cn)]
        r_b = p1_lookup[(fc_b, cn)]

        feats_a = float(np.mean([fr["metrics"].get("retained_features_count", np.nan) for fr in r_a["fold_results"]]))
        feats_b = float(np.mean([fr["metrics"].get("retained_features_count", np.nan) for fr in r_b["fold_results"]]))

        for metric_name, p2_key in (("attack_f1", "attack_validation_f1"), ("pr_auc", "attack_validation_pr_auc")):
            arr_a = np.asarray([float(fr["metrics"][metric_name]) for fr in r_a["fold_results"]], dtype=float)
            arr_b = np.asarray([float(fr["metrics"][metric_name]) for fr in r_b["fold_results"]], dtype=float)
            diffs = arr_a - arr_b

            row: dict[str, Any] = {
                "classifier_name": cn,
                "feature_config_a": fc_a,
                "feature_config_b": fc_b,
                "metric": metric_name,
                "n_folds": len(diffs),
                "mean_retained_features_a": feats_a,
                "mean_retained_features_b": feats_b,
                "mean_a": float(np.mean(arr_a)),
                "mean_b": float(np.mean(arr_b)),
                "mean_diff_a_minus_b": float(np.mean(diffs)),
                "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                "median_diff": float(np.median(diffs)),
                "min_diff": float(np.min(diffs)),
                "max_diff": float(np.max(diffs)),
                "wins_a": int(np.sum(diffs > 0)),
                "wins_b": int(np.sum(diffs < 0)),
                "ties": int(np.sum(diffs == 0)),
                "fold_diffs_json": json.dumps([float(x) for x in diffs]),
                "pooled_oof_f1_a": float(r_a["pooled_oof_calibrated_f1"]) if "pooled_oof_calibrated_f1" in r_a else None,
                "pooled_oof_f1_b": float(r_b["pooled_oof_calibrated_f1"]) if "pooled_oof_calibrated_f1" in r_b else None,
                "attack_validation_a": (
                    float(p2_lookup[(fc_a, cn)][p2_key])
                    if (fc_a, cn) in p2_lookup and p2_key in p2_lookup[(fc_a, cn)]
                    else None
                ),
                "attack_validation_b": (
                    float(p2_lookup[(fc_b, cn)][p2_key])
                    if (fc_b, cn) in p2_lookup and p2_key in p2_lookup[(fc_b, cn)]
                    else None
                ),
                "p_value": None,
                "p_value_holm": None,
                "significant_at_alpha": None,
                "status": "suppressed_assumptions_violated",
            }
            rows.append(row)

    return pd.DataFrame(rows)


def run_chronological_statistical_report(
    phase_1_results: list[dict[str, Any]],
    output_dir: Path | None = None,
    phase_2_results: list[dict[str, Any]] | None = None,
    strategy_label: str = "chronological_grouped_v2",
) -> dict[str, Any]:
    """Audit assumptions and produce paired-difference tables for chronological grouped CV."""
    aligned_results, fold_ids, fold_train_counts, fold_val_counts, fold_attack_counts = (
        _verify_and_align_phase1_folds(phase_1_results)
    )

    audit = audit_chronological_grouped_assumptions(
        fold_train_counts, fold_val_counts, fold_attack_counts, strategy_label=strategy_label
    )
    audit["verified_fold_ids"] = fold_ids
    audit["fold_and_sample_id_alignment_verified"] = True

    # Group candidates by feature_config so within-feature-set classifier comparisons are cleanly separated
    by_fc: dict[str, dict[str, list[float]]] = {}
    by_fc_prauc: dict[str, dict[str, list[float]]] = {}
    for res in aligned_results:
        fc = str(res["feature_config"])
        cn = str(res["classifier_name"])
        by_fc.setdefault(fc, {})[cn] = [
            float(fr["metrics"]["attack_f1"]) for fr in res["fold_results"]
        ]
        by_fc_prauc.setdefault(fc, {})[cn] = [
            float(fr["metrics"]["pr_auc"]) for fr in res["fold_results"]
        ]

    diff_frames = []
    for fc in sorted(by_fc.keys()):
        df_f1 = compute_descriptive_paired_differences(by_fc[fc], metric_name="attack_f1")
        df_f1.insert(0, "feature_config", fc)
        df_pr = compute_descriptive_paired_differences(by_fc_prauc[fc], metric_name="pr_auc")
        df_pr.insert(0, "feature_config", fc)
        diff_frames.extend([df_f1, df_pr])

    df_diffs = pd.concat(diff_frames, ignore_index=True) if diff_frames else pd.DataFrame()
    df_fc_diffs = compute_feature_config_paired_differences(aligned_results, phase_2_results=phase_2_results)

    if output_dir is not None:
        stat_dir = output_dir / "statistical_analysis"
        stat_dir.mkdir(parents=True, exist_ok=True)
        with open(stat_dir / "statistical_assumptions_report.json", "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
        df_diffs.to_csv(stat_dir / "chronological_paired_differences.csv", index=False)
        df_fc_diffs.to_csv(stat_dir / "feature_config_paired_differences.csv", index=False)

        md_lines = [
            f"# Statistical Comparison Audit (`{strategy_label}`)",
            "",
            f"- **Folds (`k`)**: {audit['k_folds']} (verified `fold_id`s `{fold_ids}` and exact `train_sample_ids`/`val_sample_ids` alignment across all candidates)",
            f"- **Standard Paired t-test valid**: `{audit['paired_t_test']['valid']}`",
            f"- **Nadeau-Bengio Corrected Resampled t-test valid**: `{audit['nadeau_bengio_corrected_t_test']['valid']}`",
            f"- **p-values & Holm-Bonferroni computed**: `{audit['p_values_computed']}`",
            "",
            "## Assumption Checks",
            "### Standard Paired t-test",
        ]
        for cname, cinfo in audit["paired_t_test"]["checks"].items():
            md_lines.append(f"- `{cname}` (`passed={cinfo['passed']}`): {cinfo['observed']} — {cinfo['reason']}")
        md_lines.extend(["", "### Nadeau-Bengio Corrected Resampled t-test"])
        for cname, cinfo in audit["nadeau_bengio_corrected_t_test"]["checks"].items():
            md_lines.append(f"- `{cname}` (`passed={cinfo['passed']}`): {cinfo['observed']} — {cinfo['reason']}")
        md_lines.extend([
            "",
            "## Reporting Policy",
            audit["recommended_reporting"],
            "",
            "- Classifier pairwise differences per feature set: `chronological_paired_differences.csv`",
            "- Descriptive `full_physical` vs `refined_physical` paired differences per classifier (no retraining): `feature_config_paired_differences.csv`",
        ])
        (stat_dir / "statistical_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        logger.info("Saved chronological statistical audit & paired differences to %s", stat_dir)

    return {
        "audit": audit,
        "paired_differences_df": df_diffs,
        "feature_config_differences_df": df_fc_diffs,
    }


def run_legacy_repeated_statistical_comparison(
    data_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    project_root: Path,
    best_params_by_fc: dict[str, dict[str, dict[str, Any]]] | None = None,
    output_dir: Path | None = None,
    n_repeats: int = 10,
    normal_cap: int = 30000,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Secondary repeated stratified random-split benchmark (Policy A, final_test excluded).

    Checks Nadeau-Bengio assumptions before computing p-values and applies
    Holm-Bonferroni correction across the pairwise model comparisons within
    each (feature_config, metric) family.
    """
    from sklearn.metrics import average_precision_score, f1_score
    from sklearn.model_selection import train_test_split

    from ml_extension.models.calibration import select_threshold
    from ml_extension.models.classifiers import compute_scale_pos_weight, get_classifier
    from ml_extension.models.loader import FinalTestAccessError, _get_allowed_features
    from ml_extension.models.preprocessing import FoldLocalPreprocessor

    canonical_parquet_path = project_root / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    split_csv_path = project_root / data_cfg["output"]["splits_dir"] / model_cfg["strategy"] / "canonical_split.csv"

    df_canonical = pd.read_parquet(canonical_parquet_path)
    df_split = pd.read_csv(split_csv_path, usecols=["sample_id", "partition"])
    df = df_canonical.merge(df_split, on="sample_id", how="inner")

    # Policy A: strictly exclude sealed final_test rows
    df = df[(df["model_eligible"] == True) & (df["partition"] != "final_test")].copy()
    if (df["partition"] == "final_test").any():
        raise FinalTestAccessError("final_test rows leaked into legacy repeated benchmark.")

    df_pos = df[df["binary_label"] == 1]
    df_neg = df[df["binary_label"] == 0]
    n_neg_target = min(normal_cap, len(df_neg))
    df_neg_down = df_neg.sample(n=n_neg_target, random_state=42)
    df_bench = pd.concat([df_pos, df_neg_down], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    if dry_run:
        df_bench = df_bench.groupby("binary_label", group_keys=False).head(300).reset_index(drop=True)

    allowed_features = _get_allowed_features(data_cfg, model_cfg, df_bench.columns.tolist())
    y_all = df_bench["binary_label"].to_numpy(dtype=int)

    feature_configs = list(model_cfg.get("feature_configs", ["full_physical", "refined_physical"]))
    active_classifiers = list(model_cfg.get("active_classifiers", ["LogReg", "DT", "RF", "XGB"]))
    if model_cfg.get("enable_transformer", False) and "FeatureTokenTransformer" not in active_classifiers:
        active_classifiers.append("FeatureTokenTransformer")

    base_classifiers_cfg = model_cfg.get("classifiers", {})
    prep_cfg = model_cfg.get("preprocessing", {})
    tie_break_order = model_cfg.get("threshold_calibration", {}).get("tie_break_order", None)
    alpha = float(model_cfg.get("statistical_analysis", {}).get("alpha", 0.05))

    per_split_rows: list[dict[str, Any]] = []
    n_train_list: list[int] = []
    n_test_list: list[int] = []

    for rep in range(n_repeats):
        idx_train, idx_temp, y_tr, y_temp = train_test_split(
            np.arange(len(df_bench)), y_all, test_size=0.40, stratify=y_all, random_state=rep
        )
        idx_val, idx_test, y_va, y_te = train_test_split(
            idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=rep
        )
        n_train_list.append(int(len(idx_train)))
        n_test_list.append(int(len(idx_test)))

        for fc in feature_configs:
            X_tr_raw = df_bench.loc[idx_train, allowed_features].copy()
            X_va_raw = df_bench.loc[idx_val, allowed_features].copy()
            X_te_raw = df_bench.loc[idx_test, allowed_features].copy()

            prep = FoldLocalPreprocessor(
                feature_config=fc,
                correlation_threshold=prep_cfg.get("correlation_threshold", 0.95),
                correlation_method=prep_cfg.get("correlation_method", "spearman"),
                missing_sentinels=prep_cfg.get("missing_sentinels", ("", "None", "NaN", "nan", "none", "null")),
                raise_on_unexpected_non_numeric=prep_cfg.get("raise_on_unexpected_non_numeric", True),
            )
            prep.fit(X_tr_raw)
            X_tr = prep.transform(X_tr_raw)
            X_va = prep.transform(X_va_raw)
            X_te = prep.transform(X_te_raw)

            for cn in active_classifiers:
                params = dict(
                    (best_params_by_fc or {}).get(fc, {}).get(cn)
                    or base_classifiers_cfg.get(cn, {})
                )
                spw = compute_scale_pos_weight(y_tr) if cn == "XGB" else None
                clf = get_classifier(cn, seed=42 + rep, scale_pos_weight=spw, model_cfg_params=params)
                if cn == "FeatureTokenTransformer":
                    clf.fit(X_tr, y_tr, inner_val_X=X_va, inner_val_y=y_va)
                else:
                    clf.fit(X_tr, y_tr)

                probs_va = clf.predict_proba(X_va)[:, 1]
                probs_te = clf.predict_proba(X_te)[:, 1]
                tau_opt, _ = select_threshold(y_va, probs_va, tie_break_order=tie_break_order)
                preds_te = (probs_te >= tau_opt).astype(int)

                f1_te = float(f1_score(y_te, preds_te, pos_label=1, zero_division=0))
                pr_auc_te = float(average_precision_score(y_te, probs_te))

                per_split_rows.append({
                    "repeat_id": rep,
                    "feature_config": fc,
                    "classifier_name": cn,
                    "n_train": int(len(idx_train)),
                    "n_val": int(len(idx_val)),
                    "n_test": int(len(idx_test)),
                    "attack_f1": f1_te,
                    "pr_auc": pr_auc_te,
                })

    audit = audit_repeated_random_assumptions(
        n_train_list, n_test_list, is_repeated_random_split=True
    )
    df_splits = pd.DataFrame(per_split_rows)

    test_rows: list[dict[str, Any]] = []
    if audit["nadeau_bengio_corrected_t_test"]["valid"]:
        n_tr_const = n_train_list[0]
        n_te_const = n_test_list[0]
        for fc in feature_configs:
            for metric_name in ("attack_f1", "pr_auc"):
                sub_fc = df_splits[df_splits["feature_config"] == fc]
                scores_by_model = {
                    cn: sub_fc[sub_fc["classifier_name"] == cn].sort_values("repeat_id")[metric_name].to_numpy()
                    for cn in active_classifiers
                }
                family_rows = []
                raw_pvals = []
                for m_a, m_b in itertools.combinations(active_classifiers, 2):
                    res_nb = nadeau_bengio_ttest(
                        scores_by_model[m_a], scores_by_model[m_b], n_tr_const, n_te_const
                    )
                    family_rows.append({
                        "feature_config": fc,
                        "metric": metric_name,
                        "model_a": m_a,
                        "model_b": m_b,
                        "J_splits": n_repeats,
                        "n_train": n_tr_const,
                        "n_test": n_te_const,
                        "mean_a": float(np.mean(scores_by_model[m_a])),
                        "mean_b": float(np.mean(scores_by_model[m_b])),
                        **res_nb,
                    })
                    raw_pvals.append(res_nb["p_value"])

                adj_pvals, rejected = holm_bonferroni_correction(raw_pvals, alpha=alpha)
                for row_dict, p_adj, rej in zip(family_rows, adj_pvals, rejected):
                    row_dict["p_value_holm"] = p_adj
                    row_dict["significant_holm_alpha_0_05"] = rej
                test_rows.extend(family_rows)
    else:
        logger.warning("Legacy repeated split assumptions not met; suppressing p-values.")

    df_tests = pd.DataFrame(test_rows)

    if output_dir is not None:
        leg_stat_dir = output_dir / "legacy_random_split" / "statistical_tests"
        leg_stat_dir.mkdir(parents=True, exist_ok=True)
        with open(leg_stat_dir / "legacy_statistical_assumptions_report.json", "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
        df_splits.to_csv(leg_stat_dir / "legacy_repeated_per_split_metrics.csv", index=False)
        df_tests.to_csv(leg_stat_dir / "legacy_nadeau_bengio_holm_tests.csv", index=False)
        logger.info("Saved secondary legacy repeated statistical results to %s", leg_stat_dir)

    return {
        "audit": audit,
        "per_split_df": df_splits,
        "tests_df": df_tests,
    }
