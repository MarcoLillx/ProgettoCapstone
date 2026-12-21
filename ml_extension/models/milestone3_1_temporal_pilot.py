"""Milestone 3.1A — Development-Only Temporal Feature Pilot.

Evaluates T0 (static), T1 (static + causal rates/diffs + actuator transitions),
and T2 (T1 + multi-scale causal rolling statistics) on the chronological_grouped_v2
development partition only (k=5 grouped folds), using exact official Milestone 3
hyperparameters and effective training weights for LogReg, RF, and XGB.

Note on data access: reading the canonical parquet and split CSV at the file level
touches the underlying files for hash verification and sample_id indexing, after
which `attack_validation` and `final_test` rows are immediately filtered out.
Held-out partitions are never used in feature engineering, training, calibration,
or evaluation.
"""

from __future__ import annotations

import argparse
import copy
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
)

from ml_extension.models.evaluation import evaluate_candidate_phase_1
from ml_extension.models.loader import get_development_folds, load_and_verify_dataset
from ml_extension.models.preprocessing import FoldLocalPreprocessor
from ml_extension.models.temporal_features import (
    assign_causal_segments,
    build_temporal_feature_matrix,
    validate_swat_feature_types,
)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PILOT_CLASSIFIERS = ("LogReg", "RF", "XGB")
PILOT_REPRESENTATIONS = ("T0", "T1", "T2")


def _load_dev_metadata_by_sample_id(
    canonical_path: Path,
    sample_id_dev: pd.Series,
    continuity_group_dev: pd.Series | None = None,
) -> pd.DataFrame:
    """Load temporal and attack-category metadata filtered to development sample_ids.

    Reads the selected metadata columns from the canonical parquet at the file
    level, then immediately filters and aligns strictly to `sample_id_dev` so no
    held-out rows enter downstream feature engineering or evaluation.
    """
    cols = ["sample_id", "source_session", "normalized_timestamp", "original_row_index", "Attack Name"]
    df_meta = pd.read_parquet(canonical_path, columns=cols)
    df_meta = df_meta.set_index("sample_id").loc[sample_id_dev.to_numpy()].reset_index()
    if len(df_meta) != len(sample_id_dev) or not (df_meta["sample_id"].to_numpy() == sample_id_dev.to_numpy()).all():
        raise RuntimeError("Metadata sample_id alignment mismatch with development dataset.")
    if continuity_group_dev is not None:
        df_meta["continuity_group"] = continuity_group_dev.to_numpy()
    return df_meta


def _classify_attack_category(attack_names: pd.Series) -> pd.Series:
    cleaned = attack_names.fillna("").astype(str).str.strip()
    is_recon = cleaned.str.contains("recon|honeypot", case=False, na=False)
    return pd.Series(
        np.where(is_recon, "Recon/Honeypot", "Non-Recon (OT/Script/Other)"),
        index=attack_names.index,
    )


def verify_t0_reproduces_m3(
    t0_results: dict[str, dict[str, Any]],
    m3_run_dir: Path,
    prob_atol: float = 1e-9,
    metric_atol: float = 1e-9,
    expected_classifiers: tuple[str, ...] = PILOT_CLASSIFIERS,
) -> dict[str, Any]:
    """Fail-closed verification that T0 development OOF predictions and metrics reproduce Milestone 3."""
    report: dict[str, Any] = {"all_matched": True, "classifiers": {}}
    lb_path = m3_run_dir / "leaderboard.csv"
    if not lb_path.exists():
        report["all_matched"] = False
        report["error"] = f"Missing Milestone 3 leaderboard.csv at {lb_path}"
        return report
    lb_df = pd.read_csv(lb_path)

    for clf in expected_classifiers:
        if clf not in t0_results:
            report["all_matched"] = False
            report["classifiers"][clf] = {"matched": False, "reason": f"Missing T0 result for {clf}"}
            continue
        res = t0_results[clf]
        m3_dev_dir = m3_run_dir / "full_physical" / clf / "development"
        m3_oof_path = m3_dev_dir / "oof_predictions.parquet"
        m3_agg_path = m3_dev_dir / "aggregate_metrics.json"
        m3_tau_path = m3_dev_dir / "deployment_threshold.json"

        if not (m3_oof_path.exists() and m3_agg_path.exists() and m3_tau_path.exists()):
            report["all_matched"] = False
            report["classifiers"][clf] = {"matched": False, "reason": f"Missing M3 artifacts at {m3_dev_dir}"}
            continue

        lb_row = lb_df[(lb_df["feature_config"] == "full_physical") & (lb_df["classifier_name"] == clf)]
        if len(lb_row) != 1:
            report["all_matched"] = False
            report["classifiers"][clf] = {
                "matched": False,
                "reason": f"Expected exactly 1 leaderboard.csv row for full_physical/{clf}, found {len(lb_row)}",
            }
            continue

        m3_oof = pd.read_parquet(m3_oof_path).sort_values("sample_id").reset_index(drop=True)
        t0_oof = res["oof_predictions_df"].sort_values("sample_id").reset_index(drop=True)
        with open(m3_agg_path, encoding="utf-8") as f:
            m3_agg = json.load(f)
        with open(m3_tau_path, encoding="utf-8") as f:
            m3_tau = json.load(f)

        m3_cf_f1 = float(m3_agg["metrics"]["attack_f1"]["mean"])
        m3_pooled_f1 = float(lb_row["pooled_oof_calibrated_f1"].iloc[0])

        ids_match = len(m3_oof) == len(t0_oof) and bool((m3_oof["sample_id"].to_numpy() == t0_oof["sample_id"].to_numpy()).all())
        labels_match = ids_match and bool((m3_oof["y_true"].to_numpy() == t0_oof["y_true"].to_numpy()).all())
        folds_match = ids_match and bool((m3_oof["fold_id"].to_numpy() == t0_oof["fold_id"].to_numpy()).all())
        preds_match = ids_match and bool((m3_oof["y_pred"].to_numpy() == t0_oof["y_pred"].to_numpy()).all())
        max_prob_diff = float(np.max(np.abs(m3_oof["y_prob"].to_numpy() - t0_oof["y_prob"].to_numpy()))) if ids_match else float("inf")
        f1_diff = abs(m3_cf_f1 - float(res["cross_fitted_attack_f1"]))
        pooled_f1_diff = abs(m3_pooled_f1 - float(res["pooled_oof_calibrated_f1"]))
        tau_diff = abs(float(m3_tau["tau_deploy"]) - float(res["tau_deploy"]))

        matched = (
            ids_match
            and labels_match
            and folds_match
            and preds_match
            and max_prob_diff <= prob_atol
            and f1_diff <= metric_atol
            and pooled_f1_diff <= metric_atol
            and tau_diff <= metric_atol
        )
        if not matched:
            report["all_matched"] = False

        report["classifiers"][clf] = {
            "matched": matched,
            "sample_ids_match": ids_match,
            "labels_match": labels_match,
            "folds_match": folds_match,
            "preds_match": preds_match,
            "max_abs_y_prob_diff": max_prob_diff,
            "cross_fitted_attack_f1_diff": f1_diff,
            "pooled_oof_calibrated_f1_diff": pooled_f1_diff,
            "tau_deploy_diff": tau_diff,
            "m3_cross_fitted_attack_f1": m3_cf_f1,
            "t0_cross_fitted_attack_f1": float(res["cross_fitted_attack_f1"]),
        }
    return report


def run_temporal_pilot(
    output_dir: Path | None = None,
    m3_run_dir: Path | None = None,
    max_gap_seconds: float = 10.0,
    short_window: str = "10s",
    long_window: str = "60s",
) -> dict[str, Any]:
    """Execute the Milestone 3.1A development-only temporal feature pilot."""
    t_total_start = time.perf_counter()

    if output_dir is None:
        output_dir = _PROJECT_ROOT / "outputs" / "milestone_3_1" / "temporal_pilot"
    if m3_run_dir is None:
        m3_run_dir = _PROJECT_ROOT / "outputs" / "milestone_3" / "run_official"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(_PROJECT_ROOT / "configs" / "model.yaml", encoding="utf-8") as f:
        base_model_cfg = yaml.safe_load(f)

    m3_best_params_path = m3_run_dir / "grid_search" / "best_hyperparameters.json"
    with open(m3_best_params_path, encoding="utf-8") as f:
        m3_best_params_payload = json.load(f)
    m3_full_params = m3_best_params_payload["best_params"]["full_physical"]

    # Build model_cfg with exact official Milestone 3 hyperparameters for full_physical
    pilot_model_cfg = copy.deepcopy(base_model_cfg)
    for clf in PILOT_CLASSIFIERS:
        pilot_model_cfg["classifiers"][clf] = copy.deepcopy(m3_full_params[clf])

    # ── 1. Load DEVELOPMENT partition ONLY (attack_validation & final_test sealed) ──
    t_load_start = time.perf_counter()
    X_dev_static, y_dev, part_dev, cg_dev, sid_dev = load_and_verify_dataset(
        data_cfg, pilot_model_cfg, allowed_partitions=("development",)
    )
    assert set(part_dev.unique()) == {"development"}, "Only development partition may be loaded."
    strategy = data_cfg["splitting"]["strategy"]
    fold_map = get_development_folds(data_cfg, strategy=strategy, k="auto")

    canonical_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    meta_dev = _load_dev_metadata_by_sample_id(canonical_path, sid_dev, continuity_group_dev=cg_dev)
    load_elapsed = time.perf_counter() - t_load_start

    # ── 2. Validate SWaT sensor/actuator types & causal segments ──
    schema_path = _PROJECT_ROOT / data_cfg["output"]["manifests_dir"] / "feature_schema.csv"
    continuous_cols, actuator_cols, swat_report_df = validate_swat_feature_types(X_dev_static, schema_path)
    swat_report_df.to_csv(output_dir / "swat_feature_validation.csv", index=False)

    seg_preview = assign_causal_segments(meta_dev, max_gap_seconds=max_gap_seconds)
    n_segments = int(seg_preview["causal_segment_id"].nunique())
    n_sessions = int(meta_dev["source_session"].nunique())
    logger.info(
        "Validated SWaT taxonomy: %d continuous sensors, %d discrete actuators | %d sessions -> %d causal segments (max_gap=%.1fs)",
        len(continuous_cols), len(actuator_cols), n_sessions, n_segments, max_gap_seconds,
    )

    # ── 3. Build T0, T1, T2 feature matrices once ──
    t_fe_start = time.perf_counter()
    feature_matrices: dict[str, pd.DataFrame] = {}
    fe_timings: dict[str, float] = {}
    for rep in PILOT_REPRESENTATIONS:
        t0 = time.perf_counter()
        feature_matrices[rep] = build_temporal_feature_matrix(
            X_static=X_dev_static,
            meta_df=meta_dev,
            representation=rep,
            continuous_cols=continuous_cols,
            actuator_cols=actuator_cols,
            max_gap_seconds=max_gap_seconds,
            short_window=short_window,
            long_window=long_window,
        )
        fe_timings[rep] = time.perf_counter() - t0
        logger.info("Built %s feature matrix: shape=%s in %.2fs", rep, feature_matrices[rep].shape, fe_timings[rep])
    fe_total_elapsed = time.perf_counter() - t_fe_start

    # ── 4. Run Phase 1 grouped CV + nested threshold calibration across T0/T1/T2 × LogReg/RF/XGB ──
    attack_cat_map = pd.DataFrame({
        "sample_id": sid_dev.to_numpy(),
        "attack_category": _classify_attack_category(meta_dev["Attack Name"]).to_numpy(),
    })

    summary_rows: list[dict[str, Any]] = []
    per_fold_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    t0_results: dict[str, dict[str, Any]] = {}
    fit_timings: dict[str, dict[str, float]] = {}

    k_folds = len(fold_map)
    fits_per_candidate = k_folds * (1 + (k_folds - 1))  # outer + inner nested calibration fits

    for rep in PILOT_REPRESENTATIONS:
        X_rep = feature_matrices[rep]
        fit_timings[rep] = {}
        for clf in PILOT_CLASSIFIERS:
            t_run = time.perf_counter()
            res = evaluate_candidate_phase_1(
                data_cfg=data_cfg,
                model_cfg=pilot_model_cfg,
                feature_config="full_physical",
                classifier_name=clf,
                X_dev=X_rep,
                y_dev=y_dev,
                continuity_group_dev=cg_dev,
                sample_id_dev=sid_dev,
                fold_map=fold_map,
            )
            elapsed = time.perf_counter() - t_run
            fit_timings[rep][clf] = elapsed

            if rep == "T0":
                t0_results[clf] = res

            # Persist candidate OOF & metrics under outputs/milestone_3_1/temporal_pilot/<rep>/<clf>/
            cand_dir = output_dir / rep / clf
            cand_dir.mkdir(parents=True, exist_ok=True)
            oof_df = res["oof_predictions_df"]
            oof_df.to_parquet(cand_dir / "oof_predictions.parquet", index=False)

            fold_prs: list[float] = []
            fold_rocs: list[float] = []
            fold_f1s: list[float] = []
            fold_retained: list[int] = []

            for fr in res["fold_results"]:
                m = fr["metrics"]
                n_ret = len(fr["retained_features"])
                fold_prs.append(float(m["pr_auc"]))
                fold_rocs.append(float(m["roc_auc"]))
                fold_f1s.append(float(m["attack_f1"]))
                fold_retained.append(n_ret)
                per_fold_rows.append({
                    "representation": rep,
                    "classifier": clf,
                    "fold_id": int(fr["fold_id"]),
                    "n_raw_features": int(X_rep.shape[1]),
                    "n_retained_features": n_ret,
                    "fold_threshold": float(fr["threshold_tau_k"]),
                    "pr_auc": float(m["pr_auc"]),
                    "roc_auc": float(m["roc_auc"]),
                    "attack_f1": float(m["attack_f1"]),
                    "attack_precision": float(m["attack_precision"]),
                    "attack_recall": float(m["attack_recall"]),
                })

            pooled_pr = float(average_precision_score(oof_df["y_true"], oof_df["y_prob"]))
            pooled_roc = float(roc_auc_score(oof_df["y_true"], oof_df["y_prob"]))

            agg_payload = {
                "representation": rep,
                "classifier": clf,
                "n_raw_features": int(X_rep.shape[1]),
                "mean_retained_features": float(np.mean(fold_retained)),
                "cross_fitted_attack_f1": float(res["cross_fitted_attack_f1"]),
                "pooled_oof_calibrated_f1": float(res["pooled_oof_calibrated_f1"]),
                "tau_deploy": float(res["tau_deploy"]),
                "mean_fold_pr_auc": float(np.mean(fold_prs)),
                "std_fold_pr_auc": float(np.std(fold_prs, ddof=1)),
                "pooled_oof_pr_auc": pooled_pr,
                "mean_fold_roc_auc": float(np.mean(fold_rocs)),
                "std_fold_roc_auc": float(np.std(fold_rocs, ddof=1)),
                "pooled_oof_roc_auc": pooled_roc,
                "mean_fold_attack_f1": float(np.mean(fold_f1s)),
                "std_fold_attack_f1": float(np.std(fold_f1s, ddof=1)),
                "elapsed_seconds": float(elapsed),
            }
            with open(cand_dir / "aggregate_metrics.json", "w", encoding="utf-8") as f:
                json.dump(agg_payload, f, indent=2)
            with open(cand_dir / "deployment_threshold.json", "w", encoding="utf-8") as f:
                json.dump({"tau_deploy": float(res["tau_deploy"])}, f, indent=2)

            summary_rows.append(agg_payload)

            # Attack-category breakdown (Recon/Honeypot vs Non-Recon vs All Normal OOF)
            oof_cat = oof_df.merge(attack_cat_map, on="sample_id", how="left")
            norm_mask = oof_cat["y_true"] == 0
            for cat_name in ("Recon/Honeypot", "Non-Recon (OT/Script/Other)"):
                cat_att_mask = (oof_cat["y_true"] == 1) & (oof_cat["attack_category"] == cat_name)
                sub = oof_cat[norm_mask | cat_att_mask]
                y_sub = (sub["y_true"] == 1).astype(int).to_numpy()
                p_sub = sub["y_prob"].to_numpy()
                att_only = oof_cat[cat_att_mask]
                category_rows.append({
                    "representation": rep,
                    "classifier": clf,
                    "attack_category": cat_name,
                    "n_attacks": int(cat_att_mask.sum()),
                    "recall_at_fold_tau": float(att_only["y_pred"].mean()) if len(att_only) else np.nan,
                    "mean_prob_attack": float(att_only["y_prob"].mean()) if len(att_only) else np.nan,
                    "category_pr_auc_vs_normal": float(average_precision_score(y_sub, p_sub)),
                    "category_roc_auc_vs_normal": float(roc_auc_score(y_sub, p_sub)),
                })

    # ── 5. Verify T0 reproduces official Milestone 3 baseline (fail-closed) ──
    t0_verification = verify_t0_reproduces_m3(t0_results, m3_run_dir=m3_run_dir)
    with open(output_dir / "t0_baseline_verification.json", "w", encoding="utf-8") as f:
        json.dump(t0_verification, f, indent=2)
    if not t0_verification["all_matched"]:
        raise RuntimeError(f"Fail-closed T0 verification failed: {t0_verification}")

    pd.DataFrame(summary_rows).to_csv(output_dir / "pilot_summary.csv", index=False)
    pd.DataFrame(per_fold_rows).to_csv(output_dir / "per_fold_metrics.csv", index=False)
    pd.DataFrame(category_rows).to_csv(output_dir / "attack_category_performance.csv", index=False)

    total_elapsed = time.perf_counter() - t_total_start
    workload_payload = {
        "strategy": strategy,
        "partition": "development_only",
        "n_dev_rows": int(len(X_dev_static)),
        "n_dev_attacks": int((y_dev == 1).sum()),
        "k_folds": k_folds,
        "representations": list(PILOT_REPRESENTATIONS),
        "classifiers": list(PILOT_CLASSIFIERS),
        "feature_dimensions": {rep: int(feature_matrices[rep].shape[1]) for rep in PILOT_REPRESENTATIONS},
        "window_config": {
            "max_gap_seconds": max_gap_seconds,
            "short_window": short_window,
            "long_window": long_window,
            "n_sessions": n_sessions,
            "n_causal_segments": n_segments,
        },
        "fit_counts": {
            "outer_fits_per_candidate": k_folds,
            "inner_fits_per_candidate": k_folds * (k_folds - 1),
            "total_fits_per_candidate": fits_per_candidate,
            "total_candidates": len(PILOT_REPRESENTATIONS) * len(PILOT_CLASSIFIERS),
            "total_model_fits": fits_per_candidate * len(PILOT_REPRESENTATIONS) * len(PILOT_CLASSIFIERS),
        },
        "hyperparameters_source": str(m3_best_params_path),
        "hyperparameters_used": {clf: m3_full_params[clf] for clf in PILOT_CLASSIFIERS},
        "timings_seconds": {
            "data_load_and_hash_verify": round(load_elapsed, 3),
            "feature_engineering_total": round(fe_total_elapsed, 3),
            "feature_engineering_by_rep": {k: round(v, 3) for k, v in fe_timings.items()},
            "model_fits_by_rep_clf": {
                r: {c: round(v, 3) for c, v in d.items()} for r, d in fit_timings.items()
            },
            "total_wall_clock": round(total_elapsed, 3),
        },
        "t0_reproduces_m3_all_matched": bool(t0_verification["all_matched"]),
    }
    with open(output_dir / "workload_and_runtime.json", "w", encoding="utf-8") as f:
        json.dump(workload_payload, f, indent=2)

    logger.info(
        "Milestone 3.1A Temporal Pilot completed in %.2fs | T0 reproduces M3: %s -> %s",
        total_elapsed, t0_verification["all_matched"], output_dir,
    )
    return workload_payload


def _recover_retained_feature_counts(
    data_cfg: dict[str, Any],
    m3_run_dir: Path,
    max_gap_seconds: float = 10.0,
    short_window: str = "10s",
    long_window: str = "60s",
) -> dict[tuple[str, int], int]:
    """Recover deterministic per-fold retained feature counts without retraining models.

    T0 counts are read from Milestone 3 fold_k/metrics.json; T1/T2 counts are
    deterministically recomputed from FoldLocalPreprocessor constant-column
    filtering on each outer training fold.
    """
    counts: dict[tuple[str, int], int] = {}
    for fid in range(1, 6):
        m3_fold_metrics = m3_run_dir / "full_physical" / "LogReg" / "development" / f"fold_{fid}" / "fold_metrics.json"
        if m3_fold_metrics.exists():
            with open(m3_fold_metrics, encoding="utf-8") as f:
                counts[("T0", fid)] = int(json.load(f)["retained_features_count"])

    with open(_PROJECT_ROOT / "configs" / "model.yaml", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    X_dev_static, _, _, cg_dev, sid_dev = load_and_verify_dataset(
        data_cfg, model_cfg, allowed_partitions=("development",)
    )
    strategy = data_cfg["splitting"]["strategy"]
    fold_map = get_development_folds(data_cfg, strategy=strategy, k="auto")
    canonical_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    meta_dev = _load_dev_metadata_by_sample_id(canonical_path, sid_dev, continuity_group_dev=cg_dev)
    schema_path = _PROJECT_ROOT / data_cfg["output"]["manifests_dir"] / "feature_schema.csv"
    cont_cols, act_cols, _ = validate_swat_feature_types(X_dev_static, schema_path)

    for rep in ("T1", "T2"):
        X_rep = build_temporal_feature_matrix(
            X_static=X_dev_static,
            meta_df=meta_dev,
            representation=rep,
            continuous_cols=cont_cols,
            actuator_cols=act_cols,
            max_gap_seconds=max_gap_seconds,
            short_window=short_window,
            long_window=long_window,
        )
        for fid, val_cgs in sorted(fold_map.items()):
            mask_train = ~cg_dev.isin(set(val_cgs))
            prep = FoldLocalPreprocessor(feature_config="full_physical")
            prep.fit(X_rep[mask_train])
            counts[(rep, int(fid))] = int(len(prep.retained_features_))
    return counts


def finalize_from_saved(
    output_dir: Path | None = None,
    m3_run_dir: Path | None = None,
    max_gap_seconds: float = 10.0,
    short_window: str = "10s",
    long_window: str = "60s",
) -> dict[str, Any]:
    """Finalize summary CSVs, T0 verification, and audit reports from saved artifacts without retraining."""
    if output_dir is None:
        output_dir = _PROJECT_ROOT / "outputs" / "milestone_3_1" / "temporal_pilot"
    if m3_run_dir is None:
        m3_run_dir = _PROJECT_ROOT / "outputs" / "milestone_3" / "run_official"

    with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(m3_run_dir / "grid_search" / "best_hyperparameters.json", encoding="utf-8") as f:
        m3_full_params = json.load(f)["best_params"]["full_physical"]

    # Load dev sample_ids from T0/LogReg OOF (already verified dev-only)
    ref_oof = pd.read_parquet(output_dir / "T0" / "LogReg" / "oof_predictions.parquet").sort_values("sample_id").reset_index(drop=True)
    canonical_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    meta_dev = _load_dev_metadata_by_sample_id(canonical_path, ref_oof["sample_id"])
    meta_dev["continuity_group"] = ref_oof["continuity_group"].to_numpy()
    meta_dev["fold_id"] = ref_oof["fold_id"].to_numpy()

    attack_cat_map = pd.DataFrame({
        "sample_id": ref_oof["sample_id"].to_numpy(),
        "attack_category": _classify_attack_category(meta_dev["Attack Name"]).to_numpy(),
    })
    seg_preview = assign_causal_segments(meta_dev, max_gap_seconds=max_gap_seconds)
    meta_sorted = meta_dev.iloc[seg_preview["_orig_pos"].to_numpy()].copy()
    meta_sorted["causal_segment_id"] = seg_preview["causal_segment_id"].to_numpy()
    seg_cgs_max = int(meta_sorted.groupby("causal_segment_id")["continuity_group"].nunique().max())
    seg_folds_max = int(meta_sorted.groupby("causal_segment_id")["fold_id"].nunique().max())
    if seg_cgs_max > 1 or seg_folds_max > 1:
        raise RuntimeError(f"Temporal segment isolation violation: max_cgs={seg_cgs_max}, max_folds={seg_folds_max}")

    retained_counts = _recover_retained_feature_counts(
        data_cfg=data_cfg,
        m3_run_dir=m3_run_dir,
        max_gap_seconds=max_gap_seconds,
        short_window=short_window,
        long_window=long_window,
    )

    summary_rows: list[dict[str, Any]] = []
    per_fold_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    t0_results: dict[str, dict[str, Any]] = {}
    fit_timings: dict[str, dict[str, float]] = {}
    feature_dims: dict[str, int] = {}
    oof_parity_all_ok = True
    per_fold_map: dict[tuple[str, str], pd.DataFrame] = {}

    for rep in PILOT_REPRESENTATIONS:
        fit_timings[rep] = {}
        for clf in PILOT_CLASSIFIERS:
            cand_dir = output_dir / rep / clf
            oof_df = pd.read_parquet(cand_dir / "oof_predictions.parquet").sort_values("sample_id").reset_index(drop=True)
            same_id = bool((oof_df["sample_id"].to_numpy() == ref_oof["sample_id"].to_numpy()).all())
            same_y = bool((oof_df["y_true"].to_numpy() == ref_oof["y_true"].to_numpy()).all())
            same_f = bool((oof_df["fold_id"].to_numpy() == ref_oof["fold_id"].to_numpy()).all())
            if not (same_id and same_y and same_f):
                oof_parity_all_ok = False
                raise RuntimeError(f"OOF parity mismatch for {rep}/{clf}: id={same_id}, y={same_y}, fold={same_f}")

            with open(cand_dir / "aggregate_metrics.json", encoding="utf-8") as f:
                agg = json.load(f)
            with open(cand_dir / "deployment_threshold.json", encoding="utf-8") as f:
                tau = json.load(f)["tau_deploy"]

            tn, fp, fn, tp = confusion_matrix(oof_df["y_true"], oof_df["y_pred"], labels=[0, 1]).ravel()
            agg["pooled_tn"] = int(tn)
            agg["pooled_fp"] = int(fp)
            agg["pooled_fn"] = int(fn)
            agg["pooled_tp"] = int(tp)
            agg["pooled_fpr"] = float(fp / (fp + tn))
            agg["pooled_predicted_positive_rate"] = float((tp + fp) / len(oof_df))

            feature_dims[rep] = int(agg["n_raw_features"])
            fit_timings[rep][clf] = float(agg["elapsed_seconds"])
            summary_rows.append(agg)

            if rep == "T0":
                t0_results[clf] = {
                    "oof_predictions_df": oof_df,
                    "cross_fitted_attack_f1": float(agg["cross_fitted_attack_f1"]),
                    "pooled_oof_calibrated_f1": float(agg["pooled_oof_calibrated_f1"]),
                    "tau_deploy": float(tau),
                }

            cand_fold_rows = []
            for fid, fg in oof_df.groupby("fold_id"):
                fid_int = int(fid)
                yt = fg["y_true"].to_numpy()
                yp = fg["y_prob"].to_numpy()
                yhat = fg["y_pred"].to_numpy()
                ftn, ffp, ffn, ftp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
                n_fold = len(fg)
                pi_fold = float((yt == 1).sum() / n_fold)
                always_att_f1 = float(2.0 * pi_fold / (1.0 + pi_fold))

                fold_tau = np.nan
                fold_tau_status = "unavailable_not_persisted"
                if rep == "T0":
                    m3_fold_p = m3_run_dir / "full_physical" / clf / "development" / f"fold_{fid_int}" / "fold_metrics.json"
                    if m3_fold_p.exists():
                        with open(m3_fold_p, encoding="utf-8") as f:
                            fold_tau = float(json.load(f)["threshold_tau_k"])
                        fold_tau_status = "recovered_from_m3"

                row = {
                    "representation": rep,
                    "classifier": clf,
                    "fold_id": fid_int,
                    "n_raw_features": int(agg["n_raw_features"]),
                    "n_retained_features": retained_counts.get((rep, fid_int), np.nan),
                    "fold_threshold": fold_tau,
                    "fold_threshold_status": fold_tau_status,
                    "n_rows": int(n_fold),
                    "n_attacks": int((yt == 1).sum()),
                    "ap_prevalence_baseline": pi_fold,
                    "always_attack_f1_baseline": always_att_f1,
                    "pr_auc": float(average_precision_score(yt, yp)),
                    "roc_auc": float(roc_auc_score(yt, yp)),
                    "attack_f1": float(f1_score(yt, yhat, zero_division=0)),
                    "attack_precision": float(precision_score(yt, yhat, zero_division=0)),
                    "attack_recall": float(recall_score(yt, yhat, zero_division=0)),
                    "fpr": float(ffp / (ffp + ftn)),
                    "predicted_positive_rate": float((ftp + ffp) / n_fold),
                    "tn": int(ftn),
                    "fp": int(ffp),
                    "fn": int(ffn),
                    "tp": int(ftp),
                }
                per_fold_rows.append(row)
                cand_fold_rows.append(row)
            per_fold_map[(rep, clf)] = pd.DataFrame(cand_fold_rows).set_index("fold_id")

            oof_cat = oof_df.merge(attack_cat_map, on="sample_id", how="left")
            norm_mask = oof_cat["y_true"] == 0
            for cat_name in ("Recon/Honeypot", "Non-Recon (OT/Script/Other)"):
                cat_att_mask = (oof_cat["y_true"] == 1) & (oof_cat["attack_category"] == cat_name)
                sub = oof_cat[norm_mask | cat_att_mask]
                y_sub = (sub["y_true"] == 1).astype(int).to_numpy()
                p_sub = sub["y_prob"].to_numpy()
                att_only = oof_cat[cat_att_mask]
                category_rows.append({
                    "representation": rep,
                    "classifier": clf,
                    "attack_category": cat_name,
                    "n_attacks": int(cat_att_mask.sum()),
                    "recall_at_fold_tau": float(att_only["y_pred"].mean()) if len(att_only) else np.nan,
                    "mean_prob_attack": float(att_only["y_prob"].mean()) if len(att_only) else np.nan,
                    "category_pr_auc_vs_normal": float(average_precision_score(y_sub, p_sub)),
                    "category_roc_auc_vs_normal": float(roc_auc_score(y_sub, p_sub)),
                })

    # Paired differences T1 - T0 and T2 - T0
    paired_rows: list[dict[str, Any]] = []
    for rep in ("T1", "T2"):
        for clf in PILOT_CLASSIFIERS:
            d = per_fold_map[(rep, clf)][["pr_auc", "roc_auc", "attack_f1"]] - per_fold_map[("T0", clf)][["pr_auc", "roc_auc", "attack_f1"]]
            for met in ("pr_auc", "roc_auc", "attack_f1"):
                vals = d[met].to_numpy(dtype=float)
                wins = int((vals > 1e-12).sum())
                losses = int((vals < -1e-12).sum())
                paired_rows.append({
                    "comparison": f"{rep}_minus_T0",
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

    t0_verification = verify_t0_reproduces_m3(t0_results, m3_run_dir=m3_run_dir)
    if not t0_verification["all_matched"]:
        raise RuntimeError(f"Fail-closed T0 verification failed: {t0_verification}")
    with open(output_dir / "t0_baseline_verification.json", "w", encoding="utf-8") as f:
        json.dump(t0_verification, f, indent=2)

    pd.DataFrame(summary_rows).to_csv(output_dir / "pilot_summary.csv", index=False)
    pd.DataFrame(per_fold_rows).to_csv(output_dir / "per_fold_metrics.csv", index=False)
    pd.DataFrame(category_rows).to_csv(output_dir / "attack_category_performance.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output_dir / "paired_differences_vs_t0.csv", index=False)

    k_folds = int(ref_oof["fold_id"].nunique())
    fits_per_candidate = k_folds * (1 + (k_folds - 1))
    total_fit_secs = sum(v for d in fit_timings.values() for v in d.values())
    workload_payload = {
        "strategy": data_cfg["splitting"]["strategy"],
        "partition": "development_only",
        "n_dev_rows": int(len(ref_oof)),
        "n_dev_attacks": int((ref_oof["y_true"] == 1).sum()),
        "k_folds": k_folds,
        "representations": list(PILOT_REPRESENTATIONS),
        "classifiers": list(PILOT_CLASSIFIERS),
        "feature_dimensions": feature_dims,
        "window_config": {
            "max_gap_seconds": max_gap_seconds,
            "short_window": short_window,
            "long_window": long_window,
            "n_sessions": int(meta_dev["source_session"].nunique()),
            "n_causal_segments": int(seg_preview["causal_segment_id"].nunique()),
            "all_segments_within_single_continuity_group": seg_cgs_max == 1,
            "all_segments_within_single_fold": seg_folds_max == 1,
        },
        "oof_parity_verified_across_all_9_candidates": oof_parity_all_ok,
        "fit_counts": {
            "outer_fits_per_candidate": k_folds,
            "inner_fits_per_candidate": k_folds * (k_folds - 1),
            "total_fits_per_candidate": fits_per_candidate,
            "total_candidates": len(PILOT_REPRESENTATIONS) * len(PILOT_CLASSIFIERS),
            "total_model_fits": fits_per_candidate * len(PILOT_REPRESENTATIONS) * len(PILOT_CLASSIFIERS),
        },
        "hyperparameters_used": {clf: m3_full_params[clf] for clf in PILOT_CLASSIFIERS},
        "timings_seconds": {
            "model_fits_by_rep_clf": {
                r: {c: round(v, 3) for c, v in d.items()} for r, d in fit_timings.items()
            },
            "model_fits_total": round(total_fit_secs, 3),
        },
        "t0_reproduces_m3_all_matched": bool(t0_verification["all_matched"]),
        "conclusion": (
            "Temporal features (T1, T2) did not consistently improve discrimination over static T0 "
            "under the tested configurations; the underlying cause is not conclusively established."
        ),
    }
    with open(output_dir / "workload_and_runtime.json", "w", encoding="utf-8") as f:
        json.dump(workload_payload, f, indent=2)
    logger.info("Finalized Milestone 3.1A pilot from saved artifacts | T0 reproduces M3: %s", t0_verification["all_matched"])
    return workload_payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Milestone 3.1A Development-Only Temporal Feature Pilot")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "outputs" / "milestone_3_1" / "temporal_pilot",
    )
    parser.add_argument("--max-gap-seconds", type=float, default=10.0)
    parser.add_argument("--finalize-from-saved", action="store_true")
    args = parser.parse_args()
    if args.finalize_from_saved:
        finalize_from_saved(output_dir=args.output_dir, max_gap_seconds=args.max_gap_seconds)
    else:
        run_temporal_pilot(output_dir=args.output_dir, max_gap_seconds=args.max_gap_seconds)


if __name__ == "__main__":
    main()
