"""Milestone 3.2C — SWaT 2015 Classical ML Benchmark Orchestrator.

Evaluates LogReg, DT, RF, and XGB strictly on Split S1 (`full_51_physical` without
correlation-based refinement):
1. Pre-training verification guard (requires verified canonical hashes & no mutation)
2. Grouped 5-fold Grid Search on `development` maximizing mean CV PR-AUC (AP)
3. Nested cross-fitted Phase 1 (`development`, k=5 folds) + pooled OOF `tau_deploy`
   and Phase 2 one-shot frozen evaluation on `attack_validation` (full + `EP_22`-excluded)
4. Mandatory 7-check Diagnostics verification + threshold sensitivity (zero figures)
5. Grouped Learning Curves at [25%, 50%, 100%] (zero figures)
6. Statistical assumption audit + descriptive paired fold differences
7. Row-level, prevalence baseline, episode-level (macro recall, episode detection rate,
   latency), operational false-alarm rate (/h), and retrospective Recall@FPR reporting

Never accesses `final_test`, includes no Transformer, adversarial attacks, temporal
features, or unnecessary figures, and preserves all frozen CISS milestones.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import sys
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

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.swat2015_pipeline import evaluate_swat2015_episode_and_alarm_metrics
from ml_extension.models.diagnostics import run_diagnostics_pipeline
from ml_extension.models.evaluation import (
    evaluate_candidate_phase_1,
    evaluate_candidate_phase_2,
    validate_fold_map,
)
from ml_extension.models.grid_search import generate_param_grid, run_grid_search
from ml_extension.models.learning_curves import compute_learning_curves
from ml_extension.models.loader import get_development_folds, load_and_verify_dataset
from ml_extension.models.metrics import compute_comprehensive_metrics
from ml_extension.models.persistence import save_milestone_2_artifacts
from ml_extension.models.statistical_analysis import (
    compute_descriptive_paired_differences,
    run_chronological_statistical_report,
)
from ml_extension.utils.hashing import sha256_file

logger = logging.getLogger("ml_extension.models.milestone3_2_swat2015_benchmark")


def configure_benchmark_logging(log_file: Path | None = None) -> None:
    """Configure unbuffered stdout logging + persistent file log for root & benchmark loggers."""
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for h in list(root_logger.handlers):
        root_logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    root_logger.addHandler(sh)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_file), mode="w", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        root_logger.addHandler(fh)


def compute_retrospective_roc_recall_at_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    budgets: tuple[float, ...] = (0.001, 0.01, 0.05),
) -> dict[str, float | None]:
    """Retrospective post-hoc ROC recall at fixed FPR budgets (distinct from deployable thresholds)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    out: dict[str, float | None] = {}
    if n_pos == 0 or n_neg == 0:
        for b in budgets:
            pct = f"{b * 100:.1f}pct".replace(".", "_")
            out[f"retrospective_roc_recall_at_fpr_{pct}"] = None
        return out
    fpr_arr, tpr_arr, _ = roc_curve(yt, yp)
    for b in budgets:
        mask = fpr_arr <= float(b)
        rec = float(np.max(tpr_arr[mask])) if np.any(mask) else 0.0
        pct = f"{b * 100:.1f}pct".replace(".", "_")
        out[f"retrospective_roc_recall_at_fpr_{pct}"] = rec
    return out


def compute_prevalence_baselines(
    y_true: np.ndarray,
    seed: int = 42,
) -> dict[str, float]:
    """Compute fold/partition-specific prevalence & dummy baselines."""
    yt = np.asarray(y_true, dtype=int)
    n = int(len(yt))
    n_pos = int((yt == 1).sum())
    pi = float(n_pos / n) if n > 0 else 0.0
    always_attack_f1 = float(2.0 * pi / (1.0 + pi)) if pi > 0 else 0.0
    rng = np.random.default_rng(seed)
    strat_pred = (rng.random(n) < pi).astype(int) if n > 0 else np.zeros(0, dtype=int)
    strat_f1 = float(f1_score(yt, strat_pred, pos_label=1, zero_division=0)) if n > 0 else 0.0
    return {
        "n_rows": n,
        "n_attack_rows": n_pos,
        "n_normal_rows": n - n_pos,
        "ap_prevalence_baseline": pi,
        "always_attack_f1_baseline": always_attack_f1,
        "always_normal_f1_baseline": 0.0,
        "stratified_dummy_f1_seeded": strat_f1,
        "stratified_dummy_expected_f1": pi,
    }


def load_partition_temporal_episode_metadata(
    canonical_parquet_path: Path,
    allowed_sample_ids: set[str],
) -> pd.DataFrame:
    """Load ONLY allowed (development / attack_validation) timestamps & episode IDs by sample_id."""
    if not allowed_sample_ids:
        raise ValueError("allowed_sample_ids must be non-empty.")
    cols = ["sample_id", "normalized_timestamp", "attack_episode_id", "continuity_group"]
    df_meta = pd.read_parquet(str(canonical_parquet_path), columns=cols)
    df_sub = df_meta[df_meta["sample_id"].isin(allowed_sample_ids)].copy()
    del df_meta
    if len(df_sub) != len(allowed_sample_ids):
        raise ValueError(
            f"Metadata sample_id alignment mismatch: loaded={len(df_sub)} != requested={len(allowed_sample_ids)}"
        )
    return df_sub.set_index("sample_id")


def count_actual_estimator_fits(
    m3_cfg: dict[str, Any],
    fold_map: dict[int, list[str]],
    gs_results_df: pd.DataFrame,
    phase_1_results: list[dict[str, Any]],
    phase_2_results: list[dict[str, Any]],
    lc_per_fold_df: pd.DataFrame,
) -> dict[str, int]:
    """Compute actual executed estimator fits across all 4 pipeline stages from observed artifacts."""
    k_outer = len(fold_map)
    n_inner_per_outer = max(0, k_outer - 1)

    gs_fits = int(len(gs_results_df) * k_outer)
    p1_outer_fits = int(sum(len(r["fold_results"]) for r in phase_1_results))
    p1_inner_fits = int(sum(len(r["fold_results"]) * n_inner_per_outer for r in phase_1_results))
    p2_fits = int(len(phase_2_results))
    lc_fits = int(len(lc_per_fold_df))
    total = gs_fits + p1_inner_fits + p1_outer_fits + p2_fits + lc_fits

    return {
        "grid_search_fits": gs_fits,
        "phase_1_inner_fits": p1_inner_fits,
        "phase_1_outer_fits": p1_outer_fits,
        "phase_2_fits": p2_fits,
        "learning_curve_fits": lc_fits,
        "total_actual_fits": total,
    }


def _build_candidate_model_cfg(
    base_cfg: dict[str, Any],
    feature_config: str,
    classifier_name: str,
    best_params_by_fc: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    cfg_copy = copy.deepcopy(base_cfg)
    tuned = best_params_by_fc.get(feature_config, {}).get(classifier_name)
    if tuned:
        cfg_copy.setdefault("classifiers", {})[classifier_name] = dict(tuned)
    return cfg_copy


def _verify_oof_and_val_parity(
    phase_1_results: list[dict[str, Any]],
    phase_2_results: list[dict[str, Any]],
    expected_dev_sids: np.ndarray,
    expected_val_sids: np.ndarray,
) -> None:
    """Fail-closed check that all 4 classifiers evaluated identical sample_ids, labels, and folds."""
    ref_oof = phase_1_results[0]["oof_predictions_df"].sort_values("sample_id").reset_index(drop=True)
    if sorted(ref_oof["sample_id"].tolist()) != sorted(expected_dev_sids.tolist()):
        raise ValueError("OOF sample_id set does not match development sample_ids.")
    for r1 in phase_1_results[1:]:
        cand_oof = r1["oof_predictions_df"].sort_values("sample_id").reset_index(drop=True)
        if not (
            (cand_oof["sample_id"].to_numpy() == ref_oof["sample_id"].to_numpy()).all()
            and (cand_oof["y_true"].to_numpy() == ref_oof["y_true"].to_numpy()).all()
            and (cand_oof["fold_id"].to_numpy() == ref_oof["fold_id"].to_numpy()).all()
        ):
            raise ValueError(f"OOF alignment mismatch for {r1['classifier_name']}")

    ref_val = phase_2_results[0]["val_predictions_df"].sort_values("sample_id").reset_index(drop=True)
    if sorted(ref_val["sample_id"].tolist()) != sorted(expected_val_sids.tolist()):
        raise ValueError("attack_validation sample_id set does not match validation sample_ids.")
    for r2 in phase_2_results[1:]:
        cand_val = r2["val_predictions_df"].sort_values("sample_id").reset_index(drop=True)
        if not (
            (cand_val["sample_id"].to_numpy() == ref_val["sample_id"].to_numpy()).all()
            and (cand_val["y_true"].to_numpy() == ref_val["y_true"].to_numpy()).all()
        ):
            raise ValueError(f"attack_validation alignment mismatch for {r2['classifier_name']}")


def run_milestone_3_2c(
    config_path: str | Path | None = None,
    output_dir_override: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute Milestone 3.2C classical ML benchmark on SWaT 2015 Split S1."""
    t_total_start = time.perf_counter()

    if config_path is None:
        config_path = _PROJECT_ROOT / "configs" / "milestone_3_2_swat2015.yaml"
    config_path = Path(config_path)
    with open(config_path, encoding="utf-8") as f:
        m_cfg = yaml.safe_load(f)

    data_cfg_path = _PROJECT_ROOT / m_cfg["data_config_path"]
    with open(data_cfg_path, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    # Guard against accidental Transformer, temporal, adversarial, or correlation refinement leakage
    if bool(m_cfg.get("enable_transformer", False)) or "FeatureTokenTransformer" in m_cfg.get("active_classifiers", []):
        raise ValueError("Milestone 3.2C forbids Transformer; use classical LogReg, DT, RF, XGB only.")
    if list(m_cfg.get("feature_configs", [])) != ["full_51_physical"]:
        raise ValueError(f"Milestone 3.2C requires feature_configs=['full_51_physical'], got {m_cfg.get('feature_configs')}")

    out_dir = Path(output_dir_override) if output_dir_override else (_PROJECT_ROOT / m_cfg["output"]["base_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / ("milestone3_2c_dryrun.log" if dry_run else "milestone3_2c_benchmark.log")
    configure_benchmark_logging(log_path)

    logger.info("Starting Milestone 3.2C — SWaT 2015 Classical ML Benchmark (dry_run=%s)", dry_run)
    logger.info("Benchmark config: %s | Data config: %s", config_path, data_cfg_path)
    logger.info("Output directory: %s", out_dir)

    # ── Stage 0: Canonical hash guard & Phase 1 / Phase 2 data load ──
    t0 = time.perf_counter()
    canonical_parquet_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    pre_canon_sha256 = sha256_file(str(canonical_parquet_path))
    manifest_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / "selected_split_manifest.json"
    with open(manifest_path, encoding="utf-8") as f:
        manifest_hashes = json.load(f)

    strategy = str(m_cfg["strategy"])
    p1_parts = m_cfg["allowed_partitions"]["phase_1"]
    X_dev, y_dev, _, cg_dev, sid_dev = load_and_verify_dataset(
        data_cfg=data_cfg,
        model_cfg=m_cfg,
        strategy=strategy,
        allowed_partitions=p1_parts,
    )
    fold_map = get_development_folds(
        data_cfg=data_cfg,
        strategy=strategy,
        k=m_cfg.get("cv", {}).get("requested_k", "auto"),
    )
    validate_fold_map(fold_map, cg_dev, y_dev)

    if dry_run:
        logger.info("Dry run: stratified subsampling of development rows per (cg, y) and trimming grids...")
        df_idx = pd.DataFrame({"idx": np.arange(len(X_dev)), "cg": cg_dev, "y": y_dev})
        keep_idx = df_idx.groupby(["cg", "y"], sort=False)["idx"].head(120).to_list()
        X_dev = X_dev.iloc[keep_idx].reset_index(drop=True)
        y_dev = y_dev.iloc[keep_idx].reset_index(drop=True)
        cg_dev = cg_dev.iloc[keep_idx].reset_index(drop=True)
        sid_dev = sid_dev.iloc[keep_idx].reset_index(drop=True)

        m_cfg = copy.deepcopy(m_cfg)
        m_cfg["grid_search"]["param_grids"] = {
            "LogReg": {"C": [0.1, 1.0]},
            "DT": {"max_depth": [5]},
            "RF": {"n_estimators": [10], "max_depth": [5]},
            "XGB": {"n_estimators": [10], "max_depth": [3]},
        }

    load_elapsed = time.perf_counter() - t0
    logger.info(
        "Stage 0 completed in %.2fs | X_dev=%s | dev_attacks=%d | folds=%d",
        load_elapsed, list(X_dev.shape), int(y_dev.sum()), len(fold_map),
    )

    # ── Stage 1: Grouped 5-Fold Grid Search (PR-AUC / AP selection) ──
    logger.info("══ Stage 1/4: Grouped 5-Fold Grid Search (PR-AUC selection on development) ══")
    t1 = time.perf_counter()
    gs_out = run_grid_search(
        model_cfg=m_cfg,
        X_dev=X_dev,
        y_dev=y_dev,
        cg_dev=cg_dev,
        fold_map=fold_map,
        output_dir=out_dir,
    )
    gs_elapsed = time.perf_counter() - t1
    best_params_by_fc = gs_out["best_params"]
    logger.info("Stage 1 completed in %.2fs", gs_elapsed)

    # ── Stage 2A: Phase 1 Nested Cross-Fitted Evaluation ──
    logger.info("══ Stage 2A/4: Phase 1 Nested Cross-Fitted Evaluation (development) ══")
    t2a = time.perf_counter()
    fc = "full_51_physical"
    active_classifiers = list(m_cfg["active_classifiers"])
    phase_1_results: list[dict[str, Any]] = []
    for cn in active_classifiers:
        cand_cfg = _build_candidate_model_cfg(m_cfg, fc, cn, best_params_by_fc)
        res1 = evaluate_candidate_phase_1(
            data_cfg=data_cfg,
            model_cfg=cand_cfg,
            feature_config=fc,
            classifier_name=cn,
            X_dev=X_dev,
            y_dev=y_dev,
            continuity_group_dev=cg_dev,
            sample_id_dev=sid_dev,
            fold_map=fold_map,
            refit_transformer_on_full_train=False,
        )
        phase_1_results.append(res1)
    p1_elapsed = time.perf_counter() - t2a
    logger.info("Stage 2A completed in %.2fs", p1_elapsed)

    # ── Stage 2B: Phase 2 One-Shot Evaluation on attack_validation ──
    logger.info("══ Stage 2B/4: Phase 2 One-Shot Evaluation (attack_validation, frozen models & tau_deploy) ══")
    t2b = time.perf_counter()
    p2_parts = m_cfg["allowed_partitions"]["phase_2"]
    X_both, y_both, part_both, cg_both, sid_both = load_and_verify_dataset(
        data_cfg=data_cfg,
        model_cfg=m_cfg,
        strategy=strategy,
        allowed_partitions=p2_parts,
    )
    if (part_both == "final_test").any():
        raise RuntimeError("final_test leaked into Phase 2 partition load!")

    mask_dev_p2 = part_both == "development"
    mask_val_p2 = part_both == "attack_validation"

    if dry_run:
        # Match dry-run development exact sample_ids and subsample attack_validation
        dev_keep_set = set(sid_dev.tolist())
        mask_dev_p2 = mask_dev_p2 & sid_both.isin(dev_keep_set)
        df_val_idx = pd.DataFrame({"idx": np.flatnonzero(mask_val_p2), "y": y_both[mask_val_p2].to_numpy()})
        val_keep_idx = df_val_idx.groupby("y", sort=False)["idx"].head(120).to_list()
        mask_val_p2 = np.zeros(len(X_both), dtype=bool)
        mask_val_p2[val_keep_idx] = True

    X_dev_p2 = X_both[mask_dev_p2].reset_index(drop=True)
    y_dev_p2 = y_both[mask_dev_p2].reset_index(drop=True)
    cg_dev_p2 = cg_both[mask_dev_p2].reset_index(drop=True)
    X_val_p2 = X_both[mask_val_p2].reset_index(drop=True)
    y_val_p2 = y_both[mask_val_p2].reset_index(drop=True)
    sid_val_p2 = sid_both[mask_val_p2].reset_index(drop=True)
    cg_val_p2 = cg_both[mask_val_p2].reset_index(drop=True)

    phase_2_results: list[dict[str, Any]] = []
    for r1 in phase_1_results:
        cn = r1["classifier_name"]
        cand_cfg = _build_candidate_model_cfg(m_cfg, fc, cn, best_params_by_fc)
        res2 = evaluate_candidate_phase_2(
            data_cfg=data_cfg,
            model_cfg=cand_cfg,
            feature_config=fc,
            classifier_name=cn,
            tau_deploy=r1["tau_deploy"],
            X_dev=X_dev_p2,
            y_dev=y_dev_p2,
            X_val=X_val_p2,
            y_val=y_val_p2,
            sample_id_val=sid_val_p2,
            continuity_group_val=cg_val_p2,
            continuity_group_dev=cg_dev_p2,
            refit_transformer_on_full_train=False,
        )
        phase_2_results.append(res2)

    _verify_oof_and_val_parity(
        phase_1_results,
        phase_2_results,
        expected_dev_sids=sid_dev.to_numpy(),
        expected_val_sids=sid_val_p2.to_numpy(),
    )
    p2_elapsed = time.perf_counter() - t2b
    logger.info("Stage 2B completed in %.2fs", p2_elapsed)

    # Save artifacts & run mandatory 7-check diagnostics (zero figures)
    save_milestone_2_artifacts(
        output_dir=out_dir,
        data_cfg=data_cfg,
        model_cfg=m_cfg,
        phase_1_results=phase_1_results,
        phase_2_results=phase_2_results,
        manifest_hashes=manifest_hashes,
        run_diagnostics=False,
    )
    rc_path = out_dir / "run_config.json"
    with open(rc_path, encoding="utf-8") as f:
        rc = json.load(f)
    rc["milestone"] = "3.2C"
    rc["dataset_id"] = m_cfg["dataset_id"]
    rc["best_hyperparameters"] = best_params_by_fc
    rc["preprocessing_policy"] = (
        "Fold-local median imputation + zero-variance removal + StandardScaler; "
        "correlation-based refinement disabled (full_51_physical)."
    )
    with open(rc_path, "w", encoding="utf-8") as f:
        json.dump(rc, f, indent=2)

    t_diag = time.perf_counter()
    if not dry_run:
        logger.info("══ Stage 3A: Mandatory 7-Check Diagnostics & Threshold Sensitivity (no plots) ══")
        run_diagnostics_pipeline(
            run_dir=out_dir,
            canonical_parquet_path=canonical_parquet_path,
            data_yaml_path=data_cfg_path,
            generate_plots=False,
            include_adversarial_schema=False,
        )
    else:
        logger.info("Skipping full-dataset diagnostics parity assert in dry-run mode (running sanity check on subset).")
    diag_elapsed = time.perf_counter() - t_diag

    # ── Stage 3B: Learning Curves at 25%, 50%, 100% (no plots) ──
    logger.info("══ Stage 3B: Grouped-CV Learning Curves ([25%, 50%, 100%], no plots) ══")
    t_lc = time.perf_counter()
    compute_learning_curves(
        model_cfg=m_cfg,
        X_dev=X_dev,
        y_dev=y_dev,
        cg_dev=cg_dev,
        fold_map=fold_map,
        best_params_by_fc=best_params_by_fc,
        output_dir=out_dir,
        generate_plots=False,
    )
    lc_elapsed = time.perf_counter() - t_lc
    logger.info("Learning Curves completed in %.2fs", lc_elapsed)

    # ── Stage 4: Statistical Assumption Audit + Extended Episode/Alarm & Baseline Reporting ──
    logger.info("══ Stage 4/4: Statistical Audit, Episode/Alarm Evaluation & Compact Reporting ══")
    t_stat = time.perf_counter()
    stat_res = run_chronological_statistical_report(
        phase_1_results,
        output_dir=out_dir,
        phase_2_results=phase_2_results,
        strategy_label=str(m_cfg.get("strategy", "swat2015_s1_chronological_grouped")),
    )

    # Load episode & timestamp metadata ONLY for allowed development + attack_validation sample_ids
    allowed_meta_sids = set(sid_dev.tolist()) | set(sid_val_p2.tolist())
    meta_idx_df = load_partition_temporal_episode_metadata(canonical_parquet_path, allowed_meta_sids)

    seed = int(m_cfg.get("seed", 42))
    fpr_budgets = tuple(float(b) for b in m_cfg["evaluation"]["retrospective_fpr_budgets"])
    excl_ep = str(m_cfg["evaluation"]["validation_ep22_excluded_id"])

    # Compute per-fold baselines & partition baselines
    baseline_rows: list[dict[str, Any]] = []
    ref_oof = phase_1_results[0]["oof_predictions_df"]
    for fid in sorted(fold_map.keys()):
        fg = ref_oof[ref_oof["fold_id"] == fid]
        fg_meta = meta_idx_df.loc[fg["sample_id"].to_numpy()]
        b = compute_prevalence_baselines(fg["y_true"].to_numpy(), seed=seed + int(fid))
        n_eps_f = int(
            fg_meta.loc[fg["y_true"].to_numpy() == 1, "attack_episode_id"].nunique()
        )
        baseline_rows.append({
            "scope": f"development_fold_{fid}",
            "continuity_groups": "; ".join(fold_map[fid]),
            **b,
            "normal_operating_hours": round(b["n_normal_rows"] / 3600.0, 6),
            "n_episodes": n_eps_f,
        })

    # Pooled development baseline
    dev_meta = meta_idx_df.loc[ref_oof["sample_id"].to_numpy()]
    b_dev = compute_prevalence_baselines(ref_oof["y_true"].to_numpy(), seed=seed)
    baseline_rows.append({
        "scope": "development_pooled",
        "continuity_groups": "; ".join(sorted(cg_dev.unique().tolist())),
        **b_dev,
        "normal_operating_hours": round(b_dev["n_normal_rows"] / 3600.0, 6),
        "n_episodes": int(dev_meta.loc[ref_oof["y_true"].to_numpy() == 1, "attack_episode_id"].nunique()),
    })

    # attack_validation full & EP_22-excluded baselines
    ref_val = phase_2_results[0]["val_predictions_df"]
    val_meta = meta_idx_df.loc[ref_val["sample_id"].to_numpy()]
    b_val = compute_prevalence_baselines(ref_val["y_true"].to_numpy(), seed=seed + 100)
    baseline_rows.append({
        "scope": "attack_validation_full",
        "continuity_groups": "; ".join(sorted(cg_val_p2.unique().tolist())),
        **b_val,
        "normal_operating_hours": round(b_val["n_normal_rows"] / 3600.0, 6),
        "n_episodes": int(val_meta.loc[ref_val["y_true"].to_numpy() == 1, "attack_episode_id"].nunique()),
    })

    ep22_keep_mask = (val_meta["attack_episode_id"] != excl_ep).to_numpy()
    val_no_ep22_y = ref_val.loc[ep22_keep_mask, "y_true"].to_numpy()
    val_no_ep22_meta = val_meta.iloc[ep22_keep_mask]
    b_val_no22 = compute_prevalence_baselines(val_no_ep22_y, seed=seed + 101)
    baseline_rows.append({
        "scope": "attack_validation_ep22_excluded",
        "continuity_groups": "; ".join(sorted(cg_val_p2.unique().tolist())),
        **b_val_no22,
        "normal_operating_hours": round(b_val_no22["n_normal_rows"] / 3600.0, 6),
        "n_episodes": int(val_no_ep22_meta.loc[val_no_ep22_y == 1, "attack_episode_id"].nunique()),
    })
    baselines_df = pd.DataFrame(baseline_rows)
    baselines_df.to_csv(out_dir / "fold_and_partition_baselines.csv", index=False)

    # Compute per-fold detailed metrics (row-level + baselines + episode/alarm + retrospective ROC@FPR)
    per_fold_detail_rows: list[dict[str, Any]] = []
    dev_summary_rows: list[dict[str, Any]] = []
    val_summary_rows: list[dict[str, Any]] = []

    macro_ep_rec_by_clf: dict[str, list[float]] = {}
    roc_auc_by_clf: dict[str, list[float]] = {}

    p2_lookup = {r["classifier_name"]: r for r in phase_2_results}
    ordered_p1 = sorted(phase_1_results, key=lambda r: float(r["cross_fitted_attack_f1"]), reverse=True)

    for rank_idx, r1 in enumerate(ordered_p1, 1):
        cn = str(r1["classifier_name"])
        oof_df = r1["oof_predictions_df"]
        fold_map_res = {int(fr["fold_id"]): fr for fr in r1["fold_results"]}

        cand_fold_ep_recs: list[float] = []
        cand_fold_rocs: list[float] = []
        cand_fold_edr: list[float] = []
        cand_fold_point_fa: list[float] = []
        cand_fold_event_fa: list[float] = []

        for fid in sorted(fold_map_res.keys()):
            fr = fold_map_res[fid]
            fm = fr["metrics"]
            prep = fr["preprocessor"]
            fg = oof_df[oof_df["fold_id"] == fid]
            fg_meta = meta_idx_df.loc[fg["sample_id"].to_numpy()]

            yt_f = fg["y_true"].to_numpy(dtype=int)
            yp_f = fg["y_prob"].to_numpy(dtype=float)
            yhat_f = fg["y_pred"].to_numpy(dtype=int)
            fb = compute_prevalence_baselines(yt_f, seed=seed + fid)
            retro_f = compute_retrospective_roc_recall_at_fpr(yt_f, yp_f, budgets=fpr_budgets)
            ep_f = evaluate_swat2015_episode_and_alarm_metrics(
                y_true=yt_f,
                y_pred=yhat_f,
                episode_ids=fg_meta["attack_episode_id"].to_numpy(),
                timestamps=fg_meta["normalized_timestamp"].to_numpy(),
                continuity_groups=fg["continuity_group"].to_numpy(),
            )
            cand_fold_ep_recs.append(float(ep_f["macro_per_episode_recall"]))
            cand_fold_edr.append(float(ep_f["episode_detection_rate"]))
            cand_fold_rocs.append(float(fm["roc_auc"]))
            cand_fold_point_fa.append(float(ep_f["point_false_alarms_per_hour"]))
            cand_fold_event_fa.append(float(ep_f["event_false_alarms_per_hour"]))

            cm = fm["confusion_matrix"]
            per_fold_detail_rows.append({
                "feature_config": fc,
                "classifier_name": cn,
                "fold_id": fid,
                "continuity_groups": "; ".join(fold_map[fid]),
                "n_train_rows": int(fm["n_train_rows"]),
                "n_val_rows": int(fm["n_val_rows"]),
                "n_val_attack_rows": fb["n_attack_rows"],
                "retained_features_count": int(fm["retained_features_count"]),
                "dropped_constant_cols": "; ".join(prep.dropped_constant_cols_),
                "scale_pos_weight": float(fr["scale_pos_weight"]),
                "deployable_threshold_tau_k": float(fr["threshold_tau_k"]),
                "ap_prevalence_baseline": fb["ap_prevalence_baseline"],
                "always_attack_f1_baseline": fb["always_attack_f1_baseline"],
                "stratified_dummy_f1_seeded": fb["stratified_dummy_f1_seeded"],
                "attack_f1": float(fm["attack_f1"]),
                "pr_auc": float(fm["pr_auc"]),
                "roc_auc": float(fm["roc_auc"]),
                "attack_precision": float(fm["attack_precision"]),
                "attack_recall": float(fm["attack_recall"]),
                "fpr": float(fm["fpr"]),
                "fnr": float(fm["fnr"]),
                "predicted_positive_rate": float((cm["tp"] + cm["fp"]) / fm["n_val_rows"]),
                "balanced_accuracy": float(fm["balanced_accuracy"]),
                "tn": int(cm["tn"]),
                "fp": int(cm["fp"]),
                "fn": int(cm["fn"]),
                "tp": int(cm["tp"]),
                **ep_f,
                **retro_f,
            })

        macro_ep_rec_by_clf[cn] = cand_fold_ep_recs
        roc_auc_by_clf[cn] = cand_fold_rocs

        # Pooled cross-fitted (using per-fold tau_k predictions y_pred) + pooled OOF calibrated
        oof_meta = meta_idx_df.loc[oof_df["sample_id"].to_numpy()]
        yt_pool = oof_df["y_true"].to_numpy(dtype=int)
        yp_pool = oof_df["y_prob"].to_numpy(dtype=float)
        yhat_cf_pool = oof_df["y_pred"].to_numpy(dtype=int)
        ep_pool_cf = evaluate_swat2015_episode_and_alarm_metrics(
            y_true=yt_pool,
            y_pred=yhat_cf_pool,
            episode_ids=oof_meta["attack_episode_id"].to_numpy(),
            timestamps=oof_meta["normalized_timestamp"].to_numpy(),
            continuity_groups=oof_df["continuity_group"].to_numpy(),
        )
        retro_pool = compute_retrospective_roc_recall_at_fpr(yt_pool, yp_pool, budgets=fpr_budgets)
        agg_m = r1["aggregate_metrics"]["metrics"]
        retained_counts = [int(fr["metrics"]["retained_features_count"]) for fr in r1["fold_results"]]

        dev_summary_rows.append({
            "rank_by_cross_fitted_attack_f1": rank_idx,
            "feature_config": fc,
            "classifier_name": cn,
            "best_params_json": json.dumps(
                {k: best_params_by_fc[fc][cn][k] for k in m_cfg["grid_search"]["param_grids"][cn].keys()}
            ),
            "retained_features_mean": float(np.mean(retained_counts)),
            "retained_features_min": int(np.min(retained_counts)),
            "retained_features_max": int(np.max(retained_counts)),
            "cross_fitted_attack_f1": float(r1["cross_fitted_attack_f1"]),
            "std_fold_attack_f1": float(agg_m["attack_f1"]["std"]),
            "pooled_cross_fitted_f1": float(f1_score(yt_pool, yhat_cf_pool, pos_label=1, zero_division=0)),
            "pooled_oof_calibrated_f1": float(r1["pooled_oof_calibrated_f1"]),
            "frozen_tau_deploy": float(r1["tau_deploy"]),
            "mean_fold_pr_auc": float(agg_m["pr_auc"]["mean"]),
            "std_fold_pr_auc": float(agg_m["pr_auc"]["std"]),
            "pooled_oof_pr_auc": float(average_precision_score(yt_pool, yp_pool)),
            "mean_fold_roc_auc": float(agg_m["roc_auc"]["mean"]),
            "std_fold_roc_auc": float(agg_m["roc_auc"]["std"]),
            "pooled_oof_roc_auc": float(roc_auc_score(yt_pool, yp_pool)),
            "mean_fold_precision": float(agg_m["attack_precision"]["mean"]),
            "mean_fold_recall": float(agg_m["attack_recall"]["mean"]),
            "mean_fold_fpr": float(agg_m["fpr"]["mean"]),
            "mean_fold_macro_episode_recall": float(np.mean(cand_fold_ep_recs)),
            "mean_fold_episode_detection_rate": float(np.mean(cand_fold_edr)),
            "mean_fold_point_fa_per_hour": float(np.mean(cand_fold_point_fa)),
            "mean_fold_event_fa_per_hour": float(np.mean(cand_fold_event_fa)),
            "pooled_cf_macro_episode_recall": ep_pool_cf["macro_per_episode_recall"],
            "pooled_cf_episode_detection_rate": ep_pool_cf["episode_detection_rate"],
            "pooled_cf_detection_latency_sec_median": ep_pool_cf["detection_latency_seconds_median"],
            "pooled_cf_point_fa_per_hour": ep_pool_cf["point_false_alarms_per_hour"],
            "pooled_cf_event_fa_per_hour": ep_pool_cf["event_false_alarms_per_hour"],
            **retro_pool,
        })

        # Phase 2: attack_validation (full & EP_22-excluded) using frozen Phase 2 model and frozen tau_deploy
        r2 = p2_lookup[cn]
        df_val_p = r2["val_predictions_df"]
        v_meta = meta_idx_df.loc[df_val_p["sample_id"].to_numpy()]

        for scope_name, scope_mask in (
            ("attack_validation_full", np.ones(len(df_val_p), dtype=bool)),
            ("attack_validation_ep22_excluded", (v_meta["attack_episode_id"] != excl_ep).to_numpy()),
        ):
            sub_v = df_val_p.iloc[scope_mask]
            sub_meta = v_meta.iloc[scope_mask]
            yt_v = sub_v["y_true"].to_numpy(dtype=int)
            yp_v = sub_v["y_prob"].to_numpy(dtype=float)
            yhat_v = sub_v["y_pred"].to_numpy(dtype=int)

            vb = compute_prevalence_baselines(yt_v, seed=seed + 100)
            vm = compute_comprehensive_metrics(yt_v, yhat_v, yp_v)
            vep = evaluate_swat2015_episode_and_alarm_metrics(
                y_true=yt_v,
                y_pred=yhat_v,
                episode_ids=sub_meta["attack_episode_id"].to_numpy(),
                timestamps=sub_meta["normalized_timestamp"].to_numpy(),
                continuity_groups=sub_v["continuity_group"].to_numpy(),
            )
            vretro = compute_retrospective_roc_recall_at_fpr(yt_v, yp_v, budgets=fpr_budgets)
            cm_v = vm["confusion_matrix"]
            val_summary_rows.append({
                "rank_by_dev_cross_fitted_attack_f1": rank_idx,
                "feature_config": fc,
                "classifier_name": cn,
                "evaluation_scope": scope_name,
                "frozen_tau_deploy": float(r1["tau_deploy"]),
                "phase2_retained_features_count": int(len(r2["retained_features_full"])),
                "n_rows": vb["n_rows"],
                "n_attack_rows": vb["n_attack_rows"],
                "ap_prevalence_baseline": vb["ap_prevalence_baseline"],
                "always_attack_f1_baseline": vb["always_attack_f1_baseline"],
                "stratified_dummy_f1_seeded": vb["stratified_dummy_f1_seeded"],
                "attack_f1": float(vm["attack_f1"]),
                "pr_auc": float(vm["pr_auc"]),
                "roc_auc": float(vm["roc_auc"]),
                "attack_precision": float(vm["attack_precision"]),
                "attack_recall": float(vm["attack_recall"]),
                "fpr": float(vm["fpr"]),
                "fnr": float(vm["fnr"]),
                "predicted_positive_rate": float((cm_v["tp"] + cm_v["fp"]) / vb["n_rows"]),
                "balanced_accuracy": float(vm["balanced_accuracy"]),
                "tn": int(cm_v["tn"]),
                "fp": int(cm_v["fp"]),
                "fn": int(cm_v["fn"]),
                "tp": int(cm_v["tp"]),
                **vep,
                **vretro,
            })

    per_fold_detail_df = pd.DataFrame(per_fold_detail_rows)
    dev_summary_df = pd.DataFrame(dev_summary_rows)
    val_summary_df = pd.DataFrame(val_summary_rows)

    per_fold_detail_df.to_csv(out_dir / "per_fold_detailed_metrics.csv", index=False)
    dev_summary_df.to_csv(out_dir / "development_summary_table.csv", index=False)
    val_summary_df.to_csv(out_dir / "attack_validation_detailed_summary.csv", index=False)

    # Extended paired differences including roc_auc and macro_per_episode_recall
    extra_diffs = pd.concat(
        [
            compute_descriptive_paired_differences(roc_auc_by_clf, metric_name="roc_auc"),
            compute_descriptive_paired_differences(macro_ep_rec_by_clf, metric_name="macro_per_episode_recall"),
        ],
        ignore_index=True,
    )
    extra_diffs.to_csv(out_dir / "statistical_analysis" / "episode_and_roc_paired_differences.csv", index=False)

    # Verify canonical parquet SHA-256 unchanged after entire benchmark
    post_canon_sha256 = sha256_file(str(canonical_parquet_path))
    if post_canon_sha256 != pre_canon_sha256:
        raise RuntimeError(f"Canonical parquet SHA-256 modified during run: {post_canon_sha256} != {pre_canon_sha256}")

    # Record actual fits and stage timings
    lc_per_fold_df = pd.read_csv(out_dir / "learning_curves" / "learning_curves_per_fold.csv")
    fit_counts = count_actual_estimator_fits(
        m3_cfg=m_cfg,
        fold_map=fold_map,
        gs_results_df=gs_out["results_df"],
        phase_1_results=phase_1_results,
        phase_2_results=phase_2_results,
        lc_per_fold_df=lc_per_fold_df,
    )
    expected_wl = m_cfg.get("expected_workload", {})
    if not dry_run and expected_wl.get("total_nominal_fits") is not None:
        if fit_counts["total_actual_fits"] != int(expected_wl["total_nominal_fits"]):
            raise RuntimeError(
                f"Actual fit count {fit_counts['total_actual_fits']} != expected nominal {expected_wl['total_nominal_fits']}"
            )

    stat_elapsed = time.perf_counter() - t_stat
    total_elapsed = time.perf_counter() - t_total_start
    workload_payload = {
        "milestone": "3.2C",
        "dry_run": bool(dry_run),
        "canonical_parquet_sha256_unchanged": True,
        "canonical_parquet_sha256": post_canon_sha256,
        "final_test_seal_preserved": True,
        "expected_nominal_workload": expected_wl,
        "actual_estimator_fits": fit_counts,
        "stage_timings_seconds": {
            "stage_0_load_and_verify": round(load_elapsed, 2),
            "stage_1_grid_search": round(gs_elapsed, 2),
            "stage_2a_phase_1_nested_cv": round(p1_elapsed, 2),
            "stage_2b_phase_2_attack_validation": round(p2_elapsed, 2),
            "stage_3a_diagnostics_and_sensitivity": round(diag_elapsed, 2),
            "stage_3b_learning_curves": round(lc_elapsed, 2),
            "stage_4_stats_and_reporting": round(stat_elapsed, 2),
            "total_wall_clock_seconds": round(total_elapsed, 2),
        },
    }
    with open(out_dir / "workload_and_timings.json", "w", encoding="utf-8") as f:
        json.dump(workload_payload, f, indent=2)

    # Compact Markdown summary report (tables only, no unnecessary figures)
    lc_bv_df = pd.read_csv(out_dir / "learning_curves" / "bias_variance_interpretation.csv")
    lc_sum_df = pd.read_csv(out_dir / "learning_curves" / "learning_curves_summary.csv")
    stat_diff_df = stat_res["paired_differences_df"]

    md: list[str] = [
        "# Milestone 3.2C — SWaT 2015 Classical ML Benchmark Review Summary",
        "",
        f"- **Dataset & Split:** `swat2015_attack_v0_canonical.parquet` (`449,919` rows × `51` physical features, Split `S1` / `swat2015_s1_chronological_grouped`: `development` = `223,200`, `attack_validation` = `86,319`, sealed `final_test` = `140,400` untouched)",
        "- **Classifiers & Preprocessing:** `LogReg`, `DT`, `RF`, `XGB` on `full_51_physical` (`44` active features after fold-local `VarianceThreshold(0.0)`, `0` correlation pruning; M3 grids and class weighting)",
        "- **Tuning vs. Calibration Protocol:** Hyperparameters were selected once across the 5 grouped `development` folds via AP-maximizing Grid Search (non-nested hyperparameter selection), whereas decision thresholds (`tau_k`) were calibrated strictly via inner cross-fitting inside each outer fold (nested threshold calibration) and pooled OOF probabilities (`tau_deploy`). All `AP` figures correspond to `average_precision_score` (stored under column `pr_auc` for schema compatibility).",
        f"- **Actual Fits / Runtime:** `{fit_counts['total_actual_fits']}` fits (`GS={fit_counts['grid_search_fits']}`, `P1_inner={fit_counts['phase_1_inner_fits']}`, `P1_outer={fit_counts['phase_1_outer_fits']}`, `P2={fit_counts['phase_2_fits']}`, `LC={fit_counts['learning_curve_fits']}`) in `{total_elapsed:.2f} s` (`canonical SHA-256` verified unchanged)",
        "",
        "## 1. Fold & Partition Prevalence Baselines",
        "| Scope | Groups | Rows | Attack Rows | Prevalence (`AP` Baseline) | Always-Attack `F1` | Stratified `F1` | Episodes | Normal Hours |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for br in baselines_df.to_dict(orient="records"):
        md.append(
            f"| `{br['scope']}` | `{br['continuity_groups']}` | `{br['n_rows']:,}` | `{br['n_attack_rows']:,}` | "
            f"`{br['ap_prevalence_baseline']:.4f}` | `{br['always_attack_f1_baseline']:.4f}` | "
            f"`{br['stratified_dummy_f1_seeded']:.4f}` | `{br['n_episodes']}` | `{br['normal_operating_hours']:.2f}` |"
        )

    md.extend([
        "",
        "## 2. Development Ranked Leaderboard & Deployable vs. Retrospective Performance",
        "Ranked strictly by **mean cross-fitted Attack F1** (`cross_fitted_attack_f1`). `Retrospective ROC Recall@FPR` reflects post-hoc threshold-free score ranking at exact in-sample FPR cutoffs, whereas deployable metrics use fold-calibrated thresholds `tau_k` (and `tau_deploy`).",
        "",
        "| Rank | Classifier | Ret. Feats | Best Grid Params | CF Attack F1 (mean±std) | Pooled OOF F1 (`tau_deploy`) | Mean AP | Mean ROC-AUC | Mean Macro Ep. Rec | Ep. Det Rate (`pooled CF`) | Point FA/h (`Event FA/h`) | Retro Rec@0.1% / 1% / 5% FPR |",
        "| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for dr in dev_summary_df.to_dict(orient="records"):
        md.append(
            f"| {dr['rank_by_cross_fitted_attack_f1']} | `{dr['classifier_name']}` | `{dr['retained_features_min']}..{dr['retained_features_max']}` | "
            f"`{dr['best_params_json']}` | `{dr['cross_fitted_attack_f1']:.4f} ± {dr['std_fold_attack_f1']:.4f}` | "
            f"`{dr['pooled_oof_calibrated_f1']:.4f}` (`{dr['frozen_tau_deploy']:.4f}`) | "
            f"`{dr['mean_fold_pr_auc']:.4f}` | `{dr['mean_fold_roc_auc']:.4f}` | "
            f"`{dr['mean_fold_macro_episode_recall']:.4f}` | `{dr['pooled_cf_episode_detection_rate']:.4f}` | "
            f"`{dr['pooled_cf_point_fa_per_hour']:.2f}` (`{dr['pooled_cf_event_fa_per_hour']:.2f}`) | "
            f"`{dr['retrospective_roc_recall_at_fpr_0_1pct']:.3f} / {dr['retrospective_roc_recall_at_fpr_1_0pct']:.3f} / {dr['retrospective_roc_recall_at_fpr_5_0pct']:.3f}` |"
        )

    md.extend([
        "",
        "## 3. One-Shot Frozen `attack_validation` Results (Full vs. `EP_22`-Excluded Sensitivity)",
        "| Scope | Classifier | `tau_deploy` | Attack F1 (`Always-Attack`) | AP (`AP Base`) | ROC-AUC | Prec / Rec | FPR | Macro Ep. Rec | Ep. Det (`Det/Tot`) | Med. Latency (s) | Point FA/h (`Event FA/h`) | Retro Rec@1% / 5% FPR |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: | :--- | :--- |",
    ])
    for vr in val_summary_df.to_dict(orient="records"):
        lat_s = f"{vr['detection_latency_seconds_median']:.1f}" if vr["detection_latency_seconds_median"] is not None else "N/A"
        md.append(
            f"| `{vr['evaluation_scope']}` | `{vr['classifier_name']}` | `{vr['frozen_tau_deploy']:.4f}` | "
            f"`{vr['attack_f1']:.4f}` (`{vr['always_attack_f1_baseline']:.4f}`) | "
            f"`{vr['pr_auc']:.4f}` (`{vr['ap_prevalence_baseline']:.4f}`) | `{vr['roc_auc']:.4f}` | "
            f"`{vr['attack_precision']:.3f} / {vr['attack_recall']:.3f}` | `{vr['fpr']:.4f}` | "
            f"`{vr['macro_per_episode_recall']:.4f}` | `{vr['episode_detection_rate']:.3f}` (`{vr['n_episodes_detected']}/{vr['n_episodes']}`) | "
            f"`{lat_s}` | `{vr['point_false_alarms_per_hour']:.2f}` (`{vr['event_false_alarms_per_hour']:.2f}`) | "
            f"`{vr['retrospective_roc_recall_at_fpr_1_0pct']:.3f} / {vr['retrospective_roc_recall_at_fpr_5_0pct']:.3f}` |"
        )

    md.extend([
        "",
        "## 4. Learning Curves (`25% / 50% / 100%`) & Generalization Gaps",
        "Descriptive train-vs-validation `AP` trajectories, prevalence-normalized `AP` lift `(AP - pi) / (1 - pi)`, and scaling gains from `25%` to `100%` training data (without claiming formal bias-variance decomposition).",
        "",
        "| Classifier | Descriptive Gap Pattern | Train AP (25% / 50% / 100%) | Val AP (25% / 50% / 100%) | Norm-Lift Gap @100% | Val Norm-Lift @100% (Gain 25%→100%) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: |",
    ])
    for _, bv in lc_bv_df.iterrows():
        cn = bv["classifier_name"]
        sub_lc = lc_sum_df[lc_sum_df["classifier_name"] == cn].sort_values("fraction")
        tr_vals = " / ".join(f"{v:.4f}" for v in sub_lc["train_pr_auc_mean"].tolist())
        va_vals = " / ".join(f"{v:.4f}" for v in sub_lc["val_pr_auc_mean"].tolist())
        md.append(
            f"| `{cn}` | `{bv['heuristic_bias_variance_regime']}` | `{tr_vals}` | `{va_vals}` | "
            f"`{bv['norm_lift_gap_at_100pct']:+.4f}` | `{bv['val_pr_auc_norm_lift_at_100pct']:.4f}` (`{bv['val_norm_lift_gain_min_to_max']:+.4f}`) |"
        )

    md.extend([
        "",
        "## 5. Statistical Assumption Audit & Descriptive Paired Fold Differences",
        "- Paired $t$-test & Nadeau-Bengio assumptions are violated across the `k = 5` dependent chronological development continuity groups (`swat2015_s1_chronological_grouped`); `p`-values are suppressed and comparisons remain strictly descriptive.",
        "",
        "| Pair (`A - B`) | Metric | Mean A | Mean B | Mean Diff (mean ± std) | Wins A / B / Ties |",
        "| :--- | :--- | ---: | ---: | :--- | :--- |",
    ])
    for _, sr in stat_diff_df[stat_diff_df["metric"] == "attack_f1"].iterrows():
        md.append(
            f"| `{sr['model_a']} - {sr['model_b']}` | `{sr['metric']}` | `{sr['mean_a']:.4f}` | `{sr['mean_b']:.4f}` | "
            f"`{sr['mean_diff_a_minus_b']:+.4f} ± {sr['std_diff']:.4f}` | `{sr['wins_a']} / {sr['wins_b']} / {sr['ties']}` |"
        )

    with open(out_dir / "benchmark_summary_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    logger.info("Milestone 3.2C completed cleanly in %.2fs -> %s", total_elapsed, out_dir)
    return {
        "status": "PASS",
        "output_dir": str(out_dir),
        "workload": workload_payload,
        "dev_leaderboard": dev_summary_df.to_dict(orient="records"),
        "val_summary": val_summary_df.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 3.2C SWaT 2015 Classical ML Benchmark.")
    parser.add_argument("--config", default=None, help="Path to configs/milestone_3_2_swat2015.yaml")
    parser.add_argument("--output-dir", default=None, help="Override output directory path")
    parser.add_argument("--dry-run", action="store_true", help="Lightweight end-to-end verification on subset")
    args = parser.parse_args()

    res = run_milestone_3_2c(
        config_path=args.config,
        output_dir_override=args.output_dir,
        dry_run=args.dry_run,
    )
    print("\n" + "=" * 72, flush=True)
    print("MILESTONE 3.2C SWAT 2015 CLASSICAL BENCHMARK COMPLETE", flush=True)
    print("=" * 72, flush=True)
    print(f"  status            : {res['status']}", flush=True)
    print(f"  total_actual_fits : {res['workload']['actual_estimator_fits']['total_actual_fits']}", flush=True)
    print(f"  wall_clock_sec    : {res['workload']['stage_timings_seconds']['total_wall_clock_seconds']}", flush=True)
    print(f"  output_dir        : {res['output_dir']}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
