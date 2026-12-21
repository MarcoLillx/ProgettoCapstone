"""CLI entrypoint for Milestone 3: Classical ML & Transformer Study.

Orchestrates strictly within `development` (and one-shot frozen `attack_validation`):
1. Leakage-safe grouped-CV Grid Search across all 5 architectures (17 configs/feature set)
2. Tuned Phase 1 (nested cross-fitted on `development`) & Phase 2 (independent frozen
   `attack_validation`) with fair Transformer grouped-ES + full-training refit
3. Single-pass mandatory 7-check Diagnostics verification (non-dry-run; raises on failure)
4. Grouped-CV Learning Curve analysis across 3 fractions (`[0.25, 0.5, 1.0]`) with
   shared fold preprocessing and bias-variance diagnosis
5. Statistical assumption audit + descriptive paired differences on `chronological_grouped_v2`
   (suppressing invalid p-values). Optional secondary `legacy_random_split` repeated
   Nadeau-Bengio + Holm-Bonferroni comparison is disabled by default (`--include-legacy-stats`).

Never accesses `final_test` and never alters Milestone 1–2 artifacts.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ml_extension.models.diagnostics import run_diagnostics_pipeline
from ml_extension.models.evaluation import evaluate_candidate_phase_1, evaluate_candidate_phase_2
from ml_extension.models.grid_search import run_grid_search
from ml_extension.models.learning_curves import compute_learning_curves
from ml_extension.models.loader import get_development_folds, load_and_verify_dataset
from ml_extension.models.persistence import save_milestone_2_artifacts
from ml_extension.models.statistical_analysis import (
    run_chronological_statistical_report,
    run_legacy_repeated_statistical_comparison,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ml_extension.models.milestone3_pipeline")

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent


def _build_candidate_model_cfg(
    base_cfg: dict[str, Any],
    feature_config: str,
    classifier_name: str,
    best_params_by_fc: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Return a deep copy of model_cfg with tuned params applied for (fc, classifier)."""
    cfg_copy = copy.deepcopy(base_cfg)
    tuned = best_params_by_fc.get(feature_config, {}).get(classifier_name)
    if tuned:
        cfg_copy.setdefault("classifiers", {})[classifier_name] = dict(tuned)
    return cfg_copy


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 3: Tuned 5-Model Study, Learning Curves & Statistical Analysis")
    parser.add_argument("--dry-run", action="store_true",
                        help="Fast synthetic-subset dry run across all primary pipeline stages")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Custom output directory path")
    parser.add_argument("--include-legacy-stats", action="store_true",
                        help="Also run optional secondary repeated legacy random-split statistical tests")
    args = parser.parse_args()

    with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(_PROJECT_ROOT / "configs" / "milestone_3.yaml", encoding="utf-8") as f:
        m3_cfg = yaml.safe_load(f)

    manifest_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / "selected_split_manifest.json"
    with open(manifest_path, encoding="utf-8") as f:
        manifest_hashes = json.load(f)

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "dryrun_" if args.dry_run else "run_"
        out_dir = _PROJECT_ROOT / m3_cfg["output"]["base_dir"] / f"{prefix}{ts_str}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Milestone 3 output directory: %s", out_dir)

    refit_transformer = bool(m3_cfg.get("refit_transformer_on_full_train", True))

    # ── Load development partition strictly (Phase 1) ──
    p1_partitions = m3_cfg.get("allowed_partitions", {}).get("phase_1", ["development"])
    X_dev, y_dev, _, cg_dev, sample_id_dev = load_and_verify_dataset(
        data_cfg, m3_cfg, strategy=m3_cfg["strategy"], allowed_partitions=p1_partitions
    )
    fold_map = get_development_folds(
        data_cfg, strategy=m3_cfg["strategy"], k=m3_cfg.get("cv", {}).get("requested_k", "auto")
    )

    if args.dry_run:
        logger.info("Dry run: subsampling development rows per (cg, y) and trimming grids/epochs")
        df_idx = pd.DataFrame({"idx": range(len(X_dev)), "cg": cg_dev, "y": y_dev})
        keep_idx = df_idx.groupby(["cg", "y"])["idx"].head(80).to_list()
        X_dev = X_dev.iloc[keep_idx].reset_index(drop=True)
        y_dev = y_dev.iloc[keep_idx].reset_index(drop=True)
        cg_dev = cg_dev.iloc[keep_idx].reset_index(drop=True)
        sample_id_dev = sample_id_dev.iloc[keep_idx].reset_index(drop=True)

        m3_cfg = copy.deepcopy(m3_cfg)
        m3_cfg["feature_configs"] = ["full_physical"]
        m3_cfg["classifiers"]["FeatureTokenTransformer"]["max_epochs"] = 2
        m3_cfg["classifiers"]["FeatureTokenTransformer"]["patience"] = 1
        m3_cfg["grid_search"]["param_grids"] = {
            "LogReg": {"C": [0.1, 1.0]},
            "DT": {"max_depth": [5]},
            "RF": {"n_estimators": [10], "max_depth": [5]},
            "XGB": {"n_estimators": [10], "max_depth": [3]},
            "FeatureTokenTransformer": {"d_model": [16], "dropout": [0.1]},
        }
        m3_cfg["learning_curves"]["fractions"] = [0.25, 0.5, 1.0]
        m3_cfg["learning_curves"]["transformer_max_epochs"] = 2
        m3_cfg["learning_curves"]["transformer_patience"] = 1
        m3_cfg["statistical_analysis"]["legacy_n_repeats"] = 3

    # ── 1. Grouped-CV Grid Search ──
    logger.info("══ Stage 1/4: Grouped-CV Grid Search (development only) ══")
    gs_out = run_grid_search(
        model_cfg=m3_cfg,
        X_dev=X_dev,
        y_dev=y_dev,
        cg_dev=cg_dev,
        fold_map=fold_map,
        output_dir=out_dir,
    )
    best_params_by_fc = gs_out["best_params"]

    # ── 2. Tuned Phase 1 & Phase 2 Evaluation ──
    logger.info("══ Stage 2/4: Tuned Phase 1 (development) & Phase 2 (independent attack_validation) ══")
    feature_configs = list(m3_cfg.get("feature_configs", ["full_physical", "refined_physical"]))
    active_classifiers = list(m3_cfg.get("active_classifiers", ["LogReg", "DT", "RF", "XGB"]))
    if m3_cfg.get("enable_transformer", False) and "FeatureTokenTransformer" not in active_classifiers:
        active_classifiers.append("FeatureTokenTransformer")

    phase_1_results = []
    for fc in feature_configs:
        for cn in active_classifiers:
            cand_cfg = _build_candidate_model_cfg(m3_cfg, fc, cn, best_params_by_fc)
            res1 = evaluate_candidate_phase_1(
                data_cfg, cand_cfg, fc, cn, X_dev, y_dev, cg_dev, sample_id_dev, fold_map,
                refit_transformer_on_full_train=refit_transformer,
            )
            phase_1_results.append(res1)

    p2_partitions = m3_cfg.get("allowed_partitions", {}).get("phase_2", ["development", "attack_validation"])
    X_both, y_both, partition_both, cg_both, sample_id_both = load_and_verify_dataset(
        data_cfg, m3_cfg, strategy=m3_cfg["strategy"], allowed_partitions=p2_partitions
    )
    mask_dev_p2 = partition_both == "development"
    mask_val_p2 = partition_both == "attack_validation"

    X_dev_p2 = X_both[mask_dev_p2].reset_index(drop=True)
    y_dev_p2 = y_both[mask_dev_p2].reset_index(drop=True)
    cg_dev_p2 = cg_both[mask_dev_p2].reset_index(drop=True)
    X_val_p2 = X_both[mask_val_p2].reset_index(drop=True)
    y_val_p2 = y_both[mask_val_p2].reset_index(drop=True)
    sample_id_val_p2 = sample_id_both[mask_val_p2].reset_index(drop=True)
    cg_val_p2 = cg_both[mask_val_p2].reset_index(drop=True)

    if args.dry_run:
        df_p2_dev = pd.DataFrame({"idx": range(len(X_dev_p2)), "cg": cg_dev_p2, "y": y_dev_p2})
        keep_dev_p2 = df_p2_dev.groupby(["cg", "y"])["idx"].head(80).to_list()
        X_dev_p2 = X_dev_p2.iloc[keep_dev_p2].reset_index(drop=True)
        y_dev_p2 = y_dev_p2.iloc[keep_dev_p2].reset_index(drop=True)
        cg_dev_p2 = cg_dev_p2.iloc[keep_dev_p2].reset_index(drop=True)

        df_p2_val = pd.DataFrame({"idx": range(len(X_val_p2)), "cg": cg_val_p2, "y": y_val_p2})
        keep_val_p2 = df_p2_val.groupby(["cg", "y"])["idx"].head(80).to_list()
        X_val_p2 = X_val_p2.iloc[keep_val_p2].reset_index(drop=True)
        y_val_p2 = y_val_p2.iloc[keep_val_p2].reset_index(drop=True)
        sample_id_val_p2 = sample_id_val_p2.iloc[keep_val_p2].reset_index(drop=True)
        cg_val_p2 = cg_val_p2.iloc[keep_val_p2].reset_index(drop=True)

    phase_2_results = []
    for r1 in phase_1_results:
        fc = r1["feature_config"]
        cn = r1["classifier_name"]
        cand_cfg = _build_candidate_model_cfg(m3_cfg, fc, cn, best_params_by_fc)
        res2 = evaluate_candidate_phase_2(
            data_cfg, cand_cfg, fc, cn, r1["tau_deploy"],
            X_dev_p2, y_dev_p2, X_val_p2, y_val_p2, sample_id_val_p2, cg_val_p2,
            continuity_group_dev=cg_dev_p2,
            refit_transformer_on_full_train=refit_transformer,
        )
        phase_2_results.append(res2)

    # Pass run_diagnostics=False to avoid running diagnostics twice; invoke explicitly below.
    save_milestone_2_artifacts(
        output_dir=out_dir,
        data_cfg=data_cfg,
        model_cfg=m3_cfg,
        phase_1_results=phase_1_results,
        phase_2_results=phase_2_results,
        manifest_hashes=manifest_hashes,
        run_diagnostics=False,
    )
    # Tag run_config.json clearly as Milestone 3 with fairness and tuning-scope notes
    rc_path = out_dir / "run_config.json"
    if rc_path.exists():
        with open(rc_path, encoding="utf-8") as f:
            rc = json.load(f)
        rc["milestone"] = 3
        rc["best_hyperparameters"] = best_params_by_fc
        rc["evaluation_fairness_note"] = (
            "Fair comparison enabled: FeatureTokenTransformer selects best_epoch_ via grouped early stopping "
            "strictly inside each training partition and refits on 100% of training rows and features, matching "
            "classical models exactly."
            if refit_transformer
            else rc.get("evaluation_fairness_note", "")
        )
        rc["tuning_vs_evaluation_note"] = (
            "Hyperparameters were tuned on the 5 development grouped CV folds (non-nested). "
            "Development CV metrics carry hyperparameter selection optimism; independent generalization "
            "is measured one-shot on frozen attack_validation, while final_test remains sealed."
        )
        with open(rc_path, "w", encoding="utf-8") as f:
            json.dump(rc, f, indent=2)

    if not args.dry_run:
        logger.info("Running single-pass 7 mandatory sanity checks on Milestone 3 outputs...")
        run_diagnostics_pipeline(out_dir)

    # ── 3. Learning Curves ──
    logger.info("══ Stage 3/4: Grouped-CV Learning Curve Analysis ══")
    compute_learning_curves(
        model_cfg=m3_cfg,
        X_dev=X_dev,
        y_dev=y_dev,
        cg_dev=cg_dev,
        fold_map=fold_map,
        best_params_by_fc=best_params_by_fc,
        output_dir=out_dir,
    )

    # ── 4. Statistical Assumption Audit & Paired Differences (chronological_grouped_v2) ──
    logger.info("══ Stage 4/4: Statistical Assumption Audit (chronological_grouped_v2) ══")
    run_chronological_statistical_report(
        phase_1_results, output_dir=out_dir, phase_2_results=phase_2_results
    )

    # ── Optional Secondary Repeated Stratified Legacy Comparison (off by default) ──
    run_leg = bool(m3_cfg.get("statistical_analysis", {}).get("run_legacy_repeated_comparison", False))
    if run_leg or args.include_legacy_stats:
        logger.info("══ Optional Secondary Track: Repeated Legacy Stratified Comparison (Policy A) ══")
        n_rep = int(m3_cfg.get("statistical_analysis", {}).get("legacy_n_repeats", 10))
        norm_cap = int(m3_cfg.get("statistical_analysis", {}).get("legacy_normal_cap", 30000))
        run_legacy_repeated_statistical_comparison(
            data_cfg=data_cfg,
            model_cfg=m3_cfg,
            project_root=_PROJECT_ROOT,
            best_params_by_fc=best_params_by_fc,
            output_dir=out_dir,
            n_repeats=n_rep,
            normal_cap=norm_cap,
            dry_run=args.dry_run,
        )

    logger.info("Milestone 3 Pipeline completed successfully -> %s", out_dir)


if __name__ == "__main__":
    main()
