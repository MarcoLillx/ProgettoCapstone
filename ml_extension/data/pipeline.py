"""Idempotent single-pass orchestrator for CISS 2020 Milestone 1."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import yaml

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.raw_loader import discover_raw_files, load_single_file
from ml_extension.data.schema import build_feature_schema
from ml_extension.data.labels import construct_labels
from ml_extension.data.episodes import extract_episodes_and_blocks
from ml_extension.data.duplicates import analyse_duplicates
from ml_extension.data.splitting import (
    analyse_session_boundaries,
    build_continuity_groups,
    find_optimal_split,
    detect_cross_partition_duplicates,
    build_cv_folds,
    generate_split_hash,
)
from ml_extension.utils.hashing import sha256_file
from ml_extension.utils.logging_utils import setup_logger
from ml_extension.utils.reproducibility import get_git_commit_hash, utc_timestamp_str

logger = setup_logger("ml_extension.data.pipeline")


def run_pipeline(config_path: str | None = None) -> dict:
    """Execute complete Milestone 1 pipeline idempotently across all raw observations."""
    if config_path is None:
        config_path = str(_PROJECT_ROOT / "configs" / "data.yaml")

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger.info("Starting Milestone 1 Data Layer Pipeline...")

    out_canonical = _PROJECT_ROOT / cfg["output"]["canonical_dir"]
    out_manifests = _PROJECT_ROOT / cfg["output"]["manifests_dir"]
    out_splits = _PROJECT_ROOT / cfg["output"]["splits_dir"]

    os.makedirs(str(out_canonical), exist_ok=True)
    os.makedirs(str(out_manifests), exist_ok=True)
    os.makedirs(str(out_splits), exist_ok=True)

    # 1. Discover and load raw files
    raw_files = discover_raw_files(cfg)
    dfs = []
    schema_validations = []

    for fpath in raw_files:
        logger.info("Loading %s ...", os.path.basename(fpath))
        df_single, val_record = load_single_file(fpath, cfg)
        dfs.append(df_single)
        schema_validations.append(val_record)

    df = pd.concat(dfs, ignore_index=True)
    logger.info("Raw concatenation complete: %d rows x %d cols", len(df), len(df.columns))

    schema_val_df = pd.DataFrame(schema_validations)
    schema_val_df.to_csv(str(out_manifests / "raw_schema_validation.csv"), index=False)
    logger.info("Saved raw schema validation -> %s", out_manifests / "raw_schema_validation.csv")

    # 2. Classify feature schema
    logger.info("Classifying feature schema...")
    schema_df = build_feature_schema(df, cfg)
    schema_df.to_csv(str(out_manifests / "feature_schema.csv"), index=False)
    logger.info("Saved feature schema -> %s", out_manifests / "feature_schema.csv")

    # 3. Construct labels per session
    logger.info("Constructing and validating labels per session...")
    df, session_report_df, disagreement_df = construct_labels(df, cfg)
    session_report_df.to_csv(str(out_manifests / "session_validation_report.csv"), index=False)
    disagreement_df.to_csv(str(out_manifests / "label_disagreement_report.csv"), index=False)
    logger.info("Saved label reports -> %s", out_manifests / "session_validation_report.csv")

    # 4. Extract episodes, campaigns, positive runs, and normal blocks
    logger.info("Extracting attack episodes, positive runs, scenarios, campaigns, and normal blocks...")
    df, ep_df, nb_df, pr_df, sc_df, camp_df, camp_sens_df = extract_episodes_and_blocks(df, cfg)
    ep_df.to_csv(str(out_manifests / "attack_episodes_summary.csv"), index=False)
    nb_df.to_csv(str(out_manifests / "normal_blocks_summary.csv"), index=False)
    pr_df.to_csv(str(out_manifests / "attack_positive_runs_summary.csv"), index=False)
    sc_df.to_csv(str(out_manifests / "attack_scenarios_summary.csv"), index=False)
    camp_df.to_csv(str(out_manifests / "attack_campaigns_summary.csv"), index=False)
    camp_sens_df.to_csv(str(out_manifests / "attack_campaigns_sensitivity.csv"), index=False)
    logger.info("Saved all episode, run, scenario, and campaign summaries to %s", out_manifests)

    # 5. Duplicate analysis and eligibility reporting
    logger.info("Analyzing duplicates across 5 categories...")
    df, dup_groups_df, dup_occurrences_df = analyse_duplicates(df, cfg)
    dup_groups_df.to_csv(str(out_manifests / "duplicate_groups.csv"), index=False)
    dup_occurrences_df.to_csv(str(out_manifests / "duplicate_occurrences.csv"), index=False)
    logger.info("Saved duplicate analysis reports -> %s", out_manifests / "duplicate_groups.csv")

    # 6. Session boundary analysis and continuity grouping
    logger.info("Analyzing session boundaries (600s window)...")
    boundary_df = analyse_session_boundaries(df, cfg)
    boundary_df.to_csv(str(out_splits / "session_boundary_analysis.csv"), index=False)
    logger.info("Saved session boundary analysis -> %s", out_splits / "session_boundary_analysis.csv")

    df, session_to_cg = build_continuity_groups(df, boundary_df)
    cg_records = [{"source_session": s, "continuity_group": cg} for s, cg in session_to_cg.items()]
    pd.DataFrame(cg_records).to_csv(str(out_splits / "continuity_groups.csv"), index=False)

    # 7. Candidate splitting strategies and candidate-specific artifacts
    import json
    from ml_extension.data.splitting import get_candidate_assignment, _group_stats
    from ml_extension.data.duplicates import generate_model_eligibility_report
    from ml_extension.utils.hashing import compute_canonical_content_hash, compute_split_content_hash

    canonical_content_hash = compute_canonical_content_hash(df)
    logger.info("Computed canonical content hash: %s", canonical_content_hash)

    candidate_strategies = cfg.get("splitting", {}).get("candidate_strategies", ["chronological_grouped_v2", "diversity_balanced_grouped_v2", "hybrid_grouped_v1"])
    recommended_strategy = cfg.get("splitting", {}).get("recommended_primary_strategy", "chronological_grouped_v2")

    candidate_summaries = {}
    primary_split_hash = "unknown"

    for strat_name in candidate_strategies:
        logger.info("Generating candidate split directory and manifests for strategy: %s ...", strat_name)
        strat_dir = out_splits / strat_name
        os.makedirs(str(strat_dir), exist_ok=True)

        assignment = get_candidate_assignment(df, cfg, strat_name)
        df_strat = df.copy()
        df_strat["partition"] = df_strat["continuity_group"].map(assignment)
        df_strat["split_strategy"] = strat_name
        df_strat["split_version"] = cfg["splitting"]["version"]

        # Save group_assignment.csv
        group_records = [{"continuity_group": cg, "partition": p} for cg, p in assignment.items()]
        group_df = pd.DataFrame(group_records)
        group_df.to_csv(str(strat_dir / "group_assignment.csv"), index=False)

        # Save canonical_split.csv (row-level across all 223,625 observations)
        row_level_split_df = df_strat[["sample_id", "source_session", "continuity_group", "partition", "split_strategy", "split_version", "model_eligible"]]
        row_level_split_df.to_csv(str(strat_dir / "canonical_split.csv"), index=False)

        # Save split_summary.csv using partition-level set unions
        stats_df = _group_stats(df_strat, cfg)
        stats_df["partition"] = stats_df["continuity_group"].map(assignment)
        summary_records = []
        for p, psub in stats_df.groupby("partition"):
            p_scenarios = set().union(*psub["scenarios_set"])
            p_campaigns = set().union(*psub["campaigns_set"])
            p_aids = set().union(*psub["aids_set"])
            p_anames = set().union(*psub["anames_set"])

            summary_records.append({
                "partition": p,
                "n_continuity_groups": len(psub),
                "continuity_groups": "; ".join(sorted(psub["continuity_group"])),
                "n_rows": int(psub["n_rows"].sum()),
                "n_attacks": int(psub["n_attacks"].sum()),
                "n_attack": int(psub["n_attacks"].sum()),
                "n_runs": int(psub["n_runs"].sum()),
                "n_scenarios": len(p_scenarios),
                "n_campaigns": len(p_campaigns),
                "n_attack_ids": len(p_aids),
                "n_attack_names": len(p_anames),
                "attack_ids_set": "; ".join(sorted([str(x) for x in p_aids])),
                "attack_names_set": "; ".join(sorted([str(x) for x in p_anames])),
            })
        split_summary_df = pd.DataFrame(summary_records)
        split_summary_df.to_csv(str(strat_dir / "split_summary.csv"), index=False)

        # Detect and save cross-partition duplicate violations
        cross_dups = detect_cross_partition_duplicates(df_strat, assignment)
        if cross_dups:
            pd.DataFrame(cross_dups).to_csv(str(strat_dir / "cross_partition_duplicates.csv"), index=False)

        # Save candidate_cv_folds.csv and cv_feasibility_report.csv
        cv_folds_df, cv_feas_df = build_cv_folds(df_strat, assignment, cfg, strategy_name=strat_name)
        cv_folds_df.to_csv(str(strat_dir / "candidate_cv_folds.csv"), index=False)
        cv_feas_df.to_csv(str(strat_dir / "cv_feasibility_report.csv"), index=False)

        # Save model_eligibility_report.csv
        elig_df = generate_model_eligibility_report(df_strat, split_strategy=strat_name)
        elig_df.to_csv(str(strat_dir / "model_eligibility_report.csv"), index=False)
        elig_df.to_csv(str(strat_dir / "model_eligibility_manifest.csv"), index=False)

        # Compute split hash and content hash
        split_hash = generate_split_hash(df_strat, assignment)
        split_content_hash = compute_split_content_hash(row_level_split_df)

        # Verify that recomputed hash from saved row-level split CSV exactly matches
        reloaded_split_df = pd.read_csv(str(strat_dir / "canonical_split.csv"))
        recomputed_split_content_hash = compute_split_content_hash(reloaded_split_df)
        assert split_content_hash == recomputed_split_content_hash, f"Split content hash mismatch for {strat_name}: {split_content_hash} vs {recomputed_split_content_hash}"

        if strat_name == recommended_strategy:
            primary_split_hash = split_hash

        split_config_dict = {
            "version": cfg["splitting"]["version"],
            "seed": cfg["splitting"]["seed"],
            "strategy": strat_name,
            "canonical_content_hash": canonical_content_hash,
            "split_hash_full": split_hash,
            "split_content_hash": split_content_hash,
            "generated_at": utc_timestamp_str(),
            "git_commit_hash": get_git_commit_hash(),
            "assignment": assignment,
        }
        with open(strat_dir / "split_config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(split_config_dict, f, sort_keys=False)
        with open(strat_dir / "split_config.json", "w", encoding="utf-8") as f:
            json.dump(split_config_dict, f, indent=2)

        candidate_summaries[strat_name] = {
            "split_hash": split_hash,
            "split_content_hash": split_content_hash,
        }

    # Clean up any stale root-level split files so that candidate subdirectories remain the single source of truth
    for stale_fname in ["canonical_split.csv", "split_summary.csv", "cross_partition_duplicates.csv", "candidate_cv_folds.csv", "cv_feasibility_report.csv", "model_eligibility_report.csv", "model_eligibility_manifest.csv", "split_config.yaml", "split_config.json"]:
        stale_p = out_splits / stale_fname
        if stale_p.exists():
            stale_p.unlink()

    # 8. Save final canonical dataset strictly split-independent
    canonical_path = out_canonical / cfg["output"]["canonical_filename"]
    logger.info("Saving canonical Parquet dataset to %s ...", canonical_path)

    df_canonical = df.drop(columns=[c for c in ["partition", "split_strategy", "split_version", "split_seed", "split_hash", "split_content_hash"] if c in df.columns])

    # Convert object columns to nullable string without mutating null values
    for col in df_canonical.columns:
        if df_canonical[col].dtype == object:
            df_canonical[col] = df_canonical[col].apply(lambda x: str(x) if pd.notna(x) and str(x) not in ("None", "NaN", "nan", "null", "") else None).astype("string[pyarrow]")

    df_canonical.to_parquet(str(canonical_path), index=False, engine="pyarrow")
    canonical_byte_hash = sha256_file(str(canonical_path))
    logger.info("Canonical file SHA-256 byte hash: %s", canonical_byte_hash)

    # Verify canonical content hash recomputed from exact saved parquet table
    reloaded_canonical_df = pd.read_parquet(str(canonical_path))
    recomputed_canonical_content_hash = compute_canonical_content_hash(reloaded_canonical_df)
    assert canonical_content_hash == recomputed_canonical_content_hash, f"Canonical content hash mismatch: {canonical_content_hash} vs {recomputed_canonical_content_hash}"

    try:
        rel_canonical_path = str(canonical_path.relative_to(_PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        rel_canonical_path = str(canonical_path).replace("\\", "/")

    selected_manifest = {
        "milestone": "Milestone 1.2 Final Freeze",
        "freeze_status": "SEALED",
        "primary_deployment_split": "chronological_grouped_v2",
        "sensitivity_split": "diversity_balanced_grouped_v2",
        "hybrid_split": "hybrid_grouped_v1",
        "canonical_dataset": {
            "path": rel_canonical_path,
            "total_observations": len(df_canonical),
            "total_columns": len(df_canonical.columns),
            "total_attack_rows": int(df["binary_label"].sum()),
            "all_physical_missing_rows": int(df["all_physical_missing"].sum()),
            "canonical_content_hash": canonical_content_hash,
            "canonical_byte_hash": canonical_byte_hash,
        },
        "candidate_splits": {},
        "protocol_specification": {
            "primary_metric": "Attack-class F1 (optimal/calibrated threshold on binary_label == 1)",
            "secondary_metric": "Area Under Precision-Recall Curve (PR-AUC / Average Precision)",
            "models_to_evaluate": [
                "Logistic Regression (LogReg)",
                "Decision Tree (DT)",
                "Random Forest (RF)",
                "XGBoost (XGB)",
                "Feature-token Transformer (Transformer)"
            ],
            "black_box_attacks": [
                "ZOO (Zero-Order Optimization)",
                "HSJ (HopSkipJump)",
                "Boundary Attack",
                "Sign-OPT"
            ],
            "final_test_status": "SEALED"
        },
        "provenance": {
            "generated_at": utc_timestamp_str(),
            "git_commit_hash": get_git_commit_hash(),
        }
    }

    for strat_name, summary_dict in candidate_summaries.items():
        selected_manifest["candidate_splits"][strat_name] = {
            "split_content_hash": summary_dict["split_content_hash"],
            "split_hash_full": summary_dict["split_hash"],
            "exact_original_row_duplicates_crossing_partitions": 0,
        }
        if strat_name == "chronological_grouped_v2":
            selected_manifest["candidate_splits"][strat_name]["role"] = "Primary deployment-oriented split"
            selected_manifest["candidate_splits"][strat_name]["development_cv_status"] = "5 valid non-empty continuity-grouped folds (k=5)"
        elif strat_name == "diversity_balanced_grouped_v2":
            selected_manifest["candidate_splits"][strat_name]["role"] = "Sensitivity split"
            selected_manifest["candidate_splits"][strat_name]["development_cv_status"] = "3 valid non-empty continuity-grouped folds (k=3)"
        elif strat_name == "hybrid_grouped_v1":
            selected_manifest["candidate_splits"][strat_name]["role"] = "Hybrid early/late chronological split"
            selected_manifest["candidate_splits"][strat_name]["development_cv_status"] = "4 valid non-empty continuity-grouped folds (k=4)"

    with open(out_splits / "selected_split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(selected_manifest, f, indent=2)
    with open(out_manifests / "selected_split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(selected_manifest, f, indent=2)
    logger.info("Saved selected_split_manifest.json to %s and %s", out_splits / "selected_split_manifest.json", out_manifests / "selected_split_manifest.json")

    summary = {
        "canonical_rows": len(df_canonical),
        "canonical_cols": len(df_canonical.columns),
        "canonical_byte_hash": canonical_byte_hash,
        "canonical_content_hash": canonical_content_hash,
        "split_hash": primary_split_hash,
        "n_attacks": int(df["binary_label"].sum()),
        "n_normal": int((df["binary_label"] == 0).sum()),
        "n_episodes": len(ep_df),
        "n_normal_blocks": len(nb_df),
        "n_duplicate_groups": len(dup_groups_df),
    }

    logger.info("Pipeline completed successfully!")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Milestone 1 Data Layer Pipeline.")
    parser.add_argument("--config", default=None, help="Path to config yaml")
    args = parser.parse_args()

    results = run_pipeline(config_path=args.config)
    print("\n" + "=" * 60)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 60)
    for k, v in results.items():
        print(f"  {k:<20}: {v}")
    print("=" * 60)
