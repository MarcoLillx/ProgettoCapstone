"""Real-data integration tests for CISS 2020 Milestone 1.2 invariants and multi-candidate generation."""

import json
import os
import pytest
import pandas as pd
from pathlib import Path
from ml_extension.utils.hashing import compute_canonical_content_hash, compute_split_content_hash
from ml_extension.data.splitting import get_candidate_assignment, detect_cross_partition_exact_original_duplicates

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CANONICAL_PATH = _PROJECT_ROOT / "dataset" / "canonical" / "ciss_raw_canonical.parquet"
_MANIFESTS_DIR = _PROJECT_ROOT / "dataset" / "manifests"
_SPLITS_DIR = _PROJECT_ROOT / "dataset" / "splits"


def test_real_dataset_exact_totals_and_missing_counts():
    """Verify exact dataset totals and all-physical-missing observation counts verified across 13 raw files."""
    assert _CANONICAL_PATH.exists(), f"Canonical dataset missing at {_CANONICAL_PATH}. Real-data tests must fail when artifacts are absent."
    df_can = pd.read_parquet(str(_CANONICAL_PATH))
    assert len(df_can) == 223625, f"Expected exactly 223,625 rows, got {len(df_can)}"
    
    n_attacks = int((df_can["binary_label"] == 1).sum())
    assert n_attacks == 1979, f"Expected exactly 1,979 attacks, got {n_attacks}"

    # Verify canonical table is strictly split-independent
    forbidden_cols = ["partition", "split_strategy", "split_version", "split_seed", "split_hash", "split_content_hash"]
    for col in forbidden_cols:
        assert col not in df_can.columns, f"Forbidden split column {col} found in canonical dataset"

    # Verify all-physical-missing counts
    if "all_physical_missing" in df_can.columns:
        all_missing_rows = int(df_can["all_physical_missing"].sum())
        assert all_missing_rows == 3360, f"Expected exactly 3,360 all-physical-missing rows, got {all_missing_rows}"

        all_missing_attacks = int((df_can["all_physical_missing"] & (df_can["binary_label"] == 1)).sum())
        assert all_missing_attacks == 117, f"Expected exactly 117 all-missing attacks, got {all_missing_attacks}"

        all_missing_normals = all_missing_rows - all_missing_attacks
        assert all_missing_normals == 3243, f"Expected exactly 3,243 all-missing normals, got {all_missing_normals}"


def test_multi_candidate_generation_and_isolation():
    """Verify that all three candidates exist in their isolated directories without root split files."""
    assert _CANONICAL_PATH.exists(), f"Canonical dataset missing at {_CANONICAL_PATH}. Real-data tests must fail when artifacts are absent."
    candidates = ["chronological_grouped_v2", "diversity_balanced_grouped_v2", "hybrid_grouped_v1"]
    
    # Ensure no stale root split files exist
    for root_file in ["canonical_split.csv", "split_summary.csv", "split_config.json"]:
        assert not (_SPLITS_DIR / root_file).exists(), f"Found stale root-level split file: {root_file}"

    df_can = pd.read_parquet(str(_CANONICAL_PATH))
    canonical_hash = compute_canonical_content_hash(df_can)

    for strat_name in candidates:
        strat_dir = _SPLITS_DIR / strat_name
        assert strat_dir.exists(), f"Candidate directory missing: {strat_name}. Run pipeline before running tests."

        # Verify row-level canonical_split.csv
        split_path = strat_dir / "canonical_split.csv"
        assert split_path.exists(), f"canonical_split.csv missing in {strat_name}"
        df_split = pd.read_csv(str(split_path))
        assert len(df_split) == 223625, f"Expected 223,625 rows in {strat_name}/canonical_split.csv, got {len(df_split)}"
        assert "sample_id" in df_split.columns and "partition" in df_split.columns

        # Verify group_assignment.csv
        group_path = strat_dir / "group_assignment.csv"
        assert group_path.exists(), f"group_assignment.csv missing in {strat_name}"
        df_group = pd.read_csv(str(group_path))
        assert len(df_group) == 8, f"Expected 8 continuity groups in {strat_name}/group_assignment.csv, got {len(df_group)}"

        # Verify exact hash matches between config and computed table content
        cfg_path = strat_dir / "split_config.json"
        assert cfg_path.exists(), f"split_config.json missing in {strat_name}"
        with open(cfg_path, encoding="utf-8") as f:
            cfg_data = json.load(f)

        assert cfg_data["canonical_content_hash"] == canonical_hash, f"Canonical content hash mismatch for {strat_name}"
        
        split_content_hash = compute_split_content_hash(df_split)
        assert cfg_data["split_content_hash"] == split_content_hash, f"Split content hash mismatch for {strat_name}"


def test_chronological_v2_exact_totals_and_folds():
    """Verify exact continuity-group totals and five valid development folds for primary deployment split chronological_grouped_v2."""
    assert _CANONICAL_PATH.exists(), f"Canonical dataset missing at {_CANONICAL_PATH}."
    df_can = pd.read_parquet(str(_CANONICAL_PATH))
    
    # Verify exact continuity group counts across all 223,625 rows
    group_counts = df_can["continuity_group"].value_counts().to_dict()
    expected_counts = {
        "CG_2020-07-27": 33608,
        "CG_2020-07-28": 21255,
        "CG_2020-07-29": 14315,
        "CG_2020-07-30": 13377,
        "CG_2020-08-03": 35645,
        "CG_2020-08-04": 35773,
        "CG_2020-08-05": 34047,
        "CG_2020-08-06": 35605,
    }
    for cg, exp_rows in expected_counts.items():
        assert group_counts.get(cg, 0) == exp_rows, f"Continuity group {cg} expected {exp_rows} rows, got {group_counts.get(cg, 0)}"

    # Verify 5 valid development folds in candidate_cv_folds.csv
    cv_folds_path = _SPLITS_DIR / "chronological_grouped_v2" / "candidate_cv_folds.csv"
    assert cv_folds_path.exists(), f"candidate_cv_folds.csv missing for chronological_grouped_v2 at {cv_folds_path}"
    df_folds = pd.read_csv(str(cv_folds_path))
    
    # Check k=5 folds
    df_k5 = df_folds[df_folds["k_folds"] == 5]
    assert len(df_k5) == 5, f"Expected exactly 5 continuity groups assigned across 5 folds when k=5, got {len(df_k5)}"
    assigned_folds = sorted(df_k5["assigned_fold"].unique())
    assert assigned_folds == [1, 2, 3, 4, 5], f"Expected 5 distinct assigned folds [1, 2, 3, 4, 5], got {assigned_folds}"
    assert (df_k5["n_rows"] > 0).all(), "All 5 development folds must be populated with n_rows > 0"


def test_no_exact_original_row_duplicates_cross_partitions():
    """Verify no exact original-row duplicates cross partitions across any candidate strategy."""
    assert _CANONICAL_PATH.exists(), f"Canonical dataset missing at {_CANONICAL_PATH}."
    df_can = pd.read_parquet(str(_CANONICAL_PATH))
    
    candidates = ["chronological_grouped_v2", "diversity_balanced_grouped_v2", "hybrid_grouped_v1"]
    for strat_name in candidates:
        assignment = get_candidate_assignment(df_can, {}, strategy_name=strat_name)
        violations = detect_cross_partition_exact_original_duplicates(df_can, assignment)
        assert len(violations) == 0, f"Strategy {strat_name} has {len(violations)} exact original-row duplicate violations crossing partitions: {violations}"
