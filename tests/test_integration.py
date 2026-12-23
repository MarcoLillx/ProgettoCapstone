"""End-to-end integration and idempotency tests for CISS 2020 Milestone 1 pipeline."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.pipeline import run_pipeline
from ml_extension.utils.hashing import compute_canonical_content_hash, compute_split_content_hash


@pytest.fixture
def mock_pipeline_env(tmp_path, synthetic_ciss_df):
    """Create a temporary environment with synthetic CISS files for end-to-end testing."""
    raw_dir = tmp_path / "raw" / "CISS 2020" / "CISS 2020"
    os.makedirs(str(raw_dir), exist_ok=True)

    # Save two synthetic Excel files
    df1 = synthetic_ciss_df.iloc[:5].copy()
    df2 = synthetic_ciss_df.iloc[5:].copy()

    df1.to_excel(str(raw_dir / "CISS2020_OL_Session1.xlsx"), index=False)
    df2.to_excel(str(raw_dir / "CISS2020_OL_Session2.xlsx"), index=False)

    cfg = {
        "raw_data": {
            "base_dir": str(tmp_path / "raw" / "CISS 2020"),
            "ciss_subdir": "CISS 2020",
            "file_patterns": ["CISS2020_OL*.xlsx"],
            "target_patterns": ["Target*.xlsx"],
        },
        "aliases": {
            "attack_id": ["Attack Id", "Attack ID", "attack_id"],
            "attack_name": ["Attack Name", "attack_name"],
            "timestamp": ["Timestamp", "timestamp", "Time", "time"],
        },
        "label_columns": {"normal_values": ["None", "", "nan", "NaN", "normal", "Normal"]},
        "timestamp": {
            "column_aliases": ["Timestamp", "timestamp", "Time", "time"],
            "expected_interval_seconds": 1,
            "episode_gap_threshold_seconds": 60,
            "partition_boundary_gap_seconds": 10,
            "campaign_gap_threshold_seconds": 3600,
            "campaign_gap_sensitivity_thresholds": [30, 60, 300, 3600],
        },
        "continuity": {"boundary_window_seconds": 600, "max_gap_seconds": 10},
        "features": {
            "audit_metadata": [
                "Timestamp", "source_file", "source_session", "source_file_hash",
                "original_row_index", "sample_id", "attack_positive_run_id", "attack_scenario_id",
                "attack_campaign_id", "attack_episode_id", "normal_block_id", "binary_label",
                "normalized_timestamp", "continuity_group", "partition",
                "n_missing_physical", "missing_physical_fraction", "all_physical_missing", "model_eligible"
            ],
            "direct_leakage": ["Attack Hash", "Attack Name", "Attack State", "Attack Id"],
            "potentially_indirect_leakage": ["PLC1", "PLC2"],
            "ambiguous_audit_only": ["Plant"],
        },
        "splitting": {
            "seed": 42,
            "strategy": "chronological_grouped_v2",
            "version": "proposed_split_v1",
            "candidate_strategies": ["chronological_grouped_v2", "diversity_balanced_grouped_v2", "hybrid_grouped_v1"],
            "recommended_primary_strategy": "chronological_grouped_v2",
            "targets": {
                "development": {"midpoint": 0.45, "min_fraction": 0.40, "max_fraction": 0.55},
                "attack_validation": {"midpoint": 0.25, "min_fraction": 0.15, "max_fraction": 0.30},
                "final_test": {"midpoint": 0.30, "min_fraction": 0.25, "max_fraction": 0.35},
            },
            "min_attack_rows_per_partition": 1,
            "min_episodes_per_partition": 1,
        },
        "duplicates": {"exact_group_policy": "same_partition", "auto_delete": False},
        "output": {
            "canonical_dir": str(tmp_path / "out_canonical"),
            "manifests_dir": str(tmp_path / "out_manifests"),
            "splits_dir": str(tmp_path / "out_splits"),
            "legacy_dir": str(tmp_path / "out_legacy"),
            "canonical_filename": "ciss_raw_canonical.parquet",
        },
        "validation": {"strict": True, "strict_numeric": True, "strict_labels": True},
    }

    config_path = tmp_path / "data.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    return config_path, tmp_path


def test_pipeline_idempotency_and_integration(mock_pipeline_env):
    config_path, tmp_path = mock_pipeline_env

    # Run pipeline first time
    summary_run1 = run_pipeline(str(config_path))
    out_canonical_1 = pd.read_parquet(str(tmp_path / "out_canonical" / "ciss_raw_canonical.parquet"))
    with open(tmp_path / "out_splits" / "chronological_grouped_v2" / "split_config.json", encoding="utf-8") as f:
        config_run1 = json.load(f)

    # Run pipeline second time (or into second run directory)
    summary_run2 = run_pipeline(str(config_path))
    out_canonical_2 = pd.read_parquet(str(tmp_path / "out_canonical" / "ciss_raw_canonical.parquet"))
    with open(tmp_path / "out_splits" / "chronological_grouped_v2" / "split_config.json", encoding="utf-8") as f:
        config_run2 = json.load(f)

    # Verify canonical content hashes and split content hashes match
    assert summary_run1["canonical_content_hash"] == summary_run2["canonical_content_hash"]
    assert summary_run1["canonical_rows"] == summary_run2["canonical_rows"]
    assert summary_run1["n_attacks"] == summary_run2["n_attacks"]
    assert summary_run1["n_normal"] == summary_run2["n_normal"]

    # Verify DataFrame equality across both runs
    assert compute_canonical_content_hash(out_canonical_1) == compute_canonical_content_hash(out_canonical_2)

    # Verify split_config assignment maps equal across both runs while ignoring volatile generated_at / git_commit_hash
    assert config_run1["assignment"] == config_run2["assignment"]
    assert config_run1["strategy"] == config_run2["strategy"]
    assert config_run1["split_content_hash"] == config_run2["split_content_hash"]

    # Verify split_summary matches loaded canonical Parquet
    split_summary_df = pd.read_csv(str(tmp_path / "out_splits" / "chronological_grouped_v2" / "split_summary.csv"))
    assert int(split_summary_df["n_rows"].sum()) == len(out_canonical_1)
    assert int(split_summary_df["n_attacks"].sum()) == int(out_canonical_1["binary_label"].sum())
