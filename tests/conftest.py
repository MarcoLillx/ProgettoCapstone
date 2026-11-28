"""pytest fixtures and synthetic CISS data structures for Milestone 1 unit tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))


@pytest.fixture
def mock_config(tmp_path: Path) -> dict:
    return {
        "raw_data": {
            "base_dir": "dataset/CISS 2020",
            "ciss_subdir": "CISS 2020",
            "file_patterns": ["*.xlsx"],
            "target_patterns": ["Target*.xlsx"],
        },
        "aliases": {
            "attack_id": ["Attack Id", "Attack ID", "attack_id"],
            "attack_name": ["Attack Name", "attack_name"],
            "attack_state": ["Attack State", "Attack Stat"],
            "attack_target": ["Attack Target", "Attack Tar"],
            "attack_type": ["Attack Type", "Attack Typ"],
            "intent": ["Intent", "Attack Int"],
            "attack_mode": ["Attack Mode", "Attack Mod"],
            "attack_outcome": ["Attack Outcome", "Attack Out"],
            "target_selection": ["Target Selection", "Target Sel"],
            "entry_point": ["Entry Point", "Entry Poin"],
            "asd": ["ASD", "Point ASD"],
            "attack_subid": ["Attack Subid", "Attack Sub"],
            "timestamp": ["Timestamp", "timestamp", "Time"],
        },
        "label_columns": {
            "normal_values": ["None", "", "nan", "NaN", "normal", "Normal"],
        },
        "timestamp": {
            "column_aliases": ["Timestamp", "timestamp", "Time"],
            "expected_interval_seconds": 1,
            "episode_gap_threshold_seconds": 60,
            "partition_boundary_gap_seconds": 10,
        },
        "continuity": {
            "boundary_window_seconds": 600,
            "max_gap_seconds": 10,
        },
        "features": {
            "audit_metadata": [
                "Timestamp", "Annotation", "Other Anomalies", "source_file",
                "source_session", "source_file_hash", "original_row_index",
                "sample_id", "attack_episode_id", "normal_block_id", "binary_label",
                "normalized_timestamp", "continuity_group", "partition",
            ],
            "direct_leakage": [
                "Attack Hash", "Attack Name", "Attack State", "Attack Target",
                "Attack Type", "Intent", "Attack Mode", "Attack Outcome",
                "Target Selection", "Entry Point", "ASD", "Attacker",
                "Attack Id", "Attack Subid", "Attack Stat", "Attack Tar",
                "Attack Typ", "Attack Int", "Attack Mod", "Attack Out",
                "Target Sel", "Entry Poin", "Attack Sub", "Point ASD",
            ],
            "potentially_indirect_leakage": [
                "PLC1", "PLC2", "PLC3", "PLC4", "PLC5", "PLC6",
            ],
            "ambiguous_audit_only": ["P1SA1", "Plant"],
        },
        "splitting": {
            "seed": 42,
            "strategy": "session_continuity_group_multi_objective",
            "version": "test_split_v1",
            "targets": {
                "development": {"midpoint": 0.60, "min_fraction": 0.50, "max_fraction": 0.70},
                "attack_validation": {"midpoint": 0.20, "min_fraction": 0.10, "max_fraction": 0.30},
                "final_test": {"midpoint": 0.20, "min_fraction": 0.10, "max_fraction": 0.30},
            },
            "min_attack_rows_per_partition": 2,
            "min_episodes_per_partition": 1,
        },
        "duplicates": {
            "exact_group_policy": "same_partition",
            "auto_delete": False,
        },
        "output": {
            "canonical_dir": str(tmp_path / "canonical"),
            "manifests_dir": str(tmp_path / "manifests"),
            "splits_dir": str(tmp_path / "splits"),
            "canonical_filename": "test_canonical.parquet",
        },
        "validation": {
            "strict": True,
            "strict_numeric": True,
            "strict_labels": True,
        },
    }


@pytest.fixture
def synthetic_ciss_df() -> pd.DataFrame:
    """Create a synthetic DataFrame mimicking multi-session CISS data."""
    # Session 1: Aug4AM (end timestamp: 11:59:59)
    # Session 2: Aug4PM (start timestamp: 12:00:00 -> 1 sec gap, contiguous)
    # Session 3: Aug6AM (start timestamp: next day, gap > threshold)
    data = [
        # Aug4AM - normal rows and exact original duplicate
        {"Timestamp": pd.Timestamp("2020-08-04 11:59:57"), "FIT101": 2.5, "MV101": 1, "Attack Id": "None", "Attack Name": "None", "source_file": "CISS2020_OL.Aug4AM.xlsx", "source_session": "Aug4AM", "source_file_hash": "hash_am", "original_row_index": 0, "sample_id": "sid_am_0", "has_attack_id_column": True, "has_attack_name_column": True},
        {"Timestamp": pd.Timestamp("2020-08-04 11:59:57"), "FIT101": 2.5, "MV101": 1, "Attack Id": "None", "Attack Name": "None", "source_file": "CISS2020_OL.Aug4AM.xlsx", "source_session": "Aug4AM", "source_file_hash": "hash_am", "original_row_index": 1, "sample_id": "sid_am_1", "has_attack_id_column": True, "has_attack_name_column": True},  # exact orig duplicate of row 0
        {"Timestamp": pd.Timestamp("2020-08-04 11:59:59"), "FIT101": 3.0, "MV101": 1, "Attack Id": "None", "Attack Name": "None", "source_file": "CISS2020_OL.Aug4AM.xlsx", "source_session": "Aug4AM", "source_file_hash": "hash_am", "original_row_index": 2, "sample_id": "sid_am_2", "has_attack_id_column": True, "has_attack_name_column": True},
        
        # Aug4PM - starts 1 sec after Aug4AM end (contiguous AM/PM pair)
        {"Timestamp": pd.Timestamp("2020-08-04 12:00:00"), "FIT101": 3.0, "MV101": 1, "Attack Id": "None", "Attack Name": "None", "source_file": "CISS2020_OL.Aug4PM.xlsx", "source_session": "Aug4PM", "source_file_hash": "hash_pm", "original_row_index": 0, "sample_id": "sid_pm_0", "has_attack_id_column": True, "has_attack_name_column": True},  # cross session physical duplicate of am_2
        {"Timestamp": pd.Timestamp("2020-08-04 12:00:01"), "FIT101": 10.0, "MV101": 2, "Attack Id": "1", "Attack Name": "Flooding", "source_file": "CISS2020_OL.Aug4PM.xlsx", "source_session": "Aug4PM", "source_file_hash": "hash_pm", "original_row_index": 1, "sample_id": "sid_pm_1", "has_attack_id_column": True, "has_attack_name_column": True},  # attack row
        {"Timestamp": pd.Timestamp("2020-08-04 12:00:02"), "FIT101": 10.0, "MV101": 2, "Attack Id": "1", "Attack Name": "Flooding", "source_file": "CISS2020_OL.Aug4PM.xlsx", "source_session": "Aug4PM", "source_file_hash": "hash_pm", "original_row_index": 2, "sample_id": "sid_pm_2", "has_attack_id_column": True, "has_attack_name_column": True},  # attack row
        {"Timestamp": pd.Timestamp("2020-08-04 12:00:03"), "FIT101": 4.0, "MV101": 1, "Attack Id": "None", "Attack Name": "None", "source_file": "CISS2020_OL.Aug4PM.xlsx", "source_session": "Aug4PM", "source_file_hash": "hash_pm", "original_row_index": 3, "sample_id": "sid_pm_3", "has_attack_id_column": True, "has_attack_name_column": True},
        
        # Aug6AM - separated by days
        {"Timestamp": pd.Timestamp("2020-08-06 08:00:00"), "FIT101": 5.0, "MV101": 1, "Attack Id": "None", "Attack Name": "None", "source_file": "CISS2020_OL.Aug6AM.xlsx", "source_session": "Aug6AM", "source_file_hash": "hash_6am", "original_row_index": 0, "sample_id": "sid_6am_0", "has_attack_id_column": True, "has_attack_name_column": True},
        {"Timestamp": pd.Timestamp("2020-08-06 08:00:01"), "FIT101": 12.0, "MV101": 2, "Attack Id": "2", "Attack Name": "Spoofing", "source_file": "CISS2020_OL.Aug6AM.xlsx", "source_session": "Aug6AM", "source_file_hash": "hash_6am", "original_row_index": 1, "sample_id": "sid_6am_1", "has_attack_id_column": True, "has_attack_name_column": True},
        {"Timestamp": pd.Timestamp("2020-08-06 08:00:02"), "FIT101": 12.0, "MV101": 2, "Attack Id": "2", "Attack Name": "Spoofing", "source_file": "CISS2020_OL.Aug6AM.xlsx", "source_session": "Aug6AM", "source_file_hash": "hash_6am", "original_row_index": 2, "sample_id": "sid_6am_2", "has_attack_id_column": True, "has_attack_name_column": True},
    ]
    df = pd.DataFrame(data)
    # add binary_label and normalized_timestamp
    df["binary_label"] = [0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
    df["normalized_timestamp"] = df["Timestamp"]
    return df
