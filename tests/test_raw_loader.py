"""Tests for raw_loader module."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.raw_loader import (
    discover_raw_files,
    load_single_file,
    validate_raw_file_schema,
)
from ml_extension.utils.hashing import deterministic_sample_id


def test_discover_raw_files_missing_dir(mock_config):
    mock_config["raw_data"]["base_dir"] = "nonexistent_directory"
    with pytest.raises(FileNotFoundError):
        discover_raw_files(mock_config)


def test_deterministic_sample_id():
    id1 = deterministic_sample_id("hash123", 42, "2020-08-04 12:00:00")
    id2 = deterministic_sample_id("hash123", 42, "2020-08-04 12:00:00")
    id3 = deterministic_sample_id("hash123", 43, "2020-08-04 12:00:00")
    assert id1 == id2
    assert id1 != id3
    assert len(id1) == 16


def test_validate_raw_file_schema(mock_config):
    df = pd.DataFrame({
        "Timestamp": ["2020-08-04 12:00:00", "2020-08-04 12:00:01"],
        "FIT101": [1.5, 2.0],
        "Attack Id": ["None", "1"],
        "Attack Name": ["None", "Flooding"],
    })
    record = validate_raw_file_schema(df, "test.xlsx", "test_session", mock_config)
    assert record["validation_status"] == "PASS"
    assert record["original_column_count"] == 4
    assert record["missing_expected_columns"] == "None"


def test_validate_raw_file_schema_missing_ts(mock_config):
    df = pd.DataFrame({
        "FIT101": [1.5, 2.0],
        "Attack Id": ["None", "1"],
    })
    record = validate_raw_file_schema(df, "test.xlsx", "test_session", mock_config)
    assert record["validation_status"] == "FAIL"
    assert "timestamp" in record["missing_expected_columns"].lower()
