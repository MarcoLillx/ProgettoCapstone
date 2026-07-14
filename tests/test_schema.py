"""Tests for schema and alias resolution modules."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.schema import classify_column, build_feature_schema
from ml_extension.utils.aliases import resolve_alias_map, find_column_for_key


def test_classify_column_mutability_strings(mock_config):
    sem_type, excl, allowed, mut = classify_column("FIT101", mock_config)
    assert sem_type == "physical_continuous"
    assert allowed is True
    assert mut == "spoofable"

    sem_type, excl, allowed, mut = classify_column("MV101", mock_config)
    assert sem_type == "discrete_actuator"
    assert allowed is True
    assert mut == "controllable"

    sem_type, excl, allowed, mut = classify_column("Attack Id", mock_config)
    assert sem_type == "direct_leakage"
    assert allowed is False
    assert mut == "immutable"

    sem_type, excl, allowed, mut = classify_column("PLC1", mock_config)
    assert sem_type == "potentially_indirect_leakage"
    assert allowed is False
    assert mut == "unknown"


def test_resolve_alias_map_variations(mock_config):
    df = pd.DataFrame({
        "Attack Stat": [1, 2],
        "Attack Tar": ["a", "b"],
        "Time": ["2020-01-01", "2020-01-02"],
    })
    mapping = resolve_alias_map(df, mock_config)
    assert mapping.get("attack_state") == "Attack Stat"
    assert mapping.get("attack_target") == "Attack Tar"
    assert mapping.get("timestamp") == "Time"


def test_build_feature_schema(mock_config):
    df = pd.DataFrame({
        "FIT101": [1.0, 2.0, 3.0],
        "MV101": [1, 1, 2],
        "Attack Name": ["None", "Flooding", "None"],
        "PLC1": [100, 100, 100],
        "source_session": ["s1", "s1", "s1"],
    })
    schema_df = build_feature_schema(df, mock_config)
    allowed_cols = set(schema_df.loc[schema_df["allowed_as_model_feature"], "feature_name"])
    assert allowed_cols == {"FIT101", "MV101"}
    assert "Attack Name" not in allowed_cols
    assert "PLC1" not in allowed_cols


def test_schema_unknown_column_excluded(mock_config):
    """Verify that an unknown column introduced into data is classified as unsupported and excluded by default [Item 3]."""
    sem_type, excl, allowed, mut = classify_column("unknown_col_123", mock_config)
    assert sem_type == "unsupported"
    assert allowed is False
    assert mut == "unknown"

    df = pd.DataFrame({
        "FIT101": [1.0, 2.0],
        "unknown_col_123": [999.0, 888.0],
    })
    schema_df = build_feature_schema(df, mock_config)
    allowed_cols = set(schema_df.loc[schema_df["allowed_as_model_feature"], "feature_name"])
    assert "unknown_col_123" not in allowed_cols
    assert "FIT101" in allowed_cols
