"""Tests for ml_extension.models.loader ([C3] [C10]).

Verifies exact two-phase partition loading, strict isolation of final_test,
and feature/sample_id filtering rules.
"""

import pytest
import pandas as pd
from ml_extension.models.loader import load_and_verify_dataset, FinalTestAccessError


def test_final_test_access_raises_exception():
    """Assert requesting 'final_test' in allowed_partitions raises FinalTestAccessError immediately."""
    with pytest.raises(FinalTestAccessError, match="Requesting 'final_test' partition is forbidden"):
        load_and_verify_dataset(allowed_partitions=("development", "final_test"))


def test_phase_1_default_partitions_exclude_attack_validation_and_final_test():
    """Phase 1 default loads ONLY 'development' rows (`model_eligible == True`)."""
    X, y, partition, cg, sample_id = load_and_verify_dataset(allowed_partitions=("development",))
    assert len(X) == 116205
    assert len(sample_id) == 116205
    assert (partition == "development").all()
    assert not (partition == "attack_validation").any()
    assert not (partition == "final_test").any()


def test_phase_2_loads_development_and_attack_validation():
    """Phase 2 loads 'development' and 'attack_validation' rows only (`model_eligible == True`)."""
    X, y, partition, cg, sample_id = load_and_verify_dataset(allowed_partitions=("development", "attack_validation"))
    assert len(X) == 151745
    assert len(sample_id) == 151745
    assert set(partition.unique()) == {"development", "attack_validation"}
    assert not (partition == "final_test").any()


def test_model_eligible_filtering_and_feature_exclusion():
    """Assert returned features exclude audit metadata, leakage fields, PLC1-6, P1SA1, Plant, timestamp_raw."""
    X, y, partition, cg, sample_id = load_and_verify_dataset(allowed_partitions=("development",))
    cols = set(X.columns)
    # Check exclusions
    for forbidden in [
        "timestamp_raw", "Timestamp", "Annotation", "Other Anomalies", "source_file",
        "sample_id", "binary_label", "Attack Id", "Attack Name", "PLC1", "PLC6",
        "P1SA1", "Plant"
    ]:
        assert forbidden not in cols, f"Forbidden feature '{forbidden}' found in X"
    # Check allowed physical features count
    assert len(cols) == 58, f"Expected exactly 58 physical features, got {len(cols)}"
    assert len(sample_id) == len(X)
