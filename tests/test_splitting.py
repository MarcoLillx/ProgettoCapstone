"""Tests for session boundary analysis, continuity grouping, multi-objective splitting, CV feasibility, and split hashing."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.splitting import (
    analyse_session_boundaries,
    build_continuity_groups,
    find_optimal_split,
    detect_cross_partition_duplicates,
    build_cv_folds,
    generate_split_hash,
)
from ml_extension.data.duplicates import analyse_duplicates
from ml_extension.data.episodes import extract_episodes_and_blocks


def test_analyse_session_boundaries_600s_window(synthetic_ciss_df, mock_config):
    df, _, _ = analyse_duplicates(synthetic_ciss_df, mock_config)
    report = analyse_session_boundaries(df, mock_config)
    assert len(report) == 2  # Aug4AM->Aug4PM, Aug4PM->Aug6AM

    # Aug4AM -> Aug4PM has gap_seconds = 1 <= 10 (or boundary physical dup), so is_contiguous == True
    assert bool(report.iloc[0]["is_contiguous"]) is True
    assert bool(report.iloc[1]["is_contiguous"]) is False


def test_build_continuity_groups(synthetic_ciss_df, mock_config):
    df, _, _ = analyse_duplicates(synthetic_ciss_df, mock_config)
    report = analyse_session_boundaries(df, mock_config)
    df_grouped, mapping = build_continuity_groups(df, report)

    # Aug4AM and Aug4PM should belong to the same continuity group
    assert mapping["Aug4AM"] == mapping["Aug4PM"]
    assert mapping["Aug4AM"] != mapping["Aug6AM"]


def test_find_optimal_split_and_cv_folds(synthetic_ciss_df, mock_config):
    df, _, _ = analyse_duplicates(synthetic_ciss_df, mock_config)
    df, *_ = extract_episodes_and_blocks(df, mock_config)
    report = analyse_session_boundaries(df, mock_config)
    df, _ = build_continuity_groups(df, report)

    assignment = find_optimal_split(df, mock_config)
    assert set(assignment.values()) <= {"development", "attack_validation", "final_test"}

    # Test cross partition duplicates check
    violations = detect_cross_partition_duplicates(df, assignment)
    assert isinstance(violations, list)

    # Test candidate CV folds
    cv_folds, cv_feas = build_cv_folds(df, assignment, mock_config)
    assert isinstance(cv_folds, pd.DataFrame)
    assert isinstance(cv_feas, pd.DataFrame)
    assert 3 in cv_feas["k_folds"].values
    assert 5 in cv_feas["k_folds"].values


def test_generate_split_hash(synthetic_ciss_df, mock_config):
    df = synthetic_ciss_df.copy()
    df["continuity_group"] = ["CG_01", "CG_01", "CG_01", "CG_01", "CG_01", "CG_01", "CG_01", "CG_02", "CG_02", "CG_02"]
    assignment = {"CG_01": "development", "CG_02": "final_test"}

    hash1 = generate_split_hash(df, assignment)
    hash2 = generate_split_hash(df, assignment)
    assert hash1 == hash2
    assert len(hash1) == 64
