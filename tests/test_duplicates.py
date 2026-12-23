"""Tests for duplicate categorization and fingerprinting."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.duplicates import analyse_duplicates


def test_analyse_duplicates_five_categories(synthetic_ciss_df, mock_config):
    df, groups, occurrences = analyse_duplicates(synthetic_ciss_df, mock_config)
    assert "physical_fingerprint" in df.columns
    assert len(groups) > 0

    # Row 0 and Row 1 are exact original row duplicates on Aug4AM
    exact_orig_groups = groups[groups["has_exact_original_row_duplicates"]]
    assert len(exact_orig_groups) >= 1

    # Row 2 (Aug4AM) and Row 3 (Aug4PM) share physical fingerprint across sessions
    cross_session_groups = groups[groups["crosses_sessions"]]
    assert len(cross_session_groups) >= 1

    # Check occurrence tracking
    assert len(occurrences) > len(groups)
    assert "is_exact_original_row_duplicate" in occurrences.columns
    assert "is_cross_session_duplicate" in occurrences.columns
