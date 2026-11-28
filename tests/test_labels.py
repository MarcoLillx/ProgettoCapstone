"""Tests for label construction and per-session independent validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.labels import construct_labels


def test_construct_labels_per_session(synthetic_ciss_df, mock_config):
    df, report, disagreements = construct_labels(synthetic_ciss_df, mock_config)
    assert "binary_label" in df.columns
    assert int(df["binary_label"].sum()) == 4  # 2 in Aug4PM, 2 in Aug6AM
    assert len(report) == 3  # 3 sessions: Aug4AM, Aug4PM, Aug6AM


def test_missing_label_columns_raises_error(synthetic_ciss_df, mock_config):
    # Simulate a session missing label columns entirely
    sub_drop = synthetic_ciss_df[synthetic_ciss_df["source_session"] == "Aug4AM"].drop(columns=["Attack Id", "Attack Name"])
    df_test = pd.concat([synthetic_ciss_df[synthetic_ciss_df["source_session"] != "Aug4AM"], sub_drop])

    with pytest.raises(ValueError, match="no label-source columns"):
        construct_labels(df_test, mock_config)


def test_label_disagreement_detection(synthetic_ciss_df, mock_config):
    df = synthetic_ciss_df.copy()
    # Introduce disagreement in row 0: Attack Id = None, Attack Name = Flooding
    df.loc[0, "Attack Name"] = "Flooding"

    df_out, report, disagreements = construct_labels(df, mock_config)
    assert len(disagreements) == 1
    assert disagreements.iloc[0]["source_session"] == "Aug4AM"
    assert disagreements.iloc[0]["final_binary_label"] == 1
