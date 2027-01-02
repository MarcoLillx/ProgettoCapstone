"""Tests for attack episodes and normal temporal block extraction."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.episodes import extract_episodes_and_blocks


def test_extract_episodes_and_blocks(synthetic_ciss_df, mock_config):
    df, episodes, normal_blocks, pr_df, scenario_df, campaign_df, campaign_sensitivity_df = extract_episodes_and_blocks(synthetic_ciss_df, mock_config)
    assert "attack_episode_id" in df.columns
    assert "normal_block_id" in df.columns
    assert "attack_positive_run_id" in df.columns
    assert "attack_scenario_id" in df.columns
    assert "attack_campaign_id" in df.columns

    # Check episodes
    assert len(episodes) == 2
    assert episodes.iloc[0]["episode_id"] == "EP_0001"
    assert episodes.iloc[0]["attack_name"] == "Flooding"
    assert episodes.iloc[1]["episode_id"] == "EP_0002"
    assert episodes.iloc[1]["attack_name"] == "Spoofing"

    # Check normal blocks
    assert len(normal_blocks) >= 2
    assert all(nb.startswith("NB_") for nb in normal_blocks["block_id"])

    # Check positive runs and sensitivity summary
    assert len(pr_df) >= 2
    assert isinstance(campaign_sensitivity_df, pd.DataFrame)
    assert len(campaign_sensitivity_df) > 0
