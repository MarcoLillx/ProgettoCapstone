"""Automated documentation-consistency and data-semantics verification tests."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))


def test_split_summary_matches_canonical_parquet_if_present():
    """Verify that split_summary.csv perfectly matches ciss_raw_canonical.parquet."""
    canonical_path = _PROJECT_ROOT / "dataset" / "canonical" / "ciss_raw_canonical.parquet"
    summary_path = _PROJECT_ROOT / "dataset" / "splits" / "chronological_grouped_v2" / "split_summary.csv"

    assert canonical_path.exists(), f"Canonical parquet missing at {canonical_path}"
    assert summary_path.exists(), f"split_summary.csv missing at {summary_path}"

    df_canon = pd.read_parquet(str(canonical_path))
    summary_df = pd.read_csv(str(summary_path))

    total_canonical_rows = len(df_canon)
    total_canonical_attacks = int(df_canon["binary_label"].sum())

    total_summary_rows = int(summary_df["n_rows"].sum())
    att_col = "n_attacks" if "n_attacks" in summary_df.columns else "n_attack"
    total_summary_attacks = int(summary_df[att_col].sum())

    assert total_canonical_rows == total_summary_rows, f"Row count mismatch: canonical {total_canonical_rows} vs summary {total_summary_rows}"
    assert total_canonical_attacks == total_summary_attacks, f"Attack count mismatch: canonical {total_canonical_attacks} vs summary {total_summary_attacks}"


def test_split_config_matches_canonical_split_if_present():
    """Verify that split_config.json assignments exactly equal canonical_split.csv."""
    split_path = _PROJECT_ROOT / "dataset" / "splits" / "chronological_grouped_v2" / "canonical_split.csv"
    config_path = _PROJECT_ROOT / "dataset" / "splits" / "chronological_grouped_v2" / "split_config.json"

    assert split_path.exists(), f"canonical_split.csv missing at {split_path}"
    assert config_path.exists(), f"split_config.json missing at {config_path}"

    split_df = pd.read_csv(str(split_path))
    with open(config_path, encoding="utf-8") as f:
        cfg_data = json.load(f)

    assignment_map = cfg_data["assignment"]
    for _, row in split_df.iterrows():
        cg = str(row["continuity_group"])
        part = str(row["partition"])
        assert assignment_map.get(cg) == part, f"Continuity group {cg} assigned to {part} in CSV but {assignment_map.get(cg)} in config JSON."


def test_documentation_markdown_consistency():
    """Verify that any generated markdown summary tables reflect split_summary.csv values exactly."""
    summary_path = _PROJECT_ROOT / "dataset" / "splits" / "chronological_grouped_v2" / "split_summary.csv"
    doc_path = _PROJECT_ROOT / "docs" / "revised_experimental_protocol.md"

    assert summary_path.exists(), f"split_summary.csv missing at {summary_path}"
    assert doc_path.exists(), f"Documentation missing at {doc_path}"

    summary_df = pd.read_csv(str(summary_path))
    doc_content = doc_path.read_text(encoding="utf-8")

    att_col = "n_attacks" if "n_attacks" in summary_df.columns else "n_attack"
    # Verify each partition total rows appear consistently in documentation
    for _, row in summary_df.iterrows():
        part = str(row["partition"])
        n_rows = int(row["n_rows"])
        assert f"{n_rows:,}" in doc_content or str(n_rows) in doc_content, f"Partition {part} row count {n_rows} not found in {doc_path.name}"
