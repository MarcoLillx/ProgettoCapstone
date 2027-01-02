"""End-to-end integration and isolation tests for Milestone 2 pipeline ([C3] [C8] [C10]).

Verifies dry-run pipeline execution, absence of final_test sample IDs across
all artifacts, and leaderboard ranking strictly by cross_fitted_attack_f1.
"""

import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
import pytest

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent


def test_dry_run_pipeline_and_artifact_verification(tmp_path):
    """Execute dry-run pipeline to custom output dir and verify exact artifact requirements."""
    out_dir = tmp_path / "milestone_2_dryrun"
    cmd = [
        sys.executable, "-m", "ml_extension.models.pipeline",
        "--dry-run", "--output-dir", str(out_dir)
    ]
    result = subprocess.run(cmd, cwd=str(_PROJECT_ROOT), capture_output=True, text=True)
    assert result.returncode == 0, f"Pipeline failed: {result.stderr}"

    # Verify root files
    assert (out_dir / "run_config.json").exists()
    assert (out_dir / "dataset_verification_hashes.json").exists()
    assert (out_dir / "leaderboard.csv").exists()

    # Check leaderboard columns and ranking [C8]
    df_lb = pd.read_csv(str(out_dir / "leaderboard.csv"))
    assert "cross_fitted_attack_f1" in df_lb.columns
    assert "pooled_oof_calibrated_f1" in df_lb.columns
    assert "tau_deploy" in df_lb.columns
    assert "attack_validation_f1" in df_lb.columns
    # Check sorted descending by cross_fitted_attack_f1
    assert df_lb["cross_fitted_attack_f1"].is_monotonic_decreasing

    # Check candidate directory (in dry run, full_physical/LogReg is executed)
    cand_dir = out_dir / "full_physical" / "LogReg"
    assert cand_dir.exists()
    dev_dir = cand_dir / "development"
    assert (dev_dir / "aggregate_metrics.json").exists()
    assert (dev_dir / "oof_predictions.parquet").exists()

    # Verify no final_test sample IDs appear in oof_predictions.parquet or attack_validation predictions [C3]
    df_oof = pd.read_parquet(str(dev_dir / "oof_predictions.parquet"))
    # Load canonical split to check what sample_ids belong to final_test
    df_split = pd.read_csv(str(_PROJECT_ROOT / "dataset" / "splits" / "chronological_grouped_v2" / "canonical_split.csv"))
    final_test_ids = set(df_split[df_split["partition"] == "final_test"]["sample_id"])
    
    oof_ids = set(df_oof["sample_id"])
    assert not oof_ids.intersection(final_test_ids), "final_test sample_ids leaked into development OOF predictions!"

    val_dir = cand_dir / "attack_validation"
    if (val_dir / "predictions.parquet").exists():
        df_val = pd.read_parquet(str(val_dir / "predictions.parquet"))
        val_ids = set(df_val["sample_id"])
        assert not val_ids.intersection(final_test_ids), "final_test sample_ids leaked into attack_validation predictions!"
