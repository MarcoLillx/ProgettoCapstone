"""Regression tests for Milestone 3.1A causal temporal features and leakage safeguards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_extension.models.temporal_features import (
    assign_causal_segments,
    build_temporal_feature_matrix,
    validate_swat_feature_types,
)


def _make_synthetic_series() -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    # 12 rows across 2 sessions, with a 25s logging gap in S1, a 4s step, and a duplicate timestamp
    timestamps = [
        "2020-07-27 09:00:00",  # 0: S1 seg 1
        "2020-07-27 09:00:01",  # 1: dt=1
        "2020-07-27 09:00:05",  # 2: dt=4 (elapsed time <= 10s)
        "2020-07-27 09:00:05",  # 3: dt=0 (duplicate timestamp!)
        "2020-07-27 09:00:06",  # 4: dt=1
        "2020-07-27 09:00:07",  # 5: dt=1
        "2020-07-27 09:00:32",  # 6: dt=25 (>10s logging gap -> new segment!)
        "2020-07-27 09:00:33",  # 7: dt=1
        "2020-07-27 09:00:34",  # 8: S2 (new session -> new segment even though dt=1!)
        "2020-07-27 09:00:35",  # 9: dt=1
        "2020-07-27 09:00:36",  # 10: dt=1
        "2020-07-27 09:00:37",  # 11: dt=1
    ]
    sessions = ["S1"] * 8 + ["S2"] * 4
    meta = pd.DataFrame({
        "source_session": sessions,
        "normalized_timestamp": timestamps,
        "original_row_index": np.arange(len(timestamps)),
    })
    X = pd.DataFrame({
        "FIT101": [10.0, 12.0, 20.0, 100.0, 22.0, 24.0, 50.0, 52.0, 5.0, 6.0, 7.0, 8.0],
        "PIT501": [200.0, 201.0, 205.0, 205.0, 206.0, 207.0, 210.0, 212.0, 150.0, 151.0, 152.0, 153.0],
        "MV101": [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, 1.0],
        "P101": [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 1.0],
    })
    return X, meta, ["FIT101", "PIT501"], ["MV101", "P101"]


def test_swat_feature_type_validation():
    X, _, _, _ = _make_synthetic_series()
    schema_path = Path("dataset/manifests/feature_schema.csv")
    cont, act, report = validate_swat_feature_types(X, schema_path if schema_path.exists() else None)
    assert cont == ["FIT101", "PIT501"]
    assert act == ["MV101", "P101"]
    if schema_path.exists():
        pit_row = report[report["feature_name"] == "PIT501"].iloc[0]
        assert pit_row["glossary_type"] == "continuous_sensor"
        assert bool(pit_row["schema_mismatch"]) is True


@pytest.mark.parametrize("rep", ["T1", "T2"])
def test_temporal_features_strictly_causal_no_future_leakage(rep: str):
    X, meta, cont, act = _make_synthetic_series()
    base = build_temporal_feature_matrix(X, meta, rep, cont, act, max_gap_seconds=10.0)

    # Perturb all rows strictly after cutoff index t0 = 2 (including row 3 which shares timestamp with row 2!)
    for t0 in (0, 2, 3, 6, 8):
        X_pert = X.copy()
        X_pert.iloc[t0 + 1 :] = X_pert.iloc[t0 + 1 :] * 100.0 + 9999.0
        pert = build_temporal_feature_matrix(X_pert, meta, rep, cont, act, max_gap_seconds=10.0)
        pd.testing.assert_frame_equal(
            base.iloc[: t0 + 1],
            pert.iloc[: t0 + 1],
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )


def test_session_boundary_and_logging_gap_isolation():
    X, meta, cont, act = _make_synthetic_series()
    seg = assign_causal_segments(meta, max_gap_seconds=10.0)
    # Expect 3 segments: [0..5], [6..7] (after 25s gap), [8..11] (new session S2)
    assert seg["causal_segment_id"].tolist() == [1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3]

    t2 = build_temporal_feature_matrix(X, meta, "T2", cont, act, max_gap_seconds=10.0)

    # Row 6 (start of segment after 25s logging gap) and Row 8 (start of session S2)
    for boundary_idx in (0, 6, 8):
        assert np.isnan(t2.loc[boundary_idx, "rate1_FIT101"])
        assert np.isnan(t2.loc[boundary_idx, "diff5_FIT101"])
        assert t2.loc[boundary_idx, "trans_MV101"] == 0.0
        assert t2.loc[boundary_idx, "roll_mean_10s_FIT101"] == pytest.approx(X.loc[boundary_idx, "FIT101"])
        assert np.isnan(t2.loc[boundary_idx, "roll_std_10s_FIT101"])
        assert t2.loc[boundary_idx, "roll_trans_60s_MV101"] == 0.0


def test_duplicate_timestamps_and_elapsed_time():
    X, meta, cont, act = _make_synthetic_series()
    t2 = build_temporal_feature_matrix(X, meta, "T2", cont, act, max_gap_seconds=10.0)

    # Row 2 has dt=4s: FIT101 goes 12 -> 20, so rate1 = (20 - 12) / 4 = 2.0
    assert t2.loc[2, "rate1_FIT101"] == pytest.approx(2.0)

    # Row 3 has dt=0s (duplicate timestamp): rate1 must be NaN (never inf)
    assert np.isnan(t2.loc[3, "rate1_FIT101"])
    assert np.all(np.isfinite(t2["rate1_FIT101"].dropna().to_numpy()))

    # Row 2 rolling mean over 10s must NOT see row 3 (which has FIT101=100.0 at identical timestamp!)
    expected_mean_row2 = np.mean([10.0, 12.0, 20.0])
    assert t2.loc[2, "roll_mean_10s_FIT101"] == pytest.approx(expected_mean_row2)

    # Row 3 rolling mean over 10s sees rows 0..3
    expected_mean_row3 = np.mean([10.0, 12.0, 20.0, 100.0])
    assert t2.loc[3, "roll_mean_10s_FIT101"] == pytest.approx(expected_mean_row3)


def test_t0_exact_parity_and_shuffled_row_order_preservation():
    X, meta, cont, act = _make_synthetic_series()
    perm = [5, 0, 11, 2, 8, 1, 7, 3, 10, 4, 9, 6]
    X_shuf = X.iloc[perm].copy()
    X_shuf.index = [f"row_{i}" for i in perm]
    meta_shuf = meta.iloc[perm].copy()
    meta_shuf.index = X_shuf.index

    t0_shuf = build_temporal_feature_matrix(X_shuf, meta_shuf, "T0", cont, act)
    pd.testing.assert_frame_equal(t0_shuf, X_shuf)

    t2_orig = build_temporal_feature_matrix(X, meta, "T2", cont, act)
    t2_shuf = build_temporal_feature_matrix(X_shuf, meta_shuf, "T2", cont, act)
    t2_orig_reindexed = t2_orig.iloc[perm].copy()
    t2_orig_reindexed.index = X_shuf.index
    pd.testing.assert_frame_equal(t2_shuf, t2_orig_reindexed, atol=1e-12, rtol=1e-12)


def test_cross_fold_temporal_isolation():
    """Verify causal segments and temporal features never cross continuity_group / fold boundaries."""
    X, meta, cont, act = _make_synthetic_series()
    # Assign consecutive 1s timestamps across all 12 rows, but split into 2 continuity groups / folds
    meta_cf = meta.copy()
    meta_cf["source_session"] = "SameSessionName"
    meta_cf["continuity_group"] = ["CG_Fold1"] * 6 + ["CG_Fold2"] * 6
    meta_cf["normalized_timestamp"] = pd.date_range("2020-07-27 09:00:00", periods=12, freq="1s").astype(str)

    seg = assign_causal_segments(meta_cf, max_gap_seconds=10.0)
    assert seg["causal_segment_id"].tolist() == [1] * 6 + [2] * 6

    base_t2 = build_temporal_feature_matrix(X, meta_cf, "T2", cont, act, max_gap_seconds=10.0)
    # Boundary row 6 (first row of CG_Fold2) must not see CG_Fold1
    assert np.isnan(base_t2.loc[6, "rate1_FIT101"])
    assert np.isnan(base_t2.loc[6, "diff5_FIT101"])
    assert base_t2.loc[6, "trans_MV101"] == 0.0
    assert base_t2.loc[6, "roll_mean_10s_FIT101"] == pytest.approx(X.loc[6, "FIT101"])

    # Perturb Fold 1 completely and verify Fold 2 is 100% invariant
    X_pert = X.copy()
    X_pert.iloc[:6] = X_pert.iloc[:6] * 500.0 + 12345.0
    pert_t2 = build_temporal_feature_matrix(X_pert, meta_cf, "T2", cont, act, max_gap_seconds=10.0)
    pd.testing.assert_frame_equal(base_t2.iloc[6:], pert_t2.iloc[6:], atol=1e-12, rtol=1e-12)


def test_t0_verification_fails_closed(tmp_path: Path):
    """Verify verify_t0_reproduces_m3 fails closed when M3 artifacts/rows are missing or mismatched."""
    from ml_extension.models.milestone3_1_temporal_pilot import verify_t0_reproduces_m3

    # 1. Missing leaderboard.csv -> all_matched False
    rep_missing = verify_t0_reproduces_m3({}, tmp_path)
    assert rep_missing["all_matched"] is False

    # 2. Missing classifier row in leaderboard -> all_matched False
    pd.DataFrame([{"feature_config": "full_physical", "classifier_name": "LogReg", "pooled_oof_calibrated_f1": 0.01}]).to_csv(
        tmp_path / "leaderboard.csv", index=False
    )
    rep_incomplete = verify_t0_reproduces_m3({}, tmp_path, expected_classifiers=("LogReg",))
    assert rep_incomplete["all_matched"] is False

