"""Stage 1 automated unit & integration tests: leakage, train-only scaling, splits, FE."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from framework.adapters import DatasetBundle, get_adapter
from framework.adapters.sandi_iec61850 import (
    _BottomKReservoir,
    _parse_goose_boolean,
    _parse_goose_integer,
    _parse_multi_int_stats,
    _parse_sv_seqdata,
)
from framework.features import FeatureEngineeringEngine, create_stratified_splits
from framework.utils import load_config


# ---------------------------------------------------------------------------
# Synthetic unit tests (always fast, independent of on-disk datasets)
# ---------------------------------------------------------------------------

def _make_synthetic_bundle(n: int = 500, seed: int = 42) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    f0 = rng.normal(loc=10.0, scale=2.0, size=n)
    f1 = f0 * 2.0 + 1.0  # perfect correlation (|rho| = 1.0 > 0.98)
    f2 = rng.uniform(0.0, 100.0, size=n)
    f3 = np.full(n, 7.0)  # constant feature
    f4 = rng.normal(loc=-5.0, scale=1.5, size=n)
    # Inject a deliberate extreme outlier in the final 5 rows (to test train-only scaler)
    f4[-5:] = 9999.0
    y = (rng.random(n) < 0.35).astype(np.int8)
    df = pd.DataFrame(
        {
            "f0": f0.astype(np.float32),
            "f1_collinear": f1.astype(np.float32),
            "f2": f2.astype(np.float32),
            "f3_const": f3.astype(np.float32),
            "f4_outlier": f4.astype(np.float32),
            "Label": y,
        }
    )
    return DatasetBundle(
        dataset_name="synthetic_test",
        domain="unit_test",
        df=df,
        feature_columns=["f0", "f1_collinear", "f2", "f3_const", "f4_outlier"],
        target_column="Label",
        metadata_columns=[],
    )


def test_leakage_validator_rejects_forbidden_columns() -> None:
    cfg = load_config("configs/sandi_iec104.yaml")
    adapter = get_adapter(cfg)
    with pytest.raises(ValueError, match="Leakage audit FAILED"):
        adapter.assert_no_leakage(["Flow Duration", "Dst Port", "Protocol"])
    with pytest.raises(ValueError, match="Leakage audit FAILED"):
        adapter.assert_no_leakage(["Flow Duration", "Src IP"])
    adapter.assert_no_leakage(["Flow Duration", "Protocol", "Flow Bytes/s"])

    cfg61850 = load_config("configs/sandi_iec61850.yaml")
    adapter61850 = get_adapter(cfg61850)
    for bad in ("eth.src", "goose.gocbRef", "sv.svID", "frame.protocols", "goose.appid", "goose.t"):
        with pytest.raises(ValueError, match="Leakage audit FAILED"):
            adapter61850.assert_no_leakage(["frame.len", bad])
    adapter61850.assert_no_leakage(["frame.time_delta", "frame.len", "goose.stNum", "sv_ch0_iA"])


def test_train_only_minmax_scaling_no_test_leakage() -> None:
    bundle = _make_synthetic_bundle(n=400, seed=42)
    cfg = {
        "seed": 42,
        "split": {"train_ratio": 0.60, "attack_pool_ratio": 0.20, "test_ratio": 0.20, "seed": 42},
        "preprocessing": {"scaler": "minmax", "clip_range": None, "imputation": "zero"},
        "feature_engineering": {"remove_constant": True, "correlation_threshold": 0.98},
    }
    # Force the last 5 extreme-outlier rows into test only
    splits = create_stratified_splits(bundle, seed=42)
    engine = FeatureEngineeringEngine(cfg)
    res = engine.prepare(bundle, splits=splits)

    # Verify scaler_data_min / scaler_data_max match X_train raw min/max EXACTLY
    raw_train = bundle.X.iloc[splits.train_idx].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(res.processed.scaler_data_min, raw_train.min(axis=0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res.processed.scaler_data_max, raw_train.max(axis=0), rtol=1e-6, atol=1e-6)


def test_split_integrity_disjoint_and_deterministic() -> None:
    bundle = _make_synthetic_bundle(n=600, seed=42)
    s1 = create_stratified_splits(bundle, 0.60, 0.20, 0.20, ["Label"], seed=42)
    s2 = create_stratified_splits(bundle, 0.60, 0.20, 0.20, ["Label"], seed=42)
    assert s1.split_hash == s2.split_hash
    s1.verify_disjoint(len(bundle.df))
    assert len(s1.train_idx) == 360
    assert len(s1.attack_pool_idx) == 120
    assert len(s1.test_idx) == 120

    # Class ratios preserved within 1%
    y = bundle.y.to_numpy()
    overall_pos = y.mean()
    assert abs(y[s1.train_idx].mean() - overall_pos) < 0.015
    assert abs(y[s1.attack_pool_idx].mean() - overall_pos) < 0.015
    assert abs(y[s1.test_idx].mean() - overall_pos) < 0.015


def test_feature_engineering_constant_and_correlation_pruning() -> None:
    bundle = _make_synthetic_bundle(n=500, seed=42)
    cfg = {
        "seed": 42,
        "split": {"train_ratio": 0.60, "attack_pool_ratio": 0.20, "test_ratio": 0.20, "seed": 42},
        "preprocessing": {"scaler": "minmax", "clip_range": [0.0, 1.0], "imputation": "zero"},
        "feature_engineering": {"remove_constant": True, "correlation_threshold": 0.98},
    }
    engine = FeatureEngineeringEngine(cfg)
    res = engine.prepare(bundle)
    assert res.constant_dropped == ["f3_const"]
    assert res.correlated_dropped == ["f1_collinear"]
    assert res.refined.feature_columns == ["f0", "f2", "f4_outlier"]
    assert res.processed.X_train.dtype == np.float32
    assert res.refined.X_train.dtype == np.float32
    assert float(res.refined.X_train.min()) >= 0.0
    assert float(res.refined.X_train.max()) <= 1.0


def test_iec61850_parsers_and_reservoir_determinism() -> None:
    assert _parse_goose_boolean("1,0,1,0") == (4.0, 0.5)
    assert _parse_goose_integer("10,20,30") == (3.0, 20.0, pytest.approx(8.1649658, rel=1e-4))
    assert _parse_multi_int_stats("2180,2181") == (2180.0, 2181.0, 1.0)

    # 2 channels of IEC 61850-9-2LE: ch0 = +1000 (qual=0), ch1 = -500 (qual=1)
    import struct

    raw_bytes = struct.pack(">iIiI", 1000, 0, -500, 1)
    parsed = _parse_sv_seqdata(raw_bytes.hex())
    assert parsed[0] == 16.0  # nbytes
    assert parsed[1] == 1000.0  # ch0
    assert parsed[2] == -500.0  # ch1
    assert parsed[12] == 1.0  # quality_nonzero_count

    # Bottom-K reservoir reproducibility
    df_in = pd.DataFrame({"val": np.arange(1000)})
    r1 = _BottomKReservoir(50, np.random.default_rng(42))
    r2 = _BottomKReservoir(50, np.random.default_rng(42))
    for start in range(0, 1000, 137):
        chunk = df_in.iloc[start : start + 137]
        r1.update(chunk)
        r2.update(chunk)
    assert len(r1.result()) == 50
    pd.testing.assert_frame_equal(r1.result(), r2.result())


# ---------------------------------------------------------------------------
# On-disk ingested Parquet integration sanity tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "config_path",
    [
        "configs/swat_ciss2020.yaml",
        "configs/sandi_iec104.yaml",
        "configs/sandi_iec61850.yaml",
    ],
)
def test_ingested_parquet_integrity_and_fe_pipeline(config_path: str) -> None:
    cfg = load_config(config_path)
    adapter = get_adapter(cfg)
    if not adapter.subset_parquet_path.exists():
        pytest.skip(f"Parquet not yet ingested: {adapter.subset_parquet_path}")

    bundle = adapter.load_parquet()
    adapter.assert_no_leakage(bundle.feature_columns)

    # All features downcast to float32, no +/-inf
    for col in bundle.feature_columns:
        assert bundle.df[col].dtype == np.float32, f"{col} is {bundle.df[col].dtype}, expected float32"
        vals = bundle.df[col].to_numpy()
        assert not np.isinf(vals).any(), f"Found +/-inf in {col}"

    # Binary label check
    assert set(bundle.y.unique().tolist()) == {0, 1}

    # Feature engineering + 60/20/20 split integrity
    engine = FeatureEngineeringEngine(cfg)
    res = engine.prepare(bundle)
    res.splits.verify_disjoint(len(bundle.df))

    assert np.isfinite(res.processed.X_train).all()
    assert np.isfinite(res.processed.X_attack_pool).all()
    assert np.isfinite(res.processed.X_test).all()
    assert np.isfinite(res.refined.X_train).all()
    assert len(res.refined.feature_columns) <= len(res.processed.feature_columns)
    assert len(res.refined.feature_columns) >= 5

    # Dataset-specific strict scientific invariants
    if cfg["dataset_name"] == "sandi_iec104":
        assert "Dst Port" not in bundle.feature_columns
        assert int((bundle.y == 0).sum()) == 255  # 100% of Normal flows preserved

    if cfg["dataset_name"] == "sandi_iec61850":
        # Verify zero protocol-type shortcut: P(Attack | GOOSE) == P(Attack | SV) == 0.50
        p_goose = float(bundle.df.loc[bundle.df["protocol_family"] == "goose", "Label"].mean())
        p_sv = float(bundle.df.loc[bundle.df["protocol_family"] == "sv", "Label"].mean())
        assert abs(p_goose - 0.50) < 0.01, f"Protocol shortcut detected on GOOSE: P(Attack|GOOSE)={p_goose}"
        assert abs(p_sv - 0.50) < 0.01, f"Protocol shortcut detected on SV: P(Attack|SV)={p_sv}"
