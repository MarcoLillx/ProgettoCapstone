"""Regression tests for Milestone 3.2B — SWaT 2015 Canonical Reconstruction & Split S1."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_extension.data.swat2015_pipeline import (
    assign_and_verify_split_s1,
    build_swat2015_feature_schema,
    compute_physical_fingerprints_and_duplicates,
    evaluate_swat2015_episode_and_alarm_metrics,
    extract_swat2015_episodes_and_blocks,
    reconstruct_blocks_ad,
    verify_source_file_identity,
)
from ml_extension.models.loader import (
    FinalTestAccessError,
    get_development_folds,
    load_and_verify_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SWAT_CONFIG_PATH = PROJECT_ROOT / "configs" / "data_swat2015.yaml"


# Exact 51 stripped SWaT physical columns (25 continuous sensors + 26 discrete actuators)
SWAT_51_RAW_HEADERS = [
    "FIT101", "LIT101", " MV101", "P101", "P102",
    " AIT201", "AIT202", "AIT203", "FIT201", " MV201", " P201", " P202", "P203", " P204", "P205", "P206",
    "DPIT301", "FIT301", "LIT301", "MV301", "MV302", " MV303", "MV304", "P301", "P302",
    "AIT401", "AIT402", "FIT401", "LIT401", "P401", "P402", "P403", "P404", "UV401",
    "AIT501", "AIT502", "AIT503", "AIT504", "FIT501", "FIT502", "FIT503", "FIT504", "P501", "P502",
    "PIT501", "PIT502", "PIT503",
    "FIT601", "P601", "P602", "P603",
]


def _make_synthetic_4block_swat() -> tuple[pd.DataFrame, dict]:
    """Create a compact synthetic 4-block DataFrame mimicking merged_swat.csv structure."""
    with open(SWAT_CONFIG_PATH, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(base_cfg)

    # 20 rows in Attack_v0 window (14 Normal in Block_A + 6 Attack across 2 episodes in Block_D),
    # with one 82s gap inside Normal operation between row 12 and row 13.
    base_t = pd.Timestamp("2015-12-28 10:00:00")
    ts_list = []
    cur = base_t
    for i in range(20):
        ts_list.append(cur)
        cur = cur + pd.Timedelta(seconds=82 if i == 12 else 1)

    # Attack episodes at indices 3..5 (3 rows) and 15..17 (3 rows)
    att_idx = {3, 4, 5, 15, 16, 17}
    norm_idx = [i for i in range(20) if i not in att_idx]
    att_idx_sorted = sorted(att_idx)

    def _build_rows(ts_seq: list[pd.Timestamp], label_str: str, nan_whitespace_cols: bool) -> pd.DataFrame:
        n = len(ts_seq)
        data: dict[str, object] = {
            " Timestamp": [" " + t.strftime("%d/%m/%Y %I:%M:%S %p") for t in ts_seq]
        }
        for col_i, h in enumerate(SWAT_51_RAW_HEADERS):
            hs = h.strip()
            if nan_whitespace_cols and h != hs:
                data[h] = np.full(n, np.nan, dtype=float)
            elif hs in ("P202", "P401", "P404", "P502", "P601", "P603"):
                # Standby constant pumps
                data[h] = np.ones(n, dtype=int)
            elif hs.startswith(("MV", "P", "UV")):
                data[h] = np.where(np.arange(n) % 2 == 0, 1, 2)
            else:
                data[h] = np.linspace(10.0 + col_i, 20.0 + col_i, n)
        data["Normal/Attack"] = [label_str] * n
        return pd.DataFrame(data)

    block_a = _build_rows([ts_list[i] for i in norm_idx], "Normal", nan_whitespace_cols=False)
    pre_ts = [pd.Timestamp("2015-12-22 16:00:00") + pd.Timedelta(seconds=i) for i in range(6)]
    block_b = _build_rows(pre_ts, "Normal", nan_whitespace_cols=True)
    block_c = block_b.iloc[2:].copy()
    block_d = _build_rows([ts_list[i] for i in att_idx_sorted], "Attack", nan_whitespace_cols=False)

    raw_df = pd.concat([block_a, block_b, block_c, block_d], ignore_index=True)

    cfg["raw_data"]["expected_raw_rows"] = len(raw_df)
    cfg["raw_data"]["expected_raw_cols"] = 53
    cfg["raw_data"]["blocks"] = {
        "Block_A": {
            "start_row": 0,
            "end_row": 14,
            "expected_rows": 14,
            "expected_label": "Normal",
            "expected_seven_feature_na_pct": 0.0,
            "include_in_reconstruction": True,
        },
        "Block_B": {
            "start_row": 14,
            "end_row": 20,
            "expected_rows": 6,
            "expected_label": "Normal",
            "expected_seven_feature_na_pct": 100.0,
            "include_in_reconstruction": False,
        },
        "Block_C": {
            "start_row": 20,
            "end_row": 24,
            "expected_rows": 4,
            "expected_label": "Normal",
            "expected_seven_feature_na_pct": 100.0,
            "include_in_reconstruction": False,
        },
        "Block_D": {
            "start_row": 24,
            "end_row": 30,
            "expected_rows": 6,
            "expected_label": "Attack",
            "expected_seven_feature_na_pct": 0.0,
            "include_in_reconstruction": True,
        },
    }
    cfg["timestamp"]["expected_start_timestamp"] = str(ts_list[0])
    cfg["timestamp"]["expected_end_timestamp"] = str(ts_list[-1])
    cfg["timestamp"]["expected_reconstructed_rows"] = 20
    cfg["timestamp"]["expected_normal_rows"] = 14
    cfg["timestamp"]["expected_attack_rows"] = 6
    cfg["timestamp"]["expected_1s_transitions"] = 18
    cfg["timestamp"]["expected_logging_gaps_gt_1s"] = 1
    cfg["timestamp"]["expected_max_logging_gap_seconds"] = 82.0
    cfg["timestamp"]["expected_logging_gap_start"] = str(ts_list[12])
    cfg["timestamp"]["expected_logging_gap_end"] = str(ts_list[13])
    cfg["timestamp"]["expected_contiguous_episodes"] = 2

    return raw_df, cfg


def test_verify_source_file_identity_fails_closed(tmp_path: Path) -> None:
    p = tmp_path / "dummy.csv"
    content = b"Timestamp,FIT101,Normal/Attack\n"
    p.write_bytes(content)
    true_hash = hashlib.sha256(content).hexdigest()

    assert verify_source_file_identity(p, true_hash, len(content)) == true_hash

    with pytest.raises(FileNotFoundError):
        verify_source_file_identity(tmp_path / "missing.csv", true_hash)

    with pytest.raises(ValueError, match="byte-size mismatch"):
        verify_source_file_identity(p, true_hash, len(content) + 1)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_source_file_identity(p, "0" * 64, len(content))


def test_reconstruct_blocks_ad_synthetic_and_fail_closed() -> None:
    raw_df, cfg = _make_synthetic_4block_swat()
    df, header_df, stats = reconstruct_blocks_ad(raw_df, "synthetic.csv", "a" * 64, cfg)

    assert len(df) == 20
    assert stats["n_normal_rows"] == 14
    assert stats["n_attack_rows"] == 6
    assert stats["total_physical_nans"] == 0
    assert stats["n_whitespace_headers_stripped"] == 8
    assert int(header_df["had_leading_or_trailing_whitespace"].sum()) == 8
    assert df["normalized_timestamp"].is_monotonic_increasing
    assert df["normalized_timestamp"].is_unique
    assert df["sample_id"].nunique() == 20
    # Verify original_row_index preserves exact Block_A (0..13) and Block_D (24..29) row indices
    assert set(df.loc[df["source_block"] == "Block_A", "original_row_index"]) == set(range(0, 14))
    assert set(df.loc[df["source_block"] == "Block_D", "original_row_index"]) == set(range(24, 30))

    # Episode extraction
    df_ep, ep_df, nb_df = extract_swat2015_episodes_and_blocks(df, gap_threshold_sec=60.0, expected_episodes=2)
    assert len(ep_df) == 2
    # Normal blocks split across 2 attack episodes + 1 82s gap = 4 normal blocks
    assert len(nb_df) == 4

    # Fail-closed: inject NaN in Block_A
    bad_nan = raw_df.copy()
    bad_nan.loc[0, "FIT101"] = np.nan
    with pytest.raises(ValueError, match="NaNs"):
        reconstruct_blocks_ad(bad_nan, "synthetic.csv", "a" * 64, cfg)

    # Fail-closed: inject unexpected label token in Block_D
    bad_lbl = raw_df.copy()
    bad_lbl.loc[25, "Normal/Attack"] = "CorruptedLabel"
    with pytest.raises(ValueError, match="label verification failed"):
        reconstruct_blocks_ad(bad_lbl, "synthetic.csv", "a" * 64, cfg)

    # Fail-closed: inject duplicate timestamp across Block_A and Block_D
    bad_dup_ts = raw_df.copy()
    bad_dup_ts.loc[24, " Timestamp"] = bad_dup_ts.loc[0, " Timestamp"]
    with pytest.raises(ValueError, match="Duplicate timestamps"):
        reconstruct_blocks_ad(bad_dup_ts, "synthetic.csv", "a" * 64, cfg)


def test_feature_schema_excludes_all_metadata_and_preserves_constant_physical() -> None:
    raw_df, cfg = _make_synthetic_4block_swat()
    df, _, _ = reconstruct_blocks_ad(raw_df, "synthetic.csv", "a" * 64, cfg)
    df, _, _ = extract_swat2015_episodes_and_blocks(df, gap_threshold_sec=60.0, expected_episodes=2)

    schema_df, allowed_cols = build_swat2015_feature_schema(df, cfg)
    assert len(allowed_cols) == 51
    df, _, _ = compute_physical_fingerprints_and_duplicates(df, allowed_cols)
    df["continuity_group"] = "SWAT15_CG_01"

    schema_df2, allowed_cols2 = build_swat2015_feature_schema(df, cfg)
    assert len(allowed_cols2) == 51
    # Standby constant pumps preserved raw
    for const_pump in ("P202", "P401", "P404", "P502", "P601", "P603"):
        assert const_pump in allowed_cols2
        row = schema_df2[schema_df2["feature_name"] == const_pump].iloc[0]
        assert bool(row["allowed_as_model_feature"]) is True
        assert bool(row["is_constant_in_canonical"]) is True

    # All metadata/timestamp/label/provenance/episode/group columns excluded
    forbidden = {
        "Timestamp", "timestamp_raw", "normalized_timestamp", "raw_label", "binary_label",
        "source_file", "source_session", "source_file_hash", "source_block", "inferred_upstream_source",
        "original_row_index", "chronological_row_index", "sample_id", "attack_episode_id",
        "normal_block_id", "continuity_group", "physical_fingerprint",
    }
    assert forbidden.isdisjoint(set(allowed_cols2))


def test_split_episode_rejection_fails_closed() -> None:
    raw_df, cfg = _make_synthetic_4block_swat()
    df, _, _ = reconstruct_blocks_ad(raw_df, "synthetic.csv", "a" * 64, cfg)
    df, ep_df, _ = extract_swat2015_episodes_and_blocks(df, gap_threshold_sec=60.0, expected_episodes=2)
    _, phys_cols = build_swat2015_feature_schema(df, cfg)
    df, _, _ = compute_physical_fingerprints_and_duplicates(df, phys_cols)

    # Configure 7 groups (5 dev + 1 val + 1 test) where CG_01 boundary cuts right inside episode 1 (rows 3..5)
    t = df["normalized_timestamp"].tolist()
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["splitting"]["min_quiet_buffer_minutes"] = 0.0
    bad_cfg["splitting"]["continuity_groups"] = [
        {"group_id": "CG_1", "partition": "development", "cv_fold_k5": 1, "start_ts": str(t[0]), "end_ts": str(t[4])},
        {"group_id": "CG_2", "partition": "development", "cv_fold_k5": 2, "start_ts": str(t[5]), "end_ts": str(t[7])},
        {"group_id": "CG_3", "partition": "development", "cv_fold_k5": 3, "start_ts": str(t[8]), "end_ts": str(t[9])},
        {"group_id": "CG_4", "partition": "development", "cv_fold_k5": 4, "start_ts": str(t[10]), "end_ts": str(t[11])},
        {"group_id": "CG_5", "partition": "development", "cv_fold_k5": 5, "start_ts": str(t[12]), "end_ts": str(t[13])},
        {"group_id": "CG_6", "partition": "attack_validation", "cv_fold_k5": None, "start_ts": str(t[14]), "end_ts": str(t[18])},
        {"group_id": "CG_7", "partition": "final_test", "cv_fold_k5": None, "start_ts": str(t[19]), "end_ts": str(t[19])},
    ]
    with pytest.raises(ValueError, match="split across"):
        assign_and_verify_split_s1(df, ep_df, bad_cfg)


def test_prepared_episode_and_operational_alarm_metrics() -> None:
    # 10 rows:
    # rows 0..2: Normal (FP at rows 1, 2 -> 1 contiguous event, 2 FP points)
    # rows 3..6: EP_01 (4 rows, detected at row 5 -> latency = 2s, recall = 2/4 = 0.5)
    # row 7: Normal (FP at row 7)
    # gap of 10s before row 8
    # row 8: Normal (FP at row 8 -> separated by 10s gap, so 2nd + 3rd contiguous events!)
    # row 9: EP_02 (1 row, undetected -> recall = 0.0)
    ts = [
        pd.Timestamp("2015-12-31 00:00:00") + pd.Timedelta(seconds=s)
        for s in (0, 1, 2, 3, 4, 5, 6, 7, 18, 19)
    ]
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 0, 1, 1, 1, 1, 0])
    eids = np.array(["None", "None", "None", "EP_01", "EP_01", "EP_01", "EP_01", "None", "None", "EP_02"])

    res = evaluate_swat2015_episode_and_alarm_metrics(y_true, y_pred, eids, ts)
    assert res["n_episodes"] == 2
    assert res["n_episodes_detected"] == 1
    assert res["n_episodes_undetected"] == 1
    assert res["episode_detection_rate"] == pytest.approx(0.5)
    assert res["macro_per_episode_recall"] == pytest.approx(0.25)  # (0.5 + 0.0) / 2
    assert res["detection_latency_seconds_median"] == pytest.approx(2.0)
    assert res["false_positive_points"] == 4
    assert res["contiguous_false_alarm_events"] == 3
    # 5 normal seconds = 5 / 3600 hours -> 4 / (5/3600) = 2880 point FA/h, 3 / (5/3600) = 2160 event FA/h
    assert res["point_false_alarms_per_hour"] == pytest.approx(2880.0)
    assert res["event_false_alarms_per_hour"] == pytest.approx(2160.0)


def test_no_private_doc_pdf_paths_in_code_configs_or_m3_2_outputs() -> None:
    """Fail-closed confidentiality hygiene check ensuring no private manuscript PDF paths are referenced."""
    doc_pdf_pat = re.compile(r"doc[/\\]+[A-Za-z0-9_.-]+\.pdf", re.IGNORECASE)
    roots = [
        PROJECT_ROOT / "ml_extension",
        PROJECT_ROOT / "configs",
        PROJECT_ROOT / "tests",
        PROJECT_ROOT / "outputs" / "milestone_3_2",
    ]
    offenders = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*"):
            if not p.is_file() or p.suffix.lower() in {".parquet", ".pyc", ".png", ".jpg", ".pdf"}:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if doc_pdf_pat.search(txt):
                offenders.append(str(p.relative_to(PROJECT_ROOT)))
    assert offenders == [], f"Private doc/*.pdf path references found in: {offenders}"


def test_real_swat2015_canonical_artifacts_and_loader_round_trip() -> None:
    """Integration regression check against generated Milestone 3.2B canonical SWaT 2015 artifacts."""
    with open(SWAT_CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    report_path = (
        PROJECT_ROOT
        / cfg["output"]["milestone_report_dir"]
        / "reconstruction_verification_report.json"
    )
    if not report_path.exists():
        pytest.skip("SWaT 2015 canonical reconstruction artifacts not generated yet.")

    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    assert report["status"] == "PASS"
    assert report["reconstruction_summary"]["n_rows"] == 449919
    assert report["reconstruction_summary"]["n_attack_rows"] == 54621
    assert report["reconstruction_summary"]["n_normal_rows"] == 395298
    assert report["reconstruction_summary"]["total_physical_nans"] == 0
    assert report["reconstruction_summary"]["n_logging_gaps_gt_1s"] == 1
    assert report["reconstruction_summary"]["max_logging_gap_seconds"] == pytest.approx(82.0)
    assert report["episode_and_block_summary"]["n_contiguous_attack_episodes"] == 35
    assert report["predictor_isolation"]["allowed_physical_predictors"] == 51
    assert report["split_s1_verification"]["n_split_episodes"] == 0

    # Loader round-trip on development and attack_validation + sealed final_test enforcement
    strategy = cfg["splitting"]["strategy"]
    model_stub = {"excluded_physical_features": ["timestamp_raw"]}

    X_dev, y_dev, part_dev, cg_dev, sid_dev = load_and_verify_dataset(
        data_cfg=cfg,
        model_cfg=model_stub,
        strategy=strategy,
        allowed_partitions=("development",),
    )
    assert X_dev.shape == (223200, 51)
    assert int(y_dev.sum()) == 11757
    assert sid_dev.nunique() == 223200
    assert cg_dev.nunique() == 5

    folds = get_development_folds(data_cfg=cfg, strategy=strategy, k="auto")
    assert len(folds) == 5

    with pytest.raises(FinalTestAccessError):
        load_and_verify_dataset(
            data_cfg=cfg,
            model_cfg=model_stub,
            strategy=strategy,
            allowed_partitions=("final_test",),
        )


def test_episode_and_alarm_edge_cases() -> None:
    """Verify undetected episodes, zero episodes, absent normal rows, unsorted inputs, and CG boundaries."""
    # 1. All episodes undetected + absent normal observations (0 normal rows)
    ts_att_only = [pd.Timestamp("2015-12-31 01:00:00") + pd.Timedelta(seconds=s) for s in range(4)]
    res_no_norm = evaluate_swat2015_episode_and_alarm_metrics(
        y_true=np.array([1, 1, 1, 1]),
        y_pred=np.array([0, 0, 0, 0]),
        episode_ids=np.array(["EP_1", "EP_1", "EP_2", "EP_2"]),
        timestamps=ts_att_only,
        continuity_groups=np.array(["CG_1", "CG_1", "CG_1", "CG_1"]),
    )
    assert res_no_norm["n_episodes"] == 2
    assert res_no_norm["n_episodes_detected"] == 0
    assert res_no_norm["n_episodes_undetected"] == 2
    assert res_no_norm["episode_detection_rate"] == 0.0
    assert res_no_norm["macro_per_episode_recall"] == 0.0
    assert res_no_norm["detection_latency_seconds_median"] is None
    assert res_no_norm["n_normal_rows"] == 0
    assert res_no_norm["normal_operating_hours"] == 0.0
    assert res_no_norm["point_false_alarms_per_hour"] is None
    assert res_no_norm["event_false_alarms_per_hour"] is None

    # 2. Zero episodes slice (Normal only)
    ts_norm_only = [pd.Timestamp("2015-12-29 13:29:59") + pd.Timedelta(seconds=s) for s in range(4)]
    # 1s step across CG_02 -> CG_03 between index 0 and 1, adjacent FPs at index 0 & 1, then FP at index 3
    res_cg_cut = evaluate_swat2015_episode_and_alarm_metrics(
        y_true=np.array([0, 0, 0, 0]),
        y_pred=np.array([1, 1, 0, 1]),
        episode_ids=np.array(["None", "None", "None", "None"]),
        timestamps=ts_norm_only,
        continuity_groups=np.array(["SWAT15_CG_02", "SWAT15_CG_03", "SWAT15_CG_03", "SWAT15_CG_03"]),
    )
    assert res_cg_cut["n_episodes"] == 0
    assert res_cg_cut["episode_detection_rate"] is None
    assert res_cg_cut["macro_per_episode_recall"] is None
    assert res_cg_cut["detection_latency_seconds_mean"] is None
    assert res_cg_cut["false_positive_points"] == 3
    assert res_cg_cut["contiguous_false_alarm_events"] == 3  # index 0 (CG_02), index 1 (CG_03 start), index 3

    # 3. Unsorted input order still yields exact chronological FA events and latency
    perm = [3, 1, 0, 2]
    res_unsorted = evaluate_swat2015_episode_and_alarm_metrics(
        y_true=np.array([0, 0, 0, 0])[perm],
        y_pred=np.array([1, 1, 0, 1])[perm],
        episode_ids=np.array(["None", "None", "None", "None"])[perm],
        timestamps=[ts_norm_only[i] for i in perm],
        continuity_groups=np.array(["SWAT15_CG_02", "SWAT15_CG_03", "SWAT15_CG_03", "SWAT15_CG_03"])[perm],
    )
    assert res_unsorted == res_cg_cut

    # 4. Episode spanning multiple continuity groups fails closed
    with pytest.raises(ValueError, match="spans multiple continuity groups"):
        evaluate_swat2015_episode_and_alarm_metrics(
            y_true=np.array([1, 1]),
            y_pred=np.array([1, 1]),
            episode_ids=np.array(["EP_BAD", "EP_BAD"]),
            timestamps=ts_att_only[:2],
            continuity_groups=np.array(["CG_1", "CG_2"]),
        )


def test_audit_development_cross_group_duplicates() -> None:
    """Verify read-only development cross-group duplicate detection without dropping rows."""
    from ml_extension.data.swat2015_pipeline import audit_development_cross_group_duplicates

    df_dev = pd.DataFrame({
        "sample_id": ["s1", "s2", "s3", "s4"],
        "physical_fingerprint": ["fp_cross", "fp_cross", "fp_same_cg", "fp_same_cg"],
        "continuity_group": ["CG_1", "CG_2", "CG_1", "CG_1"],
        "binary_label": [0, 1, 0, 0],
        "attack_episode_id": ["None", "EP_01", "None", "None"],
        "normalized_timestamp": pd.date_range("2015-12-28 10:00:00", periods=4, freq="1s"),
    })
    cross_df, summary = audit_development_cross_group_duplicates(df_dev)
    assert summary["observations_removed"] == 0
    assert summary["within_development_duplicate_fingerprint_groups"] == 2
    assert summary["cross_group_duplicate_fingerprint_groups"] == 1
    assert summary["cross_group_duplicate_rows"] == 2
    assert summary["cross_group_conflicting_label_groups"] == 1
    assert len(cross_df) == 1
    assert cross_df.iloc[0]["physical_fingerprint"] == "fp_cross"


def test_hardened_loader_whitelist_hashes_1to1_join_and_fold_feasibility(tmp_path: Path) -> None:
    """Verify fail-closed loader checks: whitelist, hash tampering, non-1:1 join, and fold validation."""
    from ml_extension.models.evaluation import validate_fold_map
    from ml_extension.utils.hashing import compute_canonical_content_hash, compute_split_content_hash, sha256_file

    # Build minimal hardened canonical + split fixture in tmp_path
    strat = "test_strat"
    canon_dir = tmp_path / "canonical"
    man_dir = tmp_path / "manifests"
    splits_dir = tmp_path / "splits" / strat
    for d in (canon_dir, man_dir, splits_dir):
        d.mkdir(parents=True, exist_ok=True)

    df_canon = pd.DataFrame({
        "sample_id": ["id1", "id2", "id3", "id4", "id5", "id6", "id7"],
        "FIT101": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "binary_label": [0, 1, 0, 1, 0, 1, 0],
        "model_eligible": [True] * 7,
    })
    c_path = canon_dir / "canon.parquet"
    df_canon.to_parquet(c_path, index=False)

    pd.DataFrame([{
        "feature_name": "FIT101",
        "semantic_type": "physical_continuous",
        "exclusion_reason": "None",
        "allowed_as_model_feature": True,
        "mutability": "spoofable",
    }]).to_csv(man_dir / "feature_schema.csv", index=False)

    df_split = pd.DataFrame({
        "sample_id": ["id1", "id2", "id3", "id4", "id5", "id6", "id7"],
        "continuity_group": ["CG1", "CG1", "CG2", "CG2", "CG3", "CG3", "CG4"],
        "partition": ["development"] * 6 + ["final_test"],
        "split_strategy": [strat] * 7,
        "split_version": ["v1"] * 7,
        "model_eligible": [True] * 7,
    })
    s_path = splits_dir / "canonical_split.csv"
    df_split.to_csv(s_path, index=False)

    manifest = {
        "canonical_dataset": {
            "total_observations": 7,
            "canonical_byte_hash": sha256_file(c_path),
            "canonical_content_hash": compute_canonical_content_hash(df_canon),
        },
        "candidate_splits": {
            strat: {"split_content_hash": compute_split_content_hash(df_split)}
        },
    }
    m_path = tmp_path / "splits" / "selected_split_manifest.json"
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    data_cfg = {
        "features": {"audit_metadata": [], "direct_leakage": [], "potentially_indirect_leakage": [], "ambiguous_audit_only": []},
        "splitting": {"candidate_strategies": [strat]},
        "output": {
            "canonical_dir": str(canon_dir),
            "canonical_filename": "canon.parquet",
            "manifests_dir": str(man_dir),
            "splits_dir": str(tmp_path / "splits"),
        },
    }
    model_cfg = {"excluded_physical_features": []}

    # Partition whitelist hardening
    with pytest.raises(ValueError, match="not a string"):
        load_and_verify_dataset(data_cfg, model_cfg, strategy=strat, allowed_partitions="development")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported partition"):
        load_and_verify_dataset(data_cfg, model_cfg, strategy=strat, allowed_partitions=("unknown_part",))
    with pytest.raises(FinalTestAccessError):
        load_and_verify_dataset(data_cfg, model_cfg, strategy=strat, allowed_partitions=("final_test",))

    # Corrupt canonical byte hash -> ValueError
    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["canonical_dataset"]["canonical_byte_hash"] = "0" * 64
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(bad_manifest, f)
    with pytest.raises(ValueError, match="byte hash mismatch"):
        load_and_verify_dataset(data_cfg, model_cfg, strategy=strat, allowed_partitions=("development",))

    # Restore good manifest, then corrupt split with duplicate sample_id (maintaining hash) -> 1:1 join failure
    df_split_dup = df_split.copy()
    df_split_dup.loc[6, "sample_id"] = "id1"
    df_split_dup.to_csv(s_path, index=False)
    manifest["candidate_splits"][strat]["split_content_hash"] = compute_split_content_hash(df_split_dup)
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    with pytest.raises(ValueError, match="duplicate sample_id"):
        load_and_verify_dataset(data_cfg, model_cfg, strategy=strat, allowed_partitions=("development",))

    # Fold validation: phantom CG & zero normal rows in a fold raise ValueError
    with pytest.raises(ValueError, match="unknown or non-development continuity group"):
        validate_fold_map(
            {1: ["CG1", "PHANTOM"], 2: ["CG2"], 3: ["CG3"]},
            pd.Series(["CG1", "CG1", "CG2", "CG2", "CG3", "CG3"]),
            pd.Series([0, 1, 0, 1, 0, 1]),
        )
    with pytest.raises(ValueError, match="no normal rows"):
        validate_fold_map(
            {1: ["CG1"], 2: ["CG2"], 3: ["CG3"]},
            pd.Series(["CG1", "CG1", "CG2", "CG2", "CG3", "CG3"]),
            pd.Series([1, 1, 0, 1, 0, 1]),
        )


def test_milestone3_2c_config_workload_and_retrospective_helpers() -> None:
    """Verify Milestone 3.2C config guardrails (no Transformer/refinement, 229 nominal fits) and helpers."""
    from ml_extension.models.milestone3_2_swat2015_benchmark import (
        compute_prevalence_baselines,
        compute_retrospective_roc_recall_at_fpr,
    )

    m32c_cfg_path = PROJECT_ROOT / "configs" / "milestone_3_2_swat2015.yaml"
    with open(m32c_cfg_path, encoding="utf-8") as f:
        m_cfg = yaml.safe_load(f)

    assert m_cfg["feature_configs"] == ["full_51_physical"]
    assert m_cfg["active_classifiers"] == ["LogReg", "DT", "RF", "XGB"]
    assert m_cfg["enable_transformer"] is False
    assert m_cfg["generate_plots"] is False
    assert m_cfg["preprocessing"]["correlation_filtering_enabled"] is False
    assert m_cfg["expected_workload"]["total_nominal_fits"] == 229

    y_true = np.array([0] * 95 + [1] * 5)
    y_prob = np.linspace(0.01, 0.99, 100)
    retro = compute_retrospective_roc_recall_at_fpr(y_true, y_prob)
    assert set(retro.keys()) == {
        "retrospective_roc_recall_at_fpr_0_1pct",
        "retrospective_roc_recall_at_fpr_1_0pct",
        "retrospective_roc_recall_at_fpr_5_0pct",
    }
    assert retro["retrospective_roc_recall_at_fpr_5_0pct"] == pytest.approx(1.0)

    base = compute_prevalence_baselines(y_true, seed=42)
    assert base["ap_prevalence_baseline"] == pytest.approx(0.05)
    assert base["always_attack_f1_baseline"] == pytest.approx(2.0 * 0.05 / 1.05)
    assert base["always_normal_f1_baseline"] == 0.0


def test_milestone3_2d_config_pearson_order_and_statistical_strategy_label(tmp_path: Path) -> None:
    """Verify M3.2D config, exact Pearson |r| > 0.98 preprocessing order, and SWaT statistical protocol label."""
    from ml_extension.models.preprocessing import FoldLocalPreprocessor
    from ml_extension.models.statistical_analysis import audit_chronological_grouped_assumptions

    m32d_cfg_path = PROJECT_ROOT / "configs" / "milestone_3_2d_swat2015.yaml"
    with open(m32d_cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["feature_configs"] == ["full_physical", "refined_physical"]
    assert cfg["active_classifiers"] == ["LogReg", "DT", "RF", "XGB"]
    assert cfg["enable_transformer"] is True
    assert cfg["refit_transformer_on_full_train"] is True
    assert cfg["generate_plots"] is False
    assert cfg["preprocessing"]["correlation_method"] == "pearson"
    assert cfg["preprocessing"]["correlation_threshold"] == pytest.approx(0.98)
    assert cfg["expected_workload"]["total_new_nominal_fits"] == 351

    rng = np.random.default_rng(7)
    base_col = rng.normal(10.0, 2.0, size=60)
    df_synth = pd.DataFrame({
        "A_sensor": base_col,
        "B_corr_sensor": base_col * 3.0 + 1.0,  # exact |r| = 1.0 > 0.98, drops B_corr_sensor alphabetically
        "C_indep": rng.normal(0.0, 1.0, size=60),
        "Z_const": np.ones(60),
    })
    prep_full = FoldLocalPreprocessor(
        feature_config="full_physical", correlation_threshold=0.98, correlation_method="pearson"
    ).fit(df_synth)
    prep_ref = FoldLocalPreprocessor(
        feature_config="refined_physical", correlation_threshold=0.98, correlation_method="pearson"
    ).fit(df_synth)

    assert prep_full.dropped_constant_cols_ == ["Z_const"]
    assert prep_full.dropped_correlated_cols_ == []
    assert prep_full.retained_features_ == ["A_sensor", "B_corr_sensor", "C_indep"]

    assert prep_ref.dropped_constant_cols_ == ["Z_const"]
    assert prep_ref.dropped_correlated_cols_ == ["B_corr_sensor"]
    assert prep_ref.retained_features_ == ["A_sensor", "C_indep"]

    audit_swat = audit_chronological_grouped_assumptions(
        [100, 100, 100], [20, 30, 25], [5, 10, 8], strategy_label="swat2015_s1_chronological_grouped"
    )
    assert audit_swat["protocol"] == "swat2015_s1_chronological_grouped"
    assert audit_swat["p_values_computed"] is False

    audit_ciss = audit_chronological_grouped_assumptions([100, 100, 100], [20, 30, 25], [5, 10, 8])
    assert audit_ciss["protocol"] == "chronological_grouped_v2"


def test_m32d_reuse_fail_closed_and_time_gap_fa_event(tmp_path: Path) -> None:
    """Verify M3.2C reuse hash guards fail closed and 82s logging gaps split false-alarm events."""
    from ml_extension.models.milestone3_2d_swat2015_benchmark import verify_and_reuse_m32c_candidate

    # 82s normal-operation timestamp gap within one continuity group splits adjacent FPs into 2 events
    ts_gap = [
        pd.Timestamp("2015-12-31 21:00:35"),
        pd.Timestamp("2015-12-31 21:00:36"),
        pd.Timestamp("2015-12-31 21:01:58"),
    ]
    ep_gap = evaluate_swat2015_episode_and_alarm_metrics(
        y_true=np.array([0, 0, 0]),
        y_pred=np.array([1, 1, 1]),
        episode_ids=np.array(["None", "None", "None"]),
        timestamps=ts_gap,
        continuity_groups=np.array(["SWAT15_CG_06"] * 3),
    )
    assert ep_gap["false_positive_points"] == 3
    assert ep_gap["contiguous_false_alarm_events"] == 2

    # Missing M3.2C directory fails closed
    with pytest.raises(FileNotFoundError, match="Cannot reuse M3.2C"):
        verify_and_reuse_m32c_candidate(
            m32c_dir=tmp_path / "missing_m32c",
            source_fc="full_51_physical",
            target_fc="full_physical",
            classifier_name="LogReg",
            out_dir=tmp_path / "out",
            expected_canon_sha256="a" * 64,
            expected_split_sha256="b" * 64,
            expected_dev_sids=np.array(["s1"]),
            expected_val_sids=np.array(["v1"]),
            fold_map={1: ["CG1"], 2: ["CG2"]},
        )


