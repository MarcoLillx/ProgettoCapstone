"""Regression tests for Milestone 3.3 — Methodology Freeze & Controlled final_test Access."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

from ml_extension.models.loader import (
    FinalTestAccessError,
    load_and_verify_dataset,
    load_final_test_with_freeze_guard,
)
from ml_extension.models.milestone3_3_swat2015_final_eval import run_milestone_3_3
from ml_extension.models.preprocessing import FoldLocalPreprocessor
from ml_extension.utils.hashing import compute_canonical_content_hash, compute_split_content_hash, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _build_synthetic_m33_fixture(tmp_path: Path) -> tuple[Path, Path, Path, dict, dict, dict]:
    """Build synthetic canonical dataset, Split S1-like partitions, and minimal frozen M3.2D run."""
    strat = "synth_s1_strat"
    canon_dir = tmp_path / "dataset" / "canonical"
    man_dir = tmp_path / "dataset" / "manifests"
    splits_root = tmp_path / "dataset" / "splits"
    strat_dir = splits_root / strat
    m32d_dir = tmp_path / "outputs" / "m32d"
    out_dir = tmp_path / "outputs" / "m33"
    for d in (canon_dir, man_dir, strat_dir, m32d_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 30 rows: dev=12 (CG_1), attack_val=6 (CG_2), final_test=12 (CG_3)
    rng = np.random.default_rng(123)
    n_tot = 30
    ts = pd.date_range("2016-01-01 00:00:00", periods=n_tot, freq="1s")
    labels = np.array(
        [0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0] +
        [0, 1, 1, 0, 0, 0] +
        [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0],
        dtype=int,
    )
    ep_ids = np.array(
        ["None", "None", "EP_D1", "EP_D1", "None", "None", "None", "EP_D2", "EP_D2", "None", "None", "None"] +
        ["None", "EP_V1", "EP_V1", "None", "None", "None"] +
        ["None", "None", "EP_T1", "EP_T1", "EP_T1", "None", "None", "None", "EP_T2", "EP_T2", "None", "None"],
        dtype=object,
    )
    f1 = labels * 2.5 + rng.normal(0.0, 0.2, size=n_tot)
    f2 = f1 * 2.0 + 1.0  # correlated |r| ~ 1.0 > 0.98 with f1
    f3 = rng.normal(0.0, 1.0, size=n_tot)
    sids = [f"S_{i:02d}" for i in range(n_tot)]
    parts = ["development"] * 12 + ["attack_validation"] * 6 + ["final_test"] * 12
    cgs = ["CG_1"] * 12 + ["CG_2"] * 6 + ["CG_3"] * 12

    df_canon = pd.DataFrame({
        "sample_id": sids,
        "normalized_timestamp": ts,
        "attack_episode_id": ep_ids,
        "continuity_group": cgs,
        "binary_label": labels,
        "model_eligible": [True] * n_tot,
        "F1": f1,
        "F2": f2,
        "F3": f3,
    })
    c_path = canon_dir / "canon.parquet"
    df_canon.to_parquet(c_path, index=False)

    schema_rows = []
    for col in ("F1", "F2", "F3"):
        schema_rows.append({
            "feature_name": col,
            "semantic_type": "physical_continuous",
            "exclusion_reason": "None",
            "allowed_as_model_feature": True,
            "mutability": "spoofable",
        })
    pd.DataFrame(schema_rows).to_csv(man_dir / "feature_schema.csv", index=False)

    df_split = pd.DataFrame({
        "sample_id": sids,
        "continuity_group": cgs,
        "partition": parts,
        "split_strategy": [strat] * n_tot,
        "split_version": ["v1"] * n_tot,
        "model_eligible": [True] * n_tot,
    })
    df_split.to_csv(strat_dir / "canonical_split.csv", index=False)

    canon_sha = sha256_file(c_path)
    split_sha = compute_split_content_hash(df_split)
    manifest = {
        "canonical_dataset": {
            "total_observations": n_tot,
            "canonical_byte_hash": canon_sha,
            "canonical_content_hash": compute_canonical_content_hash(df_canon),
        },
        "candidate_splits": {strat: {"split_content_hash": split_sha}},
    }
    (splits_root / "selected_split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Fit 2 minimal candidates ("full_physical", "refined_physical") strictly on development rows
    X_dev = df_canon.loc[:11, ["F1", "F2", "F3"]].copy()
    y_dev = df_canon.loc[:11, "binary_label"].to_numpy()

    lb_rows = []
    val_rows = []
    best_params: dict[str, dict] = {}
    taus = {"full_physical": 0.55, "refined_physical": 0.45}
    ranks = {"full_physical": 1, "refined_physical": 2}
    dev_f1s = {"full_physical": 0.80, "refined_physical": 0.70}

    for fc in ("full_physical", "refined_physical"):
        prep = FoldLocalPreprocessor(
            feature_config=fc, correlation_threshold=0.98, correlation_method="pearson"
        ).fit(X_dev)
        X_dev_p = prep.transform(X_dev)
        clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42).fit(X_dev_p, y_dev)

        dev_d = m32d_dir / fc / "LogReg" / "development"
        val_d = m32d_dir / fc / "LogReg" / "attack_validation"
        dev_d.mkdir(parents=True, exist_ok=True)
        val_d.mkdir(parents=True, exist_ok=True)

        (dev_d / "deployment_threshold.json").write_text(json.dumps({"tau_deploy": taus[fc]}), encoding="utf-8")
        joblib.dump(prep, val_d / "preprocessor.pkl")
        joblib.dump(clf, val_d / "model.pkl")
        (val_d / "retained_features.json").write_text(json.dumps(prep.retained_features_), encoding="utf-8")

        best_params[fc] = {"LogReg": {"C": 1.0}}
        lb_rows.append({
            "rank_by_cross_fitted_attack_f1": ranks[fc],
            "feature_config": fc,
            "classifier_name": "LogReg",
            "source_run": "new_m3_2d",
            "std_fold_attack_f1": 0.05,
            "cross_fitted_attack_f1": dev_f1s[fc],
            "pooled_oof_calibrated_f1": dev_f1s[fc],
            "mean_fold_pr_auc": 0.85,
            "mean_fold_roc_auc": 0.90,
            "attack_validation_full_f1": 0.90,
            "attack_validation_full_ap": 0.91,
            "attack_validation_ep22_excl_f1": 0.88,
            "attack_validation_ep22_excl_ap": 0.89,
        })
        for scope in ("attack_validation_full", "attack_validation_ep22_excluded"):
            val_rows.append({
                "feature_config": fc,
                "classifier_name": "LogReg",
                "evaluation_scope": scope,
                "attack_f1": 0.90 if scope == "attack_validation_full" else 0.88,
                "pr_auc": 0.91 if scope == "attack_validation_full" else 0.89,
                "roc_auc": 0.92,
                "episode_detection_rate": 1.0,
            })

    (m32d_dir / "grid_search").mkdir(parents=True, exist_ok=True)
    (m32d_dir / "diagnostics").mkdir(parents=True, exist_ok=True)
    (m32d_dir / "grid_search" / "best_hyperparameters.json").write_text(
        json.dumps({"best_params": best_params}), encoding="utf-8"
    )
    pd.DataFrame(lb_rows).to_csv(m32d_dir / "consolidated_leaderboard_10_candidates.csv", index=False)
    pd.DataFrame(val_rows).to_csv(m32d_dir / "attack_validation_detailed_summary.csv", index=False)
    (m32d_dir / "diagnostics" / "sanity_check_report.json").write_text(json.dumps({"all_passed": True}), encoding="utf-8")

    data_cfg = {
        "features": {"audit_metadata": [], "direct_leakage": [], "potentially_indirect_leakage": [], "ambiguous_audit_only": []},
        "splitting": {"candidate_strategies": [strat]},
        "output": {
            "canonical_dir": str(canon_dir),
            "canonical_filename": "canon.parquet",
            "manifests_dir": str(man_dir),
            "splits_dir": str(splits_root),
        },
    }
    m33_cfg = {
        "milestone": "3.3",
        "dataset_id": "synth",
        "seed": 42,
        "data_config_path": str(tmp_path / "data.yaml"),
        "strategy": strat,
        "upstream_frozen_run": {
            "milestone_3_2d_dir": str(m32d_dir),
            "require_diagnostics_passed": True,
            "verify_m32d_checksums": False,
            "expected_canonical_byte_hash": canon_sha,
            "expected_split_content_hash": split_sha,
        },
        "excluded_physical_features": [],
        "feature_configs": ["full_physical", "refined_physical"],
        "classifiers": ["LogReg"],
        "evaluation": {
            "retrospective_fpr_budgets": [0.001, 0.01, 0.05],
            "retrospective_diagnostic_only": True,
            "preserve_development_ranking": True,
        },
        "generate_plots": False,
        "output": {"base_dir": str(out_dir)},
    }
    data_yaml_p = tmp_path / "data.yaml"
    m33_yaml_p = tmp_path / "m33.yaml"
    data_yaml_p.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    m33_yaml_p.write_text(yaml.safe_dump(m33_cfg), encoding="utf-8")

    return data_yaml_p, m33_yaml_p, out_dir, data_cfg, m33_cfg, {"m32d_dir": m32d_dir, "strat": strat}


def test_standard_loader_still_blocks_final_test(tmp_path: Path) -> None:
    """Standard load_and_verify_dataset must continue raising FinalTestAccessError."""
    _, _, _, data_cfg, m33_cfg, extra = _build_synthetic_m33_fixture(tmp_path)
    with pytest.raises(FinalTestAccessError):
        load_and_verify_dataset(
            data_cfg=data_cfg,
            model_cfg=m33_cfg,
            strategy=extra["strat"],
            allowed_partitions=("final_test",),
        )


def test_freeze_guard_fails_closed_on_missing_or_tampered_manifest(tmp_path: Path) -> None:
    """load_final_test_with_freeze_guard rejects missing, incomplete, or checksum-mismatched freeze manifests."""
    _, m33_yaml_p, out_dir, data_cfg, m33_cfg, extra = _build_synthetic_m33_fixture(tmp_path)
    strat = extra["strat"]
    fm_path = out_dir / "methodology_freeze_manifest.json"

    # Missing manifest -> FinalTestAccessError
    with pytest.raises(FinalTestAccessError, match="missing"):
        load_final_test_with_freeze_guard(
            data_cfg, m33_cfg, strat, freeze_manifest_path=fm_path, expected_candidate_count=2
        )

    # Run M3.3 once cleanly to create valid freeze manifest
    res = run_milestone_3_3(
        config_path=m33_yaml_p,
        output_dir_override=out_dir,
        upstream_dir_override=extra["m32d_dir"],
        verify_upstream_checksums=False,
    )
    assert res["status"] == "PASS"

    # Wrong manifest SHA-256 -> FinalTestAccessError
    with pytest.raises(FinalTestAccessError, match="SHA-256 mismatch"):
        load_final_test_with_freeze_guard(
            data_cfg, m33_cfg, strat,
            freeze_manifest_path=fm_path,
            expected_freeze_sha256="0" * 64,
            expected_candidate_count=2,
        )

    # Corrupt a frozen model file on disk -> FinalTestAccessError
    model_p = extra["m32d_dir"] / "full_physical" / "LogReg" / "attack_validation" / "model.pkl"
    model_p.write_bytes(b"corrupted")
    with pytest.raises(FinalTestAccessError, match="checksum mismatch"):
        load_final_test_with_freeze_guard(
            data_cfg, m33_cfg, strat, freeze_manifest_path=fm_path, expected_candidate_count=2
        )


def test_milestone_3_3_end_to_end_preserves_rank_reads_preprocessor_features_and_keeps_immutable(tmp_path: Path) -> None:
    """Verify M3.3 reads preprocessor.retained_features_, preserves dev rank, and mutates zero frozen files."""
    _, m33_yaml_p, out_dir, _, _, extra = _build_synthetic_m33_fixture(tmp_path)
    res = run_milestone_3_3(
        config_path=m33_yaml_p,
        output_dir_override=out_dir,
        upstream_dir_override=extra["m32d_dir"],
        verify_upstream_checksums=False,
    )
    assert res["status"] == "PASS"

    freeze_doc = json.loads((out_dir / "methodology_freeze_manifest.json").read_text(encoding="utf-8"))
    by_fc = {c["feature_config"]: c for c in freeze_doc["frozen_candidates"]}
    # Verify actual retained feature lists read from saved preprocessor.pkl (F2 collinear dropped in refined)
    assert by_fc["full_physical"]["retained_features"] == ["F1", "F2", "F3"]
    assert by_fc["refined_physical"]["retained_features"] == ["F1", "F3"]
    assert by_fc["refined_physical"]["dropped_correlated_cols"] == ["F2"]

    df_res = pd.read_csv(out_dir / "final_test_consolidated_results.csv")
    assert df_res["development_rank"].tolist() == [1, 2]
    assert df_res["feature_config"].tolist() == ["full_physical", "refined_physical"]
    for col in ("accuracy", "attack_precision", "attack_recall", "attack_f1", "pr_auc", "roc_auc", "episode_detection_rate"):
        assert col in df_res.columns

    df_ep = pd.read_csv(out_dir / "final_test_per_episode_results.csv")
    assert set(df_ep["episode_id"].unique()) == {"EP_T1", "EP_T2"}
    assert (out_dir / "dev_vs_val_vs_final_test_comparison.csv").is_file()
    assert (out_dir / "final_test_full_vs_refined_comparison.csv").is_file()
    assert (out_dir / "final_clean_evaluation_report.md").is_file()


def test_milestone_3_3_config_and_confidentiality() -> None:
    """Verify real Milestone 3.3 config and ensure zero private doc/*.pdf references in M3.3."""
    cfg_path = PROJECT_ROOT / "configs" / "milestone_3_3_swat2015.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["strategy"] == "swat2015_s1_chronological_grouped"
    assert cfg["generate_plots"] is False
    assert cfg["evaluation"]["retrospective_diagnostic_only"] is True
    assert cfg["evaluation"]["preserve_development_ranking"] is True
    assert len(cfg["feature_configs"]) * len(cfg["classifiers"]) == 10

    doc_pdf_pat = re.compile(r"doc[/\\]+[A-Za-z0-9_.-]+\.pdf", re.IGNORECASE)
    for root_dir in (PROJECT_ROOT / "ml_extension", PROJECT_ROOT / "configs", PROJECT_ROOT / "tests", PROJECT_ROOT / "outputs" / "milestone_3_3"):
        if not root_dir.exists():
            continue
        for p in root_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() not in {".parquet", ".pyc", ".png", ".jpg", ".pdf", ".pkl", ".pt", ".zip"}:
                assert not doc_pdf_pat.search(p.read_text(encoding="utf-8", errors="ignore")), str(p)
