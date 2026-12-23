"""Tests for ml_extension.models.evaluation ([C1] [C2] [C7] [C8] [C9] [C10]).

Verifies:
- Phase 1 creates exactly one OOF prediction per development sample.
- Malformed fold maps are rejected (k_folds < 3, shared CGs, incomplete coverage, empty folds, no attack rows).
- Phase 2 uses the supplied frozen tau_deploy and does not recalibrate on attack_validation.
"""

import pytest
import numpy as np
import pandas as pd
from ml_extension.models.evaluation import (
    evaluate_candidate_phase_1,
    evaluate_candidate_phase_2,
    validate_fold_map,
)


@pytest.fixture
def synthetic_dev_data():
    """Create synthetic development dataset with 3 continuity groups and binary labels."""
    np.random.seed(42)
    n = 60
    X_dev = pd.DataFrame({
        f"P10{i}": np.random.randn(n) for i in range(1, 6)
    })
    # Ensure every CG has both 0 and 1 labels
    cgs = ["CG_A"] * 20 + ["CG_B"] * 20 + ["CG_C"] * 20
    continuity_group_dev = pd.Series(cgs)
    sample_id_dev = pd.Series([f"sample_{i}" for i in range(n)])
    
    y_list = []
    for _ in range(3):
        y_list.extend([0] * 15 + [1] * 5)
    y_dev = pd.Series(y_list)

    fold_map = {
        1: ["CG_A"],
        2: ["CG_B"],
        3: ["CG_C"],
    }
    return X_dev, y_dev, continuity_group_dev, sample_id_dev, fold_map


def test_validate_fold_map_rejections(synthetic_dev_data):
    """Verify malformed fold maps are rejected with clear ValueError."""
    _, y_dev, continuity_group_dev, _, valid_fold_map = synthetic_dev_data

    # 1. k_folds < 3
    with pytest.raises(ValueError, match="k_folds must be >= 3"):
        validate_fold_map({1: ["CG_A"], 2: ["CG_B"]}, continuity_group_dev, y_dev)

    # 2. Empty validation fold
    with pytest.raises(ValueError, match="has no continuity groups defined"):
        validate_fold_map({1: ["CG_A"], 2: [], 3: ["CG_B", "CG_C"]}, continuity_group_dev, y_dev)

    # 3. Shared continuity group between outer train and outer validation
    with pytest.raises(ValueError, match="shares continuity groups between outer train and outer validation"):
        validate_fold_map({1: ["CG_A", "CG_B"], 2: ["CG_B"], 3: ["CG_C"]}, continuity_group_dev, y_dev)

    # 4. Incomplete development coverage (union of val folds != full dev partition)
    # Give fold 3 a dummy group with 1 sample not in CG_A, CG_B, or CG_C
    cg_missing = continuity_group_dev.copy()
    cg_missing.iloc[0] = "CG_D"
    with pytest.raises(ValueError, match="The union of validation folds does not equal the full development partition"):
        validate_fold_map(valid_fold_map, cg_missing, y_dev)

    # 6. No attack rows in validation fold
    y_no_attack_c = y_dev.copy()
    y_no_attack_c[continuity_group_dev == "CG_C"] = 0
    with pytest.raises(ValueError, match="Outer validation fold 3 has no attack rows"):
        validate_fold_map(valid_fold_map, continuity_group_dev, y_no_attack_c)

    # 7. No attack rows in training fold
    y_train_no_attack = y_dev.copy()
    y_train_no_attack[continuity_group_dev.isin(["CG_B", "CG_C"])] = 0
    with pytest.raises(ValueError, match="Outer training fold 1 has no attack rows"):
        validate_fold_map(valid_fold_map, continuity_group_dev, y_train_no_attack)


def test_phase_1_creates_exactly_one_oof_prediction_per_dev_sample(synthetic_dev_data):
    """Verify Phase 1 generates exactly one complete OOF prediction (no NaNs) for every development sample."""
    X_dev, y_dev, continuity_group_dev, sample_id_dev, fold_map = synthetic_dev_data

    model_cfg = {
        "seed": 42,
        "classifiers": {
            "LogReg": {"max_iter": 50}
        }
    }
    res = evaluate_candidate_phase_1(
        data_cfg={},
        model_cfg=model_cfg,
        feature_config="full_physical",
        classifier_name="LogReg",
        X_dev=X_dev,
        y_dev=y_dev,
        continuity_group_dev=continuity_group_dev,
        sample_id_dev=sample_id_dev,
        fold_map=fold_map,
    )

    df_oof = res["oof_predictions_df"]
    assert len(df_oof) == len(X_dev), "Must produce exactly one OOF prediction per development row."
    assert set(df_oof["sample_id"]) == set(sample_id_dev), "Every sample_id must appear exactly once in OOF."
    assert not df_oof["y_prob"].isna().any(), "No NaN probabilities allowed in final OOF predictions."
    assert "tau_deploy" in res
    assert 0.0 <= res["tau_deploy"] <= 1.0


def test_phase_2_uses_supplied_frozen_tau_and_does_not_recalibrate(synthetic_dev_data):
    """Verify Phase 2 strictly applies the frozen tau_deploy without recalibrating on attack_validation."""
    X_dev, y_dev, continuity_group_dev, sample_id_dev, _ = synthetic_dev_data

    # Create synthetic attack_validation data
    X_val = X_dev.iloc[:20].copy()
    y_val = y_dev.iloc[:20].copy()
    sample_id_val = sample_id_dev.iloc[:20].copy()
    continuity_group_val = pd.Series(["CG_VAL"] * 20)

    model_cfg = {
        "seed": 42,
        "classifiers": {
            "LogReg": {"max_iter": 50}
        }
    }
    frozen_tau = 0.123456

    res = evaluate_candidate_phase_2(
        data_cfg={},
        model_cfg=model_cfg,
        feature_config="full_physical",
        classifier_name="LogReg",
        tau_deploy=frozen_tau,
        X_dev=X_dev,
        y_dev=y_dev,
        X_val=X_val,
        y_val=y_val,
        sample_id_val=sample_id_val,
        continuity_group_val=continuity_group_val,
    )

    assert res["val_metrics"]["frozen_tau_deploy"] == frozen_tau, "Metrics must record exact frozen tau_deploy."
    df_preds = res["val_predictions_df"]
    expected_preds = (df_preds["y_prob"] >= frozen_tau).astype(int)
    assert np.array_equal(df_preds["y_pred"], expected_preds), "Predictions must be thresholded strictly at frozen tau_deploy."
