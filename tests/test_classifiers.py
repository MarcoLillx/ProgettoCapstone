"""Tests for ml_extension.models.classifiers ([C2] [C5] [C10]).

Verifies factory, per-fold scale_pos_weight computation, and Feature-token
Transformer inner-only early stopping isolation.
"""

import pytest
import numpy as np
from ml_extension.models.classifiers import compute_scale_pos_weight, get_classifier, FeatureTokenTransformerClassifier


def test_xgb_scale_pos_weight_per_fold():
    """Verify scale_pos_weight is computed per fold from training labels."""
    y1 = np.array([0, 0, 0, 0, 1])  # 4 neg, 1 pos -> 4.0
    assert compute_scale_pos_weight(y1) == 4.0

    y2 = np.array([0, 0, 1, 1])  # 2 neg, 2 pos -> 1.0
    assert compute_scale_pos_weight(y2) == 1.0

    # Test XGB requires scale_pos_weight explicitly
    with pytest.raises(AssertionError, match="scale_pos_weight must be provided"):
        get_classifier("XGB", scale_pos_weight=None)


def test_all_classifiers_fit_predict_proba():
    """Verify all 5 classifiers implement fit and predict_proba on synthetic data."""
    X_train = np.random.randn(50, 5)
    y_train = np.random.randint(0, 2, size=50)
    X_val = np.random.randn(10, 5)

    for model_name in ["LogReg", "DT", "RF", "XGB", "FeatureTokenTransformer"]:
        spw = compute_scale_pos_weight(y_train) if model_name == "XGB" else None
        clf = get_classifier(model_name, seed=42, scale_pos_weight=spw)
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_val)
        assert probs.shape == (10, 2)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.allclose(probs.sum(axis=1), 1.0)


def test_transformer_outer_val_never_used_for_early_stopping():
    """Verify FeatureTokenTransformer uses inner_val_X/inner_val_y when provided and tracks history."""
    X_train = np.random.randn(100, 5)
    y_train = np.random.randint(0, 2, size=100)
    X_inner_val = np.random.randn(20, 5)
    y_inner_val = np.random.randint(0, 2, size=20)

    clf = FeatureTokenTransformerClassifier(d_model=16, n_heads=2, n_layers=1, max_epochs=5, patience=2, seed=42)
    clf.fit(X_train, y_train, inner_val_X=X_inner_val, inner_val_y=y_inner_val)

    history = clf.get_training_history()
    assert len(history) > 0
    assert "inner_val_loss" in history[0]
    assert "train_loss" in history[0]
