"""Tests for ml_extension.models.preprocessing ([C4] [C10]).

Verifies sentinel conversion, unexpected non-numeric raising, all-nonfinite removal,
and deterministic Spearman correlation filtering without validation leakage.
"""

import pytest
import numpy as np
import pandas as pd
from ml_extension.models.preprocessing import FoldLocalPreprocessor, UnexpectedNonNumericError


def test_preprocessing_statistics_contain_only_training_rows():
    """Verify imputer medians and scaler params depend strictly on X_train."""
    df_train = pd.DataFrame({
        "FIT101": [10.0, 20.0, 30.0],
        "LIT101": [5.0, 15.0, 25.0],
    })
    df_val = pd.DataFrame({
        "FIT101": [1000.0, 2000.0],  # Huge numbers should not affect training stats
        "LIT101": [-500.0, -100.0],
    })
    prep = FoldLocalPreprocessor(feature_config="full_physical")
    prep.fit(df_train)
    
    assert prep.imputer_medians_["FIT101"] == 20.0
    assert prep.imputer_medians_["LIT101"] == 15.0
    assert np.isclose(prep.scaler_.mean_[0], 20.0)
    assert np.isclose(prep.scaler_.mean_[1], 15.0)


def test_sentinel_conversion_and_unexpected_non_numeric_raise():
    """Verify configured sentinels convert to NaN, but unexpected strings raise UnexpectedNonNumericError."""
    df_good = pd.DataFrame({
        "FIT101": [1.0, 5.0, "None", "NaN"],
    })
    prep = FoldLocalPreprocessor()
    prep.fit(df_good)
    assert prep.imputer_medians_["FIT101"] == 3.0
    assert "FIT101" in prep.retained_features_

    df_bad = pd.DataFrame({
        "FIT101": [1.0, "CORRUPTED_STRING", "2.0"],
    })
    with pytest.raises(UnexpectedNonNumericError, match="unexpected non-numeric strings"):
        prep.fit(df_bad)


def test_allnonfinite_columns_dropped_before_imputation():
    """Verify columns with only NaN/inf in training are dropped from both train and val."""
    df_train = pd.DataFrame({
        "FIT101": [1.0, 2.0, 3.0],
        "ALL_NAN": [np.nan, np.nan, np.nan],
    })
    df_val = pd.DataFrame({
        "FIT101": [4.0, 5.0],
        "ALL_NAN": [10.0, 20.0],  # Valid in val, but dropped because all-nan in train
    })
    prep = FoldLocalPreprocessor()
    prep.fit(df_train)
    assert "ALL_NAN" in prep.dropped_allnonfinite_cols_
    assert "ALL_NAN" not in prep.retained_features_
    
    val_trans = prep.transform(df_val)
    assert val_trans.shape[1] == 1


def test_correlation_filtering_deterministic_spearman():
    """Verify deterministic higher alphabetical index removal on highly correlated pairs."""
    # Create two identical features A_feat and Z_feat
    df_train = pd.DataFrame({
        "Z_feat": [1.0, 2.0, 3.0, 4.0, 5.0],
        "A_feat": [1.0, 2.0, 3.0, 4.0, 5.0],
        "Other": [10.0, -5.0, 3.0, 1.0, 0.0],
    })
    # Since Z_feat > A_feat alphabetically, Z_feat should be dropped deterministically
    prep = FoldLocalPreprocessor(feature_config="refined_physical", correlation_threshold=0.95, correlation_method="spearman")
    prep.fit(df_train)
    assert "Z_feat" in prep.dropped_correlated_cols_
    assert "A_feat" in prep.retained_features_
    assert "Z_feat" not in prep.retained_features_
