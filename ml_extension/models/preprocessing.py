"""Fold-local preprocessing pipeline with strengthened validation.

[C4] Converts only configured sentinels; raises on unexpected non-numeric strings;
     drops all-nonfinite training columns before imputation; fits imputation, constant
     removal, scaling and correlation filtering only on training; uses one explicit
     correlation method with deterministic removal rule.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class UnexpectedNonNumericError(Exception):
    """Raised when non-sentinel string values remain after numeric coercion."""
    pass


class FoldLocalPreprocessor:
    """Leakage-safe, fold-local preprocessing pipeline.

    All statistics (medians, scaler params, correlation matrix) are fitted
    exclusively on X_train. X_val is transformed using those statistics.

    Parameters
    ----------
    feature_config : str
        "full_physical" or "refined_physical". Correlation filtering is only
        active when feature_config == "refined_physical".
    correlation_threshold : float
        Maximum absolute correlation allowed between feature pairs (default 0.95).
    correlation_method : str
        Correlation method: "spearman" (default) or "pearson".
    missing_sentinels : sequence of str
        String values to treat as missing/NaN.
    raise_on_unexpected_non_numeric : bool
        If True, raise UnexpectedNonNumericError on non-sentinel strings.
    """

    def __init__(
        self,
        feature_config: str = "full_physical",
        correlation_threshold: float = 0.95,
        correlation_method: str = "spearman",
        missing_sentinels: Sequence[str] = ("", "None", "NaN", "nan", "none", "null"),
        raise_on_unexpected_non_numeric: bool = True,
    ):
        self.feature_config = feature_config
        self.correlation_threshold = correlation_threshold
        self.correlation_method = correlation_method
        self.missing_sentinels = set(missing_sentinels)
        self.raise_on_unexpected_non_numeric = raise_on_unexpected_non_numeric

        # Fitted state (populated during fit)
        self.dropped_allnonfinite_cols_: list[str] = []
        self.imputer_medians_: dict[str, float] = {}
        self.dropped_constant_cols_: list[str] = []
        self.scaler_: StandardScaler | None = None
        self.dropped_correlated_cols_: list[str] = []
        self.correlation_pairs_dropped_: list[tuple[str, str, float]] = []
        self.retained_features_: list[str] = []
        self._is_fitted = False

    def _coerce_sentinels_and_validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Step 1: Convert configured sentinels to NaN and validate numerics."""
        result = df.copy()
        for col in result.columns:
            # Convert sentinel strings to NaN
            if result[col].dtype == object or pd.api.types.is_string_dtype(result[col]):
                mask_sentinel = result[col].isin(self.missing_sentinels)
                result.loc[mask_sentinel, col] = np.nan

            # Attempt numeric coercion
            original = result[col].copy()
            result[col] = pd.to_numeric(result[col], errors="coerce")

            # Check for unexpected non-numeric strings
            if self.raise_on_unexpected_non_numeric:
                newly_nan = result[col].isna() & original.notna()
                # Filter out values that were already NaN or were sentinels
                if newly_nan.any():
                    bad_mask = newly_nan & ~original.isin(self.missing_sentinels)
                    if bad_mask.any():
                        bad_vals = original[bad_mask].unique()[:10]
                        bad_indices = original[bad_mask].index[:10].tolist()
                        raise UnexpectedNonNumericError(
                            f"Column '{col}' contains unexpected non-numeric strings "
                            f"(not in configured sentinels): {bad_vals.tolist()} "
                            f"at indices {bad_indices}"
                        )

        return result.astype(np.float64)

    def fit(self, X_train: pd.DataFrame) -> "FoldLocalPreprocessor":
        """Fit all preprocessing steps on training data only.

        Parameters
        ----------
        X_train : pd.DataFrame
            Training fold feature matrix.
        """
        # Step 1: Sentinel conversion and numeric validation
        X = self._coerce_sentinels_and_validate(X_train)

        # Step 2: Drop all-nonfinite training columns
        finite_mask = np.isfinite(X).any(axis=0)
        self.dropped_allnonfinite_cols_ = X.columns[~finite_mask].tolist()
        if self.dropped_allnonfinite_cols_:
            logger.info("Dropping %d all-nonfinite columns: %s",
                        len(self.dropped_allnonfinite_cols_), self.dropped_allnonfinite_cols_)
        X = X.loc[:, finite_mask]

        # Step 3: Fit imputation (column medians from training)
        self.imputer_medians_ = {}
        for col in X.columns:
            median_val = X[col].median()
            # If median is still NaN (all values NaN after dropping non-finite),
            # use 0.0 as fallback
            self.imputer_medians_[col] = float(median_val) if np.isfinite(median_val) else 0.0
        X = X.fillna(self.imputer_medians_)

        # Step 4: Constant feature removal
        variances = X.var(ddof=0)
        self.dropped_constant_cols_ = variances[variances == 0].index.tolist()
        if self.dropped_constant_cols_:
            logger.info("Dropping %d constant columns: %s",
                        len(self.dropped_constant_cols_), self.dropped_constant_cols_)
        X = X.drop(columns=self.dropped_constant_cols_)

        # Step 5: Fit StandardScaler
        self.retained_features_ = X.columns.tolist()
        if len(self.retained_features_) > 0:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(X)
        else:
            self.scaler_ = None

        # Step 6: Correlation filtering (only for refined_physical)
        self.dropped_correlated_cols_ = []
        self.correlation_pairs_dropped_ = []
        if self.feature_config == "refined_physical" and len(self.retained_features_) > 1 and self.scaler_ is not None:
            X_scaled = pd.DataFrame(
                self.scaler_.transform(X), columns=X.columns, index=X.index
            )
            corr_matrix = X_scaled.corr(method=self.correlation_method).abs()

            # Deterministic removal: drop higher alphabetical index
            cols_sorted = sorted(X.columns.tolist())
            to_drop = set()
            for i, c1 in enumerate(cols_sorted):
                if c1 in to_drop:
                    continue
                for c2 in cols_sorted[i + 1:]:
                    if c2 in to_drop:
                        continue
                    if c1 in corr_matrix.columns and c2 in corr_matrix.columns:
                        rho = corr_matrix.loc[c1, c2]
                        if rho > self.correlation_threshold:
                            # Drop higher alphabetical index = c2 (since sorted)
                            to_drop.add(c2)
                            self.correlation_pairs_dropped_.append((c1, c2, float(rho)))

            self.dropped_correlated_cols_ = sorted(to_drop)
            if self.dropped_correlated_cols_:
                logger.info("Dropping %d correlated columns (|rho|>%.2f): %s",
                            len(self.dropped_correlated_cols_), self.correlation_threshold,
                            self.dropped_correlated_cols_[:5])

            # Refit scaler after correlation removal
            remaining_cols = [c for c in X.columns if c not in to_drop]
            X = X[remaining_cols]
            self.retained_features_ = X.columns.tolist()
            if len(self.retained_features_) > 0:
                self.scaler_ = StandardScaler()
                self.scaler_.fit(X)
            else:
                self.scaler_ = None

        self._is_fitted = True
        logger.info("FoldLocalPreprocessor fitted: %d features retained", len(self.retained_features_))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform data using fitted preprocessing statistics.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix to transform (train or validation).

        Returns
        -------
        np.ndarray
            Preprocessed feature array.
        """
        assert self._is_fitted, "FoldLocalPreprocessor must be fitted before transform."

        # Step 1: Sentinel conversion and numeric validation
        X_out = self._coerce_sentinels_and_validate(X)

        # Step 2: Drop all-nonfinite columns (same columns as training)
        X_out = X_out.drop(columns=[c for c in self.dropped_allnonfinite_cols_ if c in X_out.columns])

        # Step 3: Impute using training medians
        for col in X_out.columns:
            if col in self.imputer_medians_:
                X_out[col] = X_out[col].fillna(self.imputer_medians_[col])

        # Step 4: Drop constant columns (same columns as training)
        X_out = X_out.drop(columns=[c for c in self.dropped_constant_cols_ if c in X_out.columns])

        # Step 5 + 6: Keep only retained features and scale
        X_out = X_out[[c for c in self.retained_features_ if c in X_out.columns]]
        if self.scaler_ is None or len(self.retained_features_) == 0:
            return np.empty((len(X_out), 0), dtype=np.float64)
        return self.scaler_.transform(X_out)

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        """Fit on X_train and return transformed X_train."""
        self.fit(X_train)
        return self.transform(X_train)

    def get_state(self) -> dict:
        """Return serializable state for persistence."""
        return {
            "feature_config": self.feature_config,
            "correlation_threshold": self.correlation_threshold,
            "correlation_method": self.correlation_method,
            "dropped_allnonfinite_cols": self.dropped_allnonfinite_cols_,
            "imputer_medians": self.imputer_medians_,
            "dropped_constant_cols": self.dropped_constant_cols_,
            "dropped_correlated_cols": self.dropped_correlated_cols_,
            "correlation_pairs_dropped": self.correlation_pairs_dropped_,
            "retained_features": self.retained_features_,
            "scaler_mean": self.scaler_.mean_.tolist() if self.scaler_ else None,
            "scaler_var": self.scaler_.var_.tolist() if self.scaler_ else None,
        }
