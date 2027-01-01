"""Train-only Scaling and Processed -> Refined Feature Engineering Engine.

Replicates the corrected itasec.pdf Section 3.2-3.3 protocol identically:
  1. Fit imputation and MinMaxScaler([0, 1]) exclusively on the training partition.
  2. Processed representation: all leakage-free input features (scaled via Train).
  3. Refined representation: remove constant features (min == max on Train) and
     prune collinear features via upper-triangle Pearson |rho| > tau (default 0.98)
     computed exclusively on the training partition.
  4. Extensible threshold_sweep(...) helper for sensitivity experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from framework.adapters.base import DatasetBundle
from framework.features.splitting import DatasetSplits, create_stratified_splits


@dataclass
class PreparedView:
    """Single feature-space view (Processed or Refined) across the three disjoint splits."""

    representation: str  # "processed" or "refined"
    feature_columns: list[str]
    X_train: np.ndarray
    y_train: np.ndarray
    X_attack_pool: np.ndarray
    y_attack_pool: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    meta_train: pd.DataFrame
    meta_attack_pool: pd.DataFrame
    meta_test: pd.DataFrame
    scaler_data_min: np.ndarray
    scaler_data_max: np.ndarray


@dataclass
class FeatureEngineeringResult:
    """Paired Processed & Refined views sharing identical rows, labels, and split hashes."""

    dataset_name: str
    splits: DatasetSplits
    processed: PreparedView
    refined: PreparedView
    constant_dropped: list[str]
    correlated_dropped: list[str]
    correlation_threshold: float
    train_correlation_matrix: pd.DataFrame
    imputation_values: dict[str, float]


class FeatureEngineeringEngine:
    """Fits imputation, MinMax scaling, and correlation pruning strictly on Train."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.split_cfg = config.get("split", {})
        self.prep_cfg = config.get("preprocessing", {})
        self.fe_cfg = config.get("feature_engineering", {})

    @staticmethod
    def _clean_matrix(df: pd.DataFrame) -> np.ndarray:
        arr = df.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        return arr

    def _fit_imputation(self, X_train_raw: np.ndarray, columns: list[str]) -> np.ndarray:
        strategy = self.prep_cfg.get("imputation", "zero")
        if strategy == "train_median":
            with np.errstate(all="ignore"):
                medians = np.nanmedian(X_train_raw, axis=0)
            medians = np.where(np.isfinite(medians), medians, 0.0)
            return medians
        if strategy == "zero":
            return np.zeros(len(columns), dtype=np.float64)
        raise ValueError(f"Unsupported imputation strategy: {strategy}")

    @staticmethod
    def _apply_imputation(X: np.ndarray, fill_values: np.ndarray) -> np.ndarray:
        out = X.copy()
        nan_mask = np.isnan(out)
        if nan_mask.any():
            out[nan_mask] = np.take(fill_values, np.where(nan_mask)[1])
        return out

    @staticmethod
    def _fit_minmax_train_only(
        X_train: np.ndarray,
        X_attack_pool: np.ndarray,
        X_test: np.ndarray,
        clip_range: tuple[float, float] | None = (0.0, 1.0),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
        scaler = MinMaxScaler(feature_range=(0.0, 1.0))
        scaler.fit(X_train)
        tr = scaler.transform(X_train)
        ap = scaler.transform(X_attack_pool)
        te = scaler.transform(X_test)
        if clip_range is not None:
            lo, hi = float(clip_range[0]), float(clip_range[1])
            tr = np.clip(tr, lo, hi)
            ap = np.clip(ap, lo, hi)
            te = np.clip(te, lo, hi)
        return (
            tr.astype(np.float32),
            ap.astype(np.float32),
            te.astype(np.float32),
            scaler,
        )

    @staticmethod
    def select_refined_columns(
        X_train_df: pd.DataFrame,
        remove_constant: bool = True,
        correlation_threshold: float = 0.98,
    ) -> tuple[list[str], list[str], list[str], pd.DataFrame]:
        """Replicate itasec.pdf Section 3.3 deterministic train-only feature selection.

        1. Remove constant columns where min == max on Train.
        2. Compute full Pearson |corr| matrix on remaining Train columns.
        3. Drop column j if there exists k < j with |r_{k,j}| > threshold.
        """
        cols = list(X_train_df.columns)
        constant_cols: list[str] = []
        if remove_constant:
            mins = X_train_df.min(axis=0)
            maxs = X_train_df.max(axis=0)
            constant_cols = [c for c in cols if float(mins[c]) == float(maxs[c])]

        non_const = [c for c in cols if c not in constant_cols]
        if not non_const:
            return [], constant_cols, [], pd.DataFrame()

        corr_abs = X_train_df[non_const].corr(method="pearson").abs().fillna(0.0)
        upper_mask = np.triu(np.ones(corr_abs.shape, dtype=bool), k=1)
        upper = corr_abs.where(upper_mask)
        correlated_cols = [
            col for col in upper.columns if bool((upper[col] > correlation_threshold).any())
        ]
        refined_cols = [c for c in non_const if c not in correlated_cols]
        return refined_cols, constant_cols, correlated_cols, corr_abs

    def prepare(
        self,
        bundle: DatasetBundle,
        splits: DatasetSplits | None = None,
        correlation_threshold: float | None = None,
    ) -> FeatureEngineeringResult:
        """Build paired Processed and Refined PreparedViews with zero train/test leakage."""
        if splits is None:
            splits = create_stratified_splits(
                bundle=bundle,
                train_ratio=float(self.split_cfg.get("train_ratio", 0.60)),
                attack_pool_ratio=float(self.split_cfg.get("attack_pool_ratio", 0.20)),
                test_ratio=float(self.split_cfg.get("test_ratio", 0.20)),
                stratify_by=self.split_cfg.get("stratify_by", ["Label"]),
                seed=int(self.split_cfg.get("seed", self.config.get("seed", 42))),
            )

        feat_cols = list(bundle.feature_columns)
        X_all = self._clean_matrix(bundle.X)
        y_all = bundle.y.to_numpy(dtype=np.int8)
        meta_all = bundle.meta

        X_tr_raw = X_all[splits.train_idx]
        X_ap_raw = X_all[splits.attack_pool_idx]
        X_te_raw = X_all[splits.test_idx]

        # 1. Train-only imputation
        fill_vals = self._fit_imputation(X_tr_raw, feat_cols)
        X_tr_imp = self._apply_imputation(X_tr_raw, fill_vals)
        X_ap_imp = self._apply_imputation(X_ap_raw, fill_vals)
        X_te_imp = self._apply_imputation(X_te_raw, fill_vals)

        # 2. Train-only MinMaxScaler on Processed representation
        clip_cfg = self.prep_cfg.get("clip_range", [0.0, 1.0])
        clip_range = (float(clip_cfg[0]), float(clip_cfg[1])) if clip_cfg is not None else None
        X_tr_proc, X_ap_proc, X_te_proc, proc_scaler = self._fit_minmax_train_only(
            X_tr_imp, X_ap_imp, X_te_imp, clip_range=clip_range
        )

        processed_view = PreparedView(
            representation="processed",
            feature_columns=feat_cols,
            X_train=X_tr_proc,
            y_train=y_all[splits.train_idx],
            X_attack_pool=X_ap_proc,
            y_attack_pool=y_all[splits.attack_pool_idx],
            X_test=X_te_proc,
            y_test=y_all[splits.test_idx],
            meta_train=meta_all.iloc[splits.train_idx].reset_index(drop=True),
            meta_attack_pool=meta_all.iloc[splits.attack_pool_idx].reset_index(drop=True),
            meta_test=meta_all.iloc[splits.test_idx].reset_index(drop=True),
            scaler_data_min=proc_scaler.data_min_.astype(np.float64),
            scaler_data_max=proc_scaler.data_max_.astype(np.float64),
        )

        # 3. Train-only Processed -> Refined feature selection
        tau = (
            float(correlation_threshold)
            if correlation_threshold is not None
            else float(self.fe_cfg.get("correlation_threshold", 0.98))
        )
        remove_const = bool(self.fe_cfg.get("remove_constant", True))
        train_df_scaled = pd.DataFrame(X_tr_proc, columns=feat_cols)
        refined_cols, const_dropped, corr_dropped, corr_abs = self.select_refined_columns(
            train_df_scaled,
            remove_constant=remove_const,
            correlation_threshold=tau,
        )

        col_idx = [feat_cols.index(c) for c in refined_cols]
        refined_view = PreparedView(
            representation="refined",
            feature_columns=refined_cols,
            X_train=X_tr_proc[:, col_idx],
            y_train=processed_view.y_train,
            X_attack_pool=X_ap_proc[:, col_idx],
            y_attack_pool=processed_view.y_attack_pool,
            X_test=X_te_proc[:, col_idx],
            y_test=processed_view.y_test,
            meta_train=processed_view.meta_train,
            meta_attack_pool=processed_view.meta_attack_pool,
            meta_test=processed_view.meta_test,
            scaler_data_min=proc_scaler.data_min_[col_idx].astype(np.float64),
            scaler_data_max=proc_scaler.data_max_[col_idx].astype(np.float64),
        )

        return FeatureEngineeringResult(
            dataset_name=bundle.dataset_name,
            splits=splits,
            processed=processed_view,
            refined=refined_view,
            constant_dropped=const_dropped,
            correlated_dropped=corr_dropped,
            correlation_threshold=tau,
            train_correlation_matrix=corr_abs,
            imputation_values={c: float(v) for c, v in zip(feat_cols, fill_vals)},
        )

    def threshold_sweep(
        self,
        bundle: DatasetBundle,
        thresholds: list[float] | None = None,
        splits: DatasetSplits | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate Refined dimensionality across multiple Pearson |rho| thresholds on Train."""
        taus = thresholds or list(self.fe_cfg.get("threshold_sweep", [0.90, 0.95, 0.98, 0.99]))
        base = self.prepare(bundle, splits=splits, correlation_threshold=taus[0])
        train_df_scaled = pd.DataFrame(base.processed.X_train, columns=base.processed.feature_columns)
        remove_const = bool(self.fe_cfg.get("remove_constant", True))

        summary: list[dict[str, Any]] = []
        for tau in taus:
            ref_cols, const_drop, corr_drop, _ = self.select_refined_columns(
                train_df_scaled,
                remove_constant=remove_const,
                correlation_threshold=float(tau),
            )
            summary.append(
                {
                    "threshold": float(tau),
                    "n_processed": len(base.processed.feature_columns),
                    "n_constant_dropped": len(const_drop),
                    "n_correlated_dropped": len(corr_drop),
                    "n_refined": len(ref_cols),
                }
            )
        return summary
