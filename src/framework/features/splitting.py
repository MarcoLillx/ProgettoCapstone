"""Stratified 60% Train / 20% Attack Pool / 20% Test splitting with integrity hashing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from framework.adapters.base import DatasetBundle
from framework.utils.reproducibility import hash_array


@dataclass
class DatasetSplits:
    """Disjoint stratified train / attack_pool / test index partitions."""

    train_idx: np.ndarray
    attack_pool_idx: np.ndarray
    test_idx: np.ndarray
    split_hash: str
    stratify_columns: list[str]

    def verify_disjoint(self, n_total: int) -> None:
        s_tr = set(self.train_idx.tolist())
        s_ap = set(self.attack_pool_idx.tolist())
        s_te = set(self.test_idx.tolist())
        if (s_tr & s_ap) or (s_tr & s_te) or (s_ap & s_te):
            raise AssertionError("Split partitions overlap!")
        if len(s_tr) + len(s_ap) + len(s_te) != n_total:
            raise AssertionError(
                f"Split sizes ({len(s_tr)}+{len(s_ap)}+{len(s_te)}) do not sum to {n_total}!"
            )


def _build_stratify_key(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Create a composite stratification label, gracefully backing off rare strata (<3)."""
    valid_cols = [c for c in columns if c in df.columns]
    if not valid_cols:
        valid_cols = ["Label"]
    key = df[valid_cols].astype(str).agg("__".join, axis=1)
    counts = key.value_counts()
    if (counts < 3).any():
        # Fall back to binary Label if any composite stratum has < 3 samples
        return df["Label"].to_numpy()
    return key.to_numpy()


def create_stratified_splits(
    bundle: DatasetBundle,
    train_ratio: float = 0.60,
    attack_pool_ratio: float = 0.20,
    test_ratio: float = 0.20,
    stratify_by: list[str] | None = None,
    seed: int = 42,
) -> DatasetSplits:
    """Partition dataset into disjoint 60/20/20 Train / Attack Pool / Test sets (itasec.pdf)."""
    total_ratio = train_ratio + attack_pool_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    n = len(bundle.df)
    indices = np.arange(n, dtype=np.int64)
    strat_cols = stratify_by if stratify_by is not None else ["Label"]
    strat_key = _build_stratify_key(bundle.df, strat_cols)

    train_idx, holdout_idx, _, holdout_key = train_test_split(
        indices,
        strat_key,
        train_size=train_ratio,
        random_state=seed,
        stratify=strat_key,
    )

    rel_attack_pool = attack_pool_ratio / (attack_pool_ratio + test_ratio)
    # Check if holdout strata all have >= 2 samples; otherwise stratify second split on Label
    _, holdout_counts = np.unique(holdout_key, return_counts=True)
    second_strat = (
        holdout_key if np.all(holdout_counts >= 2) else bundle.df["Label"].to_numpy()[holdout_idx]
    )

    attack_pool_idx, test_idx = train_test_split(
        holdout_idx,
        train_size=rel_attack_pool,
        random_state=seed,
        stratify=second_strat,
    )

    train_idx = np.sort(train_idx)
    attack_pool_idx = np.sort(attack_pool_idx)
    test_idx = np.sort(test_idx)

    combined_sig = np.concatenate([train_idx, np.array([-1]), attack_pool_idx, np.array([-2]), test_idx])
    splits = DatasetSplits(
        train_idx=train_idx,
        attack_pool_idx=attack_pool_idx,
        test_idx=test_idx,
        split_hash=hash_array(combined_sig),
        stratify_columns=strat_cols,
    )
    splits.verify_disjoint(n)
    return splits
