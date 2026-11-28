"""Leakage-safe dataset loader with explicit partition isolation.

[C3] The loader enforces an allowed_partitions whitelist.
     Requesting "final_test" raises FinalTestAccessError.
     The canonical_split.csv may contain final_test rows internally,
     but they are filtered out immediately after loading.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent


# ── Custom exception ─────────────────────────────────────────────────────────

class FinalTestAccessError(Exception):
    """Raised when any code attempts to load final_test partition data."""
    pass


# ── Hash verification helpers ────────────────────────────────────────────────

def _compute_canonical_content_hash(df: pd.DataFrame) -> str:
    """Reproduce the canonical content hash used in Milestone 1."""
    import sys
    sys.path.insert(0, str(_PROJECT_ROOT))
    from ml_extension.utils.hashing import compute_canonical_content_hash
    return compute_canonical_content_hash(df)


def _verify_hashes(
    canonical_df: pd.DataFrame,
    canonical_path: Path,
    manifest: dict,
    strategy: str | None = None,
    df_split: pd.DataFrame | None = None,
) -> None:
    """Verify loaded data matches selected_split_manifest.json hashes."""
    # Verify byte hash
    with open(canonical_path, "rb") as f:
        byte_hash = hashlib.sha256(f.read()).hexdigest()
    expected_byte = manifest["canonical_dataset"]["canonical_byte_hash"]
    assert byte_hash == expected_byte, (
        f"Canonical byte hash mismatch: {byte_hash} vs {expected_byte}"
    )

    # Verify content hash
    content_hash = _compute_canonical_content_hash(canonical_df)
    expected_content = manifest["canonical_dataset"]["canonical_content_hash"]
    assert content_hash == expected_content, (
        f"Canonical content hash mismatch: {content_hash} vs {expected_content}"
    )
    logger.info("Hash verification passed: byte=%s content=%s", byte_hash[:16], content_hash[:16])

    # Verify split strategy and split hash if provided [Items 8, 9]
    if strategy is not None and df_split is not None:
        candidate_splits = manifest.get("candidate_splits", {})
        if strategy not in candidate_splits:
            raise ValueError(
                f"Split strategy '{strategy}' not found in selected_split_manifest.json candidate_splits. "
                f"Available strategies: {list(candidate_splits.keys())}"
            )
        import sys
        sys.path.insert(0, str(_PROJECT_ROOT))
        from ml_extension.utils.hashing import compute_split_content_hash
        split_hash = compute_split_content_hash(df_split)
        expected_split_hash = candidate_splits[strategy]["split_content_hash"]
        if split_hash != expected_split_hash:
            raise ValueError(
                f"Split content hash mismatch for strategy '{strategy}': {split_hash} vs {expected_split_hash}"
            )
        logger.info("Split hash verification passed for strategy=%s: %s", strategy, split_hash[:16])


# ── Feature selection ────────────────────────────────────────────────────────

def _get_allowed_features(data_cfg: dict, model_cfg: dict, available_cols: list[str]) -> list[str]:
    """Return the ordered list of features permitted for modeling.

    Excludes: audit_metadata, direct_leakage, potentially_indirect_leakage (PLC1-6),
    ambiguous_audit_only (P1SA1, Plant), timestamp_raw, and any non-physical columns.
    """
    feature_schema_path = _PROJECT_ROOT / data_cfg["output"]["manifests_dir"] / "feature_schema.csv"
    fs = pd.read_csv(str(feature_schema_path))
    allowed_by_schema = set(fs.loc[fs["allowed_as_model_feature"] == True, "feature_name"].tolist())

    # Explicit exclusions from data.yaml
    excluded = set()
    for key in ("audit_metadata", "direct_leakage", "potentially_indirect_leakage", "ambiguous_audit_only"):
        excluded.update(data_cfg.get("features", {}).get(key, []))

    # Model-level exclusions (e.g. timestamp_raw)
    excluded.update(model_cfg.get("excluded_physical_features", []))

    # Final allowed = schema-allowed minus all exclusions, intersected with available
    allowed = [c for c in available_cols if c in allowed_by_schema and c not in excluded]
    return allowed


# ── Main loader ──────────────────────────────────────────────────────────────

def load_and_verify_dataset(
    data_cfg: dict | None = None,
    model_cfg: dict | None = None,
    strategy: str = "chronological_grouped_v2",
    allowed_partitions: Sequence[str] = ("development",),
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Load canonical dataset joined with split, filtered to allowed partitions.

    Parameters
    ----------
    data_cfg : dict
        Parsed configs/data.yaml.
    model_cfg : dict
        Parsed configs/model.yaml.
    strategy : str
        Split strategy subdirectory name.
    allowed_partitions : sequence of str
        Partition names to include. "final_test" is forbidden.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (model-eligible rows, permitted features only).
    y : pd.Series
        Binary label (0 = Normal, 1 = Attack).
    partition : pd.Series
        Partition assignment aligned by index.
    continuity_group : pd.Series
        Continuity group assignment aligned by index.
    sample_id : pd.Series
        Unique sample identifier aligned by index [Item 2].

    Raises
    ------
    FinalTestAccessError
        If "final_test" is in allowed_partitions or survives filtering.
    """
    # ── Load configs if not provided ──
    if data_cfg is None:
        with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
    if model_cfg is None:
        with open(_PROJECT_ROOT / "configs" / "model.yaml", encoding="utf-8") as f:
            model_cfg = yaml.safe_load(f)

    # ── [C3] Validate allowed_partitions ──
    allowed_partitions = tuple(allowed_partitions)
    if "final_test" in allowed_partitions:
        raise FinalTestAccessError(
            "Requesting 'final_test' partition is forbidden in Milestone 2. "
            f"Received allowed_partitions={allowed_partitions}"
        )

    # ── Validate strategy against data.yaml candidate_strategies [Item 8] ──
    candidate_strategies = data_cfg.get("splitting", {}).get("candidate_strategies", [])
    if strategy not in candidate_strategies:
        raise ValueError(
            f"Split strategy '{strategy}' not found in data.yaml candidate_strategies: {candidate_strategies}"
        )

    # ── Load canonical parquet ──
    canonical_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    logger.info("Loading canonical parquet: %s", canonical_path)
    df_canonical = pd.read_parquet(str(canonical_path))

    # ── Load split CSV ──
    split_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / strategy / "canonical_split.csv"
    logger.info("Loading split CSV: %s", split_path)
    df_split = pd.read_csv(str(split_path))

    # ── Verify hashes against manifest [Item 9] ──
    manifest_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / "selected_split_manifest.json"
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    _verify_hashes(df_canonical, canonical_path, manifest, strategy=strategy, df_split=df_split)

    # ── Join strictly on sample_id ──
    assert "sample_id" in df_canonical.columns, "sample_id missing from canonical parquet"
    assert "sample_id" in df_split.columns, "sample_id missing from split CSV"

    # Only take partition, continuity_group, model_eligible from split
    split_cols = ["sample_id", "partition", "continuity_group", "model_eligible"]
    df_split_slim = df_split[split_cols].copy()

    df = df_canonical.merge(df_split_slim, on="sample_id", how="inner", suffixes=("", "_split"))
    # Prefer split-derived columns for partition/cg/model_eligible
    for col in ["partition", "continuity_group", "model_eligible"]:
        if f"{col}_split" in df.columns:
            df[col] = df[f"{col}_split"]
            df.drop(columns=[f"{col}_split"], inplace=True)

    assert len(df) == len(df_canonical), (
        f"Join row count mismatch: {len(df)} vs {len(df_canonical)} canonical rows"
    )

    # ── Filter to allowed partitions ──
    df = df[df["partition"].isin(allowed_partitions)].copy()
    logger.info("Filtered to partitions %s: %d rows", allowed_partitions, len(df))

    # ── [C3] Safety: assert no final_test rows survived ──
    if (df["partition"] == "final_test").any():
        raise FinalTestAccessError(
            "final_test rows survived partition filtering. This should never happen."
        )

    # ── Filter to model_eligible == True ──
    n_before = len(df)
    df = df[df["model_eligible"] == True].copy()
    logger.info("Filtered to model_eligible=True: %d -> %d rows", n_before, len(df))

    # ── Extract labels and metadata ──
    y = df["binary_label"].astype(int)
    partition = df["partition"]
    continuity_group = df["continuity_group"]
    sample_id = df["sample_id"]

    # ── Select allowed features ──
    allowed_features = _get_allowed_features(data_cfg, model_cfg, df.columns.tolist())
    X = df[allowed_features].copy()
    logger.info("Selected %d model features: %s ... %s", len(allowed_features),
                allowed_features[:3], allowed_features[-3:])

    # Reset indices for alignment across all 5 returned series/dataframes [Item 2]
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    partition = partition.reset_index(drop=True)
    continuity_group = continuity_group.reset_index(drop=True)
    sample_id = sample_id.reset_index(drop=True)

    return X, y, partition, continuity_group, sample_id


def get_development_folds(
    data_cfg: dict | None = None,
    strategy: str = "chronological_grouped_v2",
    k: int | str = "auto",
) -> dict[int, list[str]]:
    """Return {fold_number: [continuity_group_names]} from candidate_cv_folds.csv.

    If k == "auto", selects the largest feasible k from cv_feasibility_report.csv [Item 1].
    If k is an integer, verifies it is feasible according to cv_feasibility_report.csv.
    Raises ValueError if requested k is infeasible.
    """
    if data_cfg is None:
        with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)

    # ── Check feasibility report [Item 1] ──
    feasibility_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / strategy / "cv_feasibility_report.csv"
    if not feasibility_path.exists():
        raise FileNotFoundError(f"CV feasibility report not found: {feasibility_path}")
    df_feas = pd.read_csv(str(feasibility_path))
    if "is_feasible" in df_feas.columns:
        df_feasible = df_feas[df_feas["is_feasible"] == True]
    elif "feasible" in df_feas.columns:
        df_feasible = df_feas[df_feas["feasible"].astype(str).str.lower() == "true"]
    else:
        df_feasible = df_feas

    if len(df_feasible) == 0:
        raise ValueError(f"No feasible CV configurations found in {feasibility_path}")

    if str(k).lower() == "auto":
        k_int = int(df_feasible["k_folds"].max())
        logger.info("Auto-selected largest feasible k=%d from cv_feasibility_report.csv", k_int)
    else:
        k_int = int(k)
        if k_int not in df_feasible["k_folds"].values:
            raise ValueError(
                f"Requested k={k_int} is not feasible according to {feasibility_path}. "
                f"Feasible values: {df_feasible['k_folds'].tolist()}"
            )

    folds_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / strategy / "candidate_cv_folds.csv"
    df_folds = pd.read_csv(str(folds_path))
    df_k = df_folds[df_folds["k_folds"] == k_int]

    fold_map: dict[int, list[str]] = {}
    for _, row in df_k.iterrows():
        fold_id = int(row["assigned_fold"])
        cg = row["continuity_group"]
        fold_map.setdefault(fold_id, []).append(cg)

    assert len(fold_map) == k_int, f"Expected {k_int} folds but got {len(fold_map)}"
    return fold_map
