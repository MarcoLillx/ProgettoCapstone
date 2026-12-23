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
from typing import Any, Sequence

import pandas as pd
import yaml

from ml_extension.utils.hashing import sha256_file

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent


# ── Partition whitelist & custom exception ──────────────────────────────────

VALID_ALLOWED_PARTITIONS = frozenset({"development", "attack_validation"})


class FinalTestAccessError(Exception):
    """Raised when any code attempts to load final_test partition data."""
    pass


# ── Hash verification helpers ────────────────────────────────────────────────

def _compute_canonical_content_hash(df: pd.DataFrame) -> str:
    """Reproduce the canonical content hash used in Milestone 1."""
    import sys
    if str(_PROJECT_ROOT) not in sys.path:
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
    """Fail-closed verification that loaded data matches selected_split_manifest.json hashes."""
    if not isinstance(manifest, dict) or "canonical_dataset" not in manifest:
        raise ValueError("Invalid selected_split_manifest.json: missing 'canonical_dataset' section.")
    canon_meta = manifest["canonical_dataset"]
    for req_key in ("canonical_byte_hash", "canonical_content_hash"):
        if not canon_meta.get(req_key):
            raise ValueError(f"Invalid selected_split_manifest.json: missing '{req_key}'.")

    if "total_observations" in canon_meta and int(canon_meta["total_observations"]) != len(canonical_df):
        raise ValueError(
            f"Canonical row count mismatch: actual={len(canonical_df)} vs manifest={canon_meta['total_observations']}"
        )

    # Verify byte hash (cannot be bypassed by python -O)
    with open(canonical_path, "rb") as f:
        byte_hash = hashlib.sha256(f.read()).hexdigest()
    expected_byte = str(canon_meta["canonical_byte_hash"])
    if byte_hash != expected_byte:
        raise ValueError(
            f"Canonical byte hash mismatch: {byte_hash} vs {expected_byte}"
        )

    # Verify content hash
    content_hash = _compute_canonical_content_hash(canonical_df)
    expected_content = str(canon_meta["canonical_content_hash"])
    if content_hash != expected_content:
        raise ValueError(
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
        expected_split_hash = candidate_splits[strategy].get("split_content_hash")
        if not expected_split_hash:
            raise ValueError(
                f"Split strategy '{strategy}' in selected_split_manifest.json is missing 'split_content_hash'."
            )
        import sys
        if str(_PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(_PROJECT_ROOT))
        from ml_extension.utils.hashing import compute_split_content_hash
        split_hash = compute_split_content_hash(df_split)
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
    if not feature_schema_path.exists():
        raise FileNotFoundError(f"feature_schema.csv not found at: {feature_schema_path}")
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
    if not allowed:
        raise ValueError("No allowed modeling features remained after schema and config filtering.")
    return allowed


# ── Main loader ──────────────────────────────────────────────────────────────

def _load_verified_joined_table(data_cfg: dict, strategy: str) -> tuple[pd.DataFrame, dict]:
    """Load canonical parquet + split CSV, verify hashes, and execute 1:1 sample_id join."""
    candidate_strategies = data_cfg.get("splitting", {}).get("candidate_strategies", [])
    if strategy not in candidate_strategies:
        raise ValueError(
            f"Split strategy '{strategy}' not found in data.yaml candidate_strategies: {candidate_strategies}"
        )

    canonical_path = _PROJECT_ROOT / data_cfg["output"]["canonical_dir"] / data_cfg["output"]["canonical_filename"]
    if not canonical_path.exists():
        raise FileNotFoundError(f"Canonical parquet not found: {canonical_path}")
    logger.info("Loading canonical parquet: %s", canonical_path)
    df_canonical = pd.read_parquet(str(canonical_path))

    split_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / strategy / "canonical_split.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {split_path}")
    logger.info("Loading split CSV: %s", split_path)
    df_split = pd.read_csv(str(split_path))

    manifest_path = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / "selected_split_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"selected_split_manifest.json not found: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    _verify_hashes(df_canonical, canonical_path, manifest, strategy=strategy, df_split=df_split)

    if "sample_id" not in df_canonical.columns:
        raise ValueError("sample_id missing from canonical parquet")
    if "sample_id" not in df_split.columns:
        raise ValueError("sample_id missing from split CSV")
    if df_canonical["sample_id"].isna().any() or not df_canonical["sample_id"].is_unique:
        raise ValueError("Canonical parquet contains null or duplicate sample_id values.")

    split_cols = ["sample_id", "partition", "continuity_group", "model_eligible"]
    missing_split_cols = [c for c in split_cols if c not in df_split.columns]
    if missing_split_cols:
        raise ValueError(f"Split CSV missing required columns: {missing_split_cols}")

    df_split_slim = df_split[split_cols].copy()
    if df_split_slim["sample_id"].isna().any() or not df_split_slim["sample_id"].is_unique:
        raise ValueError("Split CSV contains null or duplicate sample_id values.")
    if len(df_split_slim) != len(df_canonical):
        raise ValueError(
            f"Split row count mismatch before 1:1 join: split={len(df_split_slim)} vs canonical={len(df_canonical)}"
        )

    df = df_canonical.merge(
        df_split_slim,
        on="sample_id",
        how="inner",
        suffixes=("", "_split"),
        validate="one_to_one",
    )
    cols_to_drop = []
    for col in ["partition", "continuity_group", "model_eligible"]:
        if f"{col}_split" in df.columns:
            df[col] = df[f"{col}_split"]
            cols_to_drop.append(f"{col}_split")
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    if len(df) != len(df_canonical):
        raise ValueError(
            f"One-to-one join row count mismatch: joined={len(df)} vs canonical={len(df_canonical)}"
        )

    valid_known_parts = VALID_ALLOWED_PARTITIONS | {"final_test"}
    observed_parts = set(df["partition"].dropna().astype(str).unique().tolist())
    if df["partition"].isna().any() or not observed_parts.issubset(valid_known_parts):
        raise ValueError(
            f"Invalid or null partition values observed in split table: {observed_parts - valid_known_parts}"
        )
    return df, manifest


def load_and_verify_dataset(
    data_cfg: dict | None = None,
    model_cfg: dict | None = None,
    strategy: str = "chronological_grouped_v2",
    allowed_partitions: Sequence[str] = ("development",),
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Load canonical dataset joined with split, filtered to allowed partitions."""
    if data_cfg is None:
        with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
    if model_cfg is None:
        with open(_PROJECT_ROOT / "configs" / "model.yaml", encoding="utf-8") as f:
            model_cfg = yaml.safe_load(f)

    if isinstance(allowed_partitions, (str, bytes)):
        raise ValueError(
            f"allowed_partitions must be a sequence of partition names, not a string: {allowed_partitions!r}"
        )
    allowed_partitions = tuple(allowed_partitions)
    if not allowed_partitions:
        raise ValueError("allowed_partitions must be non-empty.")
    if "final_test" in allowed_partitions:
        raise FinalTestAccessError(
            "Requesting 'final_test' partition is forbidden. "
            f"Received allowed_partitions={allowed_partitions}"
        )
    unknown_requested = set(allowed_partitions) - VALID_ALLOWED_PARTITIONS
    if unknown_requested:
        raise ValueError(
            f"Unsupported partition(s) requested: {sorted(unknown_requested)}. "
            f"Allowed whitelist: {sorted(VALID_ALLOWED_PARTITIONS)}"
        )

    df, _ = _load_verified_joined_table(data_cfg, strategy)

    df = df[df["partition"].isin(allowed_partitions)].copy()
    logger.info("Filtered to partitions %s: %d rows", allowed_partitions, len(df))

    if (df["partition"] == "final_test").any():
        raise FinalTestAccessError(
            "final_test rows survived partition filtering. This should never happen."
        )
    if len(df) == 0:
        raise ValueError(f"Zero rows remained after filtering to allowed_partitions={allowed_partitions}.")

    n_before = len(df)
    df = df[df["model_eligible"] == True].copy()
    logger.info("Filtered to model_eligible=True: %d -> %d rows", n_before, len(df))
    if len(df) == 0:
        raise ValueError(f"Zero model_eligible rows remained for allowed_partitions={allowed_partitions}.")

    y = df["binary_label"].astype(int).reset_index(drop=True)
    partition = df["partition"].reset_index(drop=True)
    continuity_group = df["continuity_group"].reset_index(drop=True)
    sample_id = df["sample_id"].reset_index(drop=True)

    allowed_features = _get_allowed_features(data_cfg, model_cfg, df.columns.tolist())
    X = df[allowed_features].copy().reset_index(drop=True)
    logger.info("Selected %d model features: %s ... %s", len(allowed_features),
                allowed_features[:3], allowed_features[-3:])

    return X, y, partition, continuity_group, sample_id


def load_final_test_with_freeze_guard(
    data_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    strategy: str,
    freeze_manifest_path: Path | str,
    expected_freeze_sha256: str | None = None,
    expected_candidate_count: int = 10,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Explicitly controlled single-use loader for sealed final_test after methodology freeze."""
    fm_path = Path(freeze_manifest_path)
    if not fm_path.is_file():
        raise FinalTestAccessError(
            f"Cannot access final_test: methodology freeze manifest missing at {fm_path}"
        )
    if expected_freeze_sha256 is not None:
        actual_fm_sha = sha256_file(fm_path)
        if actual_fm_sha != expected_freeze_sha256:
            raise FinalTestAccessError(
                f"Cannot access final_test: freeze manifest SHA-256 mismatch ({actual_fm_sha} != {expected_freeze_sha256})"
            )

    freeze_doc = json.loads(fm_path.read_text(encoding="utf-8"))
    if freeze_doc.get("status") != "FROZEN":
        raise FinalTestAccessError(f"Freeze manifest status != FROZEN: {freeze_doc.get('status')!r}")
    if freeze_doc.get("strategy") != strategy:
        raise FinalTestAccessError(
            f"Freeze manifest strategy mismatch: {freeze_doc.get('strategy')!r} != {strategy!r}"
        )

    frozen_cands = freeze_doc.get("frozen_candidates", [])
    if len(frozen_cands) != int(expected_candidate_count):
        raise FinalTestAccessError(
            f"Freeze manifest candidate count {len(frozen_cands)} != expected {expected_candidate_count}"
        )

    for entry in frozen_cands:
        for role_key, hash_key in (
            ("model_path", "model_sha256"),
            ("preprocessor_path", "preprocessor_sha256"),
        ):
            rel_or_abs = Path(entry[role_key])
            art_p = rel_or_abs if rel_or_abs.is_absolute() else (_PROJECT_ROOT / rel_or_abs)
            if not art_p.is_file():
                raise FinalTestAccessError(f"Frozen artifact missing before final_test access: {art_p}")
            if sha256_file(art_p) != entry[hash_key]:
                raise FinalTestAccessError(
                    f"Frozen artifact checksum mismatch before final_test access: {art_p}"
                )

    df, manifest = _load_verified_joined_table(data_cfg, strategy)
    if freeze_doc.get("canonical_parquet_sha256") != manifest.get("canonical_dataset", {}).get("canonical_byte_hash"):
        raise FinalTestAccessError("Freeze manifest canonical SHA-256 does not match split manifest.")
    if freeze_doc.get("split_content_hash") != manifest.get("candidate_splits", {}).get(strategy, {}).get("split_content_hash"):
        raise FinalTestAccessError("Freeze manifest split_content_hash does not match split manifest.")

    df = df[df["partition"] == "final_test"].copy()
    if len(df) == 0:
        raise ValueError("Zero rows found for partition 'final_test'.")
    df = df[df["model_eligible"] == True].copy()
    if len(df) == 0:
        raise ValueError("Zero model_eligible rows found for partition 'final_test'.")

    y = df["binary_label"].astype(int).reset_index(drop=True)
    partition = df["partition"].reset_index(drop=True)
    continuity_group = df["continuity_group"].reset_index(drop=True)
    sample_id = df["sample_id"].reset_index(drop=True)
    allowed_features = _get_allowed_features(data_cfg, model_cfg, df.columns.tolist())
    X = df[allowed_features].copy().reset_index(drop=True)
    logger.info("Controlled freeze-guarded load of final_test: %d rows, %d allowed features", len(X), len(allowed_features))
    return X, y, partition, continuity_group, sample_id


def get_development_folds(
    data_cfg: dict | None = None,
    strategy: str = "chronological_grouped_v2",
    k: int | str = "auto",
) -> dict[int, list[str]]:
    """Return {fold_number: [continuity_group_names]} from candidate_cv_folds.csv.

    If k == "auto", selects the largest feasible k from cv_feasibility_report.csv [Item 1].
    If k is an integer, verifies it is feasible according to cv_feasibility_report.csv.
    Raises ValueError on infeasible or inconsistent fold definitions.
    """
    if data_cfg is None:
        with open(_PROJECT_ROOT / "configs" / "data.yaml", encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)

    # ── Check feasibility report [Item 1] ──
    splits_strat_dir = _PROJECT_ROOT / data_cfg["output"]["splits_dir"] / strategy
    feasibility_path = splits_strat_dir / "cv_feasibility_report.csv"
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

    folds_path = splits_strat_dir / "candidate_cv_folds.csv"
    if not folds_path.exists():
        raise FileNotFoundError(f"Candidate CV folds file not found: {folds_path}")
    df_folds = pd.read_csv(str(folds_path))
    df_k = df_folds[df_folds["k_folds"] == k_int]
    if len(df_k) == 0:
        raise ValueError(f"No rows for k_folds={k_int} in {folds_path}")

    seen_cgs: set[str] = set()
    fold_map: dict[int, list[str]] = {}
    for _, row in df_k.iterrows():
        fold_id = int(row["assigned_fold"])
        cg = str(row["continuity_group"])
        if cg in seen_cgs:
            raise ValueError(f"Continuity group '{cg}' assigned to multiple folds for k={k_int} in {folds_path}")
        seen_cgs.add(cg)
        fold_map.setdefault(fold_id, []).append(cg)

    if len(fold_map) != k_int:
        raise ValueError(f"Expected {k_int} distinct folds in {folds_path}, got {len(fold_map)}: {sorted(fold_map.keys())}")
    if any(len(cgs) == 0 for cgs in fold_map.values()):
        raise ValueError(f"Empty fold found in {folds_path} for k={k_int}")

    # Verify per-fold & complement attack counts if provided in candidate_cv_folds.csv
    if "n_attacks" in df_k.columns:
        tot_attacks = int(df_k["n_attacks"].sum())
        for fid, cgs in fold_map.items():
            f_att = int(df_k.loc[df_k["continuity_group"].astype(str).isin(cgs), "n_attacks"].sum())
            if f_att <= 0 or (tot_attacks - f_att) <= 0:
                raise ValueError(
                    f"Infeasible attack count for k={k_int} fold {fid}: val_attacks={f_att}, train_attacks={tot_attacks - f_att}"
                )

    # Cross-check against canonical_split.csv development continuity groups when present
    split_csv = splits_strat_dir / "canonical_split.csv"
    if split_csv.exists():
        df_sp = pd.read_csv(str(split_csv), usecols=["partition", "continuity_group"])
        dev_cgs_in_split = set(df_sp.loc[df_sp["partition"] == "development", "continuity_group"].astype(str).unique())
        non_dev_cgs_in_split = set(df_sp.loc[df_sp["partition"] != "development", "continuity_group"].astype(str).unique())
        if seen_cgs.intersection(non_dev_cgs_in_split):
            raise ValueError(
                f"Non-development continuity groups leaked into candidate_cv_folds.csv: "
                f"{sorted(seen_cgs.intersection(non_dev_cgs_in_split))}"
            )
        if seen_cgs != dev_cgs_in_split:
            raise ValueError(
                f"CV fold continuity groups {sorted(seen_cgs)} do not match development groups {sorted(dev_cgs_in_split)}."
            )

    return fold_map
