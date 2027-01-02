"""Schema classification and string mutability assignment for CISS 2020 Milestone 1."""

from __future__ import annotations

import pandas as pd


def classify_column(col_name: str, cfg: dict) -> tuple[str, str, bool, str]:
    """Classify a column and assign string mutability ('controllable', 'spoofable', 'immutable', 'unknown').

    Returns:
        (semantic_type, exclusion_reason, allowed_as_model_feature, mutability)
    """
    direct_leakage = set(cfg.get("features", {}).get("direct_leakage", []))
    indirect_leakage = set(cfg.get("features", {}).get("potentially_indirect_leakage", []))
    audit_meta = set(cfg.get("features", {}).get("audit_metadata", []))
    ambiguous = set(cfg.get("features", {}).get("ambiguous_audit_only", []))

    if col_name in direct_leakage:
        return ("direct_leakage", "direct attack label or target specification", False, "immutable")
    if col_name in indirect_leakage:
        return ("potentially_indirect_leakage", "PLC control loop timing/state proxy", False, "unknown")
    if col_name in audit_meta:
        return ("audit_metadata", "pipeline ingestion and provenance tracking field", False, "immutable")
    if col_name in ambiguous:
        return ("ambiguous_audit_only", "unclear industrial meaning or constant plant identifier", False, "unknown")

    # Physical state columns (conservative regex pattern matching)
    import re
    is_actuator_pattern = bool(re.match(r"^(MV|P|UV)\d+$", str(col_name)))
    is_sensor_pattern = bool(re.match(r"^(AIT|FIT|LIT|DPIT|PIT)\d+$", str(col_name)))
    explicit_allowlist = set(cfg.get("features", {}).get("allowed_physical_features", []))

    if is_actuator_pattern:
        return ("discrete_actuator", "None", True, "controllable")
    if is_sensor_pattern or col_name == "timestamp_raw" or col_name in explicit_allowlist:
        return ("physical_continuous", "None", True, "spoofable")

    # Unknown or unclassified columns must be treated as unsupported and excluded by default [Item 3]
    return ("unsupported", "unknown or unclassified column pattern (excluded by default to prevent leakage)", False, "unknown")


def build_feature_schema(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Build feature schema table tracking every column across the canonical dataset."""
    records = []
    for col in df.columns:
        sem_type, excl_reason, allowed, mutability = classify_column(col, cfg)
        records.append({
            "feature_name": col,
            "semantic_type": sem_type,
            "exclusion_reason": excl_reason,
            "allowed_as_model_feature": bool(allowed),
            "mutability": mutability,
        })
    return pd.DataFrame(records)
