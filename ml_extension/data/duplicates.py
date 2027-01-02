"""Duplicate analysis and physical fingerprinting module for CISS 2020 Milestone 1 across 5 categories."""

from __future__ import annotations

import hashlib
import pandas as pd
from pathlib import Path
import sys

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.schema import classify_column
from ml_extension.utils.logging_utils import setup_logger

logger = setup_logger("ml_extension.data.duplicates")


def get_audit_columns() -> set[str]:
    """Return all audit metadata columns added during loading and labeling."""
    return {
        "source_file", "source_session", "source_file_hash",
        "original_row_index", "sample_id", "timestamp_raw",
        "attack_episode_id", "normal_block_id", "normalized_timestamp",
        "continuity_group", "partition", "physical_fingerprint",
        "has_attack_id_column", "has_attack_name_column",
        "attack_positive_run_id", "attack_scenario_id", "attack_campaign_id",
        "scenario_key_source", "final_scenario_key", "binary_label_resolution_reason",
        "n_missing_physical", "missing_physical_fraction",
        "all_physical_missing", "model_eligible",
    }


def analyse_duplicates(
    df: pd.DataFrame, cfg: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Analyse duplicates across the 5 mandatory categories after attaching sample_ids."""
    df_out = df.copy()

    phys_cols = []
    for col in df_out.columns:
        if col == "binary_label" or col in get_audit_columns():
            continue
        sem_type, _, allowed, _ = classify_column(col, cfg)
        if allowed and sem_type in ("physical_continuous", "discrete_actuator"):
            phys_cols.append(col)

    logger.info("Computing physical fingerprints for %d columns across %d rows...", len(phys_cols), len(df_out))

    def _row_fp(row: pd.Series) -> str:
        parts = [repr(v) if pd.notna(v) else "NaN" for v in row]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]

    feature_data = df_out[phys_cols]

    # Check for missing values treating "", "None", "NaN", "nan", and null as missing without mutating raw features
    missing_mask_matrix = feature_data.isna()
    for col in phys_cols:
        if feature_data[col].dtype == object or pd.api.types.is_string_dtype(feature_data[col]):
            s_str = feature_data[col].astype(str).str.strip()
            missing_mask_matrix[col] = missing_mask_matrix[col] | s_str.isin(("", "None", "NaN", "nan", "null"))

    all_missing_mask = missing_mask_matrix.all(axis=1)
    df_out["all_physical_missing"] = all_missing_mask
    df_out["n_missing_physical"] = missing_mask_matrix.sum(axis=1)
    df_out["missing_physical_fraction"] = df_out["n_missing_physical"] / len(phys_cols) if len(phys_cols) > 0 else 0.0
    df_out["model_eligible"] = ~all_missing_mask

    # Compute physical fingerprint normalizing missing values as NaN while preserving raw data in df_out
    fp_df = feature_data.copy().astype(object)
    for col in phys_cols:
        fp_df[col] = [repr(v) if not is_missing else "NaN" for v, is_missing in zip(feature_data[col], missing_mask_matrix[col])]

    fingerprints = fp_df.apply(lambda r: hashlib.sha256("|".join(r.astype(str)).encode("utf-8")).hexdigest()[:16], axis=1)
    df_out["physical_fingerprint"] = fingerprints

    # Verify and report all-missing physical row counts
    if all_missing_mask.any():
        n_missing_rows = int(all_missing_mask.sum())
        n_missing_attacks = int((all_missing_mask & (df_out["binary_label"] == 1)).sum()) if "binary_label" in df_out else 0
        n_missing_normals = n_missing_rows - n_missing_attacks
        logger.info(
            "Detected %d all-physical-missing observations (%d attack rows, %d normal rows).",
            n_missing_rows, n_missing_attacks, n_missing_normals
        )
        missing_fps = df_out.loc[all_missing_mask, "physical_fingerprint"].unique()
        for fp in missing_fps:
            if fp != "3a17e138ca7288f0":
                logger.warning("Observed all-missing physical row with non-standard fingerprint: %s", fp)
            else:
                logger.debug("Confirmed all-missing physical fingerprint 3a17e138ca7288f0")

    audit_cols = get_audit_columns()
    exact_orig_cols = [c for c in df_out.columns if c not in audit_cols and c != "binary_label"]
    exact_dup_mask = df_out.duplicated(subset=exact_orig_cols, keep=False)

    dup_groups = df_out.groupby("physical_fingerprint").filter(lambda g: len(g) > 1)

    group_records = []
    occurrence_records = []

    for fp, group in dup_groups.groupby("physical_fingerprint"):
        group_id = f"DG_{fp[:8]}"
        files_involved = sorted(group["source_file"].astype(str).unique())
        sessions_involved = sorted(group["source_session"].astype(str).unique())
        timestamps = sorted(group["Timestamp"].astype(str).unique()) if "Timestamp" in group else []
        n_unique_ts = len(timestamps)
        labels = sorted(group["binary_label"].unique()) if "binary_label" in group else [0]

        has_exact_orig = exact_dup_mask.loc[group.index].any()
        has_repeated_ts = n_unique_ts > 1
        crosses_sessions = len(sessions_involved) > 1
        labels_conflict = len(labels) > 1
        is_all_missing = bool(group["all_physical_missing"].all())

        group_records.append({
            "duplicate_group_id": group_id,
            "physical_fingerprint": fp,
            "is_all_missing_fingerprint": is_all_missing,
            "n_occurrences": len(group),
            "files_involved": "; ".join(files_involved),
            "sessions_involved": "; ".join(sessions_involved),
            "timestamps_sample": "; ".join(timestamps[:5]),
            "n_unique_timestamps": n_unique_ts,
            "labels": "; ".join(str(l) for l in labels),
            "has_exact_original_row_duplicates": bool(has_exact_orig),
            "has_repeated_vectors_diff_timestamp": bool(has_repeated_ts),
            "crosses_sessions": bool(crosses_sessions),
            "labels_conflict": bool(labels_conflict),
        })

        for idx, row in group.iterrows():
            occurrence_records.append({
                "duplicate_group_id": group_id,
                "sample_id": row.get("sample_id", str(idx)),
                "source_session": row.get("source_session", ""),
                "Timestamp": str(row.get("Timestamp", "")),
                "binary_label": int(row.get("binary_label", 0)) if "binary_label" in row else 0,
                "is_all_missing_fingerprint": is_all_missing,
                "is_exact_original_row_duplicate": bool(exact_dup_mask.loc[idx]),
                "is_cross_session_duplicate": bool(crosses_sessions),
                "is_conflicting_label_duplicate": bool(labels_conflict),
            })

    groups_df = pd.DataFrame(group_records)
    occurrences_df = pd.DataFrame(occurrence_records)

    logger.info(
        "Duplicate analysis: %d groups, %d occurrences, %d exact-orig groups, %d cross-session, %d conflicting-label.",
        len(groups_df),
        len(occurrences_df),
        int(groups_df["has_exact_original_row_duplicates"].sum()) if len(groups_df) else 0,
        int(groups_df["crosses_sessions"].sum()) if len(groups_df) else 0,
        int(groups_df["labels_conflict"].sum()) if len(groups_df) else 0,
    )

    return df_out, groups_df, occurrences_df


def generate_model_eligibility_report(df: pd.DataFrame, split_strategy: str) -> pd.DataFrame:
    """Generate model eligibility report summarized by partition, session, label, and Attack Id."""
    aid_col = "Attack Id" if "Attack Id" in df.columns else ("attack_id" if "attack_id" in df.columns else None)

    records = []
    group_cols = ["partition", "source_session", "binary_label"]
    if aid_col:
        group_cols.append(aid_col)

    for keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        part, sess, lbl = keys[0], keys[1], keys[2]
        aid_val = keys[3] if len(keys) > 3 else "None"

        n_rows = len(sub)
        n_eligible = int(sub["model_eligible"].sum()) if "model_eligible" in sub else n_rows
        n_ineligible = n_rows - n_eligible

        records.append({
            "split_strategy": split_strategy,
            "partition": part,
            "source_session": sess,
            "binary_label": lbl,
            "attack_id": str(aid_val),
            "n_total_rows": n_rows,
            "n_model_eligible": n_eligible,
            "n_all_missing_ineligible": n_ineligible,
            "eligibility_fraction": n_eligible / n_rows if n_rows > 0 else 1.0,
        })

    return pd.DataFrame(records)
