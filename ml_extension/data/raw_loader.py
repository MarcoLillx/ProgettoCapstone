"""Raw data discovery, loading, and per-file schema validation for CISS 2020 Milestone 1."""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.utils.hashing import sha256_file, deterministic_sample_id
from ml_extension.utils.logging_utils import setup_logger
from ml_extension.utils.aliases import find_column_for_key

logger = setup_logger("ml_extension.data.raw_loader")


def discover_raw_files(cfg: dict) -> list[str]:
    """Discover all 13 CISS2020_OL Excel files directly using explicit file paths without symlinks."""
    base_dir = _PROJECT_ROOT / cfg["raw_data"]["base_dir"] / cfg["raw_data"]["ciss_subdir"]
    if not base_dir.exists():
        raise FileNotFoundError(f"Authoritative CISS 2020 raw directory not found: {base_dir}")

    file_patterns = cfg["raw_data"].get("file_patterns", ["*.xlsx"])
    all_files = []
    for pattern in file_patterns:
        all_files.extend(glob.glob(str(base_dir / pattern)))

    # Explicitly verify no Target files are included
    target_patterns = cfg["raw_data"].get("target_patterns", ["Target*.xlsx"])
    target_files = set()
    for pattern in target_patterns:
        target_files.update(glob.glob(str(base_dir / pattern)))

    authoritative_files = sorted(list(set(all_files) - target_files))
    if len(authoritative_files) != 13:
        logger.warning(
            "Expected 13 CISS2020_OL sessions, but discovered %d files.",
            len(authoritative_files),
        )

    logger.info("Discovered %d raw files in %s.", len(authoritative_files), base_dir)
    return authoritative_files


def validate_raw_file_schema(
    df: pd.DataFrame, file_name: str, session_name: str, cfg: dict
) -> dict[str, str | int]:
    """Validate per-file schema before adding any metadata columns."""
    original_cols = list(df.columns)
    original_count = len(original_cols)

    # Check required alias concepts
    required_keys = ["timestamp", "attack_id", "attack_name"]
    missing_concepts = []
    for key in required_keys:
        if find_column_for_key(df, key, cfg) is None:
            missing_concepts.append(key)

    # Check for unexpected non-numeric physical columns
    non_numeric_phys = []
    for col in original_cols:
        if (
            col.startswith("FIT")
            or col.startswith("LIT")
            or col.startswith("AIT")
            or col.startswith("MV")
            or col.startswith("P")
            or col.startswith("UV")
        ):
            if not pd.api.types.is_numeric_dtype(df[col]):
                non_numeric_phys.append(col)

    # Check timestamp parseability
    ts_col = find_column_for_key(df, "timestamp", cfg)
    ts_failures = 0
    if ts_col:
        parsed_ts = pd.to_datetime(df[ts_col], errors="coerce")
        ts_failures = int(parsed_ts.isna().sum())

    status = "PASS"
    issues = []
    if missing_concepts:
        status = "FAIL"
        issues.append(f"Missing concepts: {missing_concepts}")
    if non_numeric_phys:
        status = "WARN"
        issues.append(f"Non-numeric physical columns: {non_numeric_phys}")
    if ts_failures > 0:
        status = "WARN"
        issues.append(f"Unparseable timestamps: {ts_failures}")

    return {
        "source_file": file_name,
        "source_session": session_name,
        "validation_status": status,
        "original_column_count": original_count,
        "missing_expected_columns": ", ".join(missing_concepts) if missing_concepts else "None",
        "unexpected_non_numeric_columns": ", ".join(non_numeric_phys) if non_numeric_phys else "None",
        "timestamp_parsing_failures": ts_failures,
        "issues_summary": "; ".join(issues) if issues else "All checks passed",
    }


def load_single_file(
    filepath: str, cfg: dict
) -> tuple[pd.DataFrame, dict[str, str | int]]:
    """Load a single Excel session file, validate schema, and attach audit provenance columns without renaming."""
    filename = os.path.basename(filepath)
    session_name = filename.replace("CISS2020_OL.", "").replace(".xlsx", "")
    file_hash = sha256_file(filepath)

    df = pd.read_excel(filepath, engine="openpyxl")
    df.columns = df.columns.str.strip()

    # Validate before attaching any audit fields
    validation_record = validate_raw_file_schema(df, filename, session_name, cfg)
    if validation_record["validation_status"] == "FAIL" and cfg.get("validation", {}).get("strict", True):
        raise ValueError(f"File {filename} failed schema validation: {validation_record['issues_summary']}")

    # Attach audit provenance columns
    df["source_file"] = filename
    df["source_session"] = session_name
    df["source_file_hash"] = file_hash
    df["original_row_index"] = df.index

    # Store exact raw timestamp string
    ts_col = find_column_for_key(df, "timestamp", cfg)
    if ts_col:
        df["timestamp_raw"] = df[ts_col].astype(str)
        df["normalized_timestamp"] = pd.to_datetime(df[ts_col], errors="coerce")
    else:
        df["timestamp_raw"] = ""
        df["normalized_timestamp"] = pd.NaT

    # Generate stable sample_id
    sample_ids = [
        deterministic_sample_id(file_hash, int(idx), str(ts))
        for idx, ts in zip(df["original_row_index"], df["timestamp_raw"])
    ]
    df["sample_id"] = sample_ids

    return df, validation_record
