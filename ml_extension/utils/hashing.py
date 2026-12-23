"""Hashing and deterministic ID utilities for CISS 2020 Milestone 1."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(filepath: str | Path) -> str:
    """Compute exact SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def deterministic_sample_id(file_hash: str, original_row_index: int, timestamp_str: str) -> str:
    """Generate a stable 16-char hex ID derived from file hash, original row index, and raw timestamp."""
    payload = f"{file_hash}:{original_row_index}:{timestamp_str}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_canonical_content_hash(df: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 content hash of the canonical DataFrame.

    Sorts by sample_id, uses a fixed sorted list of columns, and normalizes
    timestamps and missing values to ensure identical content produces the exact same hash.
    """
    import pandas as pd

    # Sort rows by sample_id and columns alphabetically for deterministic ordering
    sorted_df = df.sort_values("sample_id").reset_index(drop=True)
    cols = sorted(sorted_df.columns.tolist())

    h = hashlib.sha256()
    for col in cols:
        s = sorted_df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            vals = s.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("NaN").tolist()
        else:
            vals = s.astype(str).replace({"nan": "NaN", "None": "NaN", "<NA>": "NaN", "null": "NaN", "NaT": "NaN"}).tolist()
        for v in vals:
            h.update(str(v).encode("utf-8"))
            h.update(b"|")
    return h.hexdigest()


def compute_split_content_hash(df: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 content hash of the split assignment.

    Sorts by sample_id and hashes sample_id | continuity_group | partition | split_strategy | split_version.
    """
    import pandas as pd

    sorted_df = df.sort_values("sample_id").reset_index(drop=True)
    required_cols = ["sample_id", "continuity_group", "partition", "split_strategy", "split_version"]
    # Fallback for columns if missing
    for c in required_cols:
        if c not in sorted_df.columns:
            sorted_df[c] = "None"

    h = hashlib.sha256()
    for _, row in sorted_df[required_cols].iterrows():
        line = "|".join([str(row[c]).replace("nan", "NaN").replace("None", "NaN") for c in required_cols])
        h.update(str(line).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
