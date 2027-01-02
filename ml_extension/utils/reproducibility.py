"""Reproducibility metadata utilities for CISS 2020 Milestone 1."""

from __future__ import annotations

import datetime
import subprocess


def get_git_commit_hash() -> str:
    """Return the current HEAD git commit hash, or 'UNKNOWN' if not in git repository."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "UNKNOWN"


def utc_timestamp_str() -> str:
    """Return current UTC timestamp formatted as ISO-8601 string."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
