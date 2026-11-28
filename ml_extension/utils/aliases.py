"""Centralized column alias resolution module for CISS 2020 Milestone 1."""

from __future__ import annotations

import pandas as pd


def get_alias_config(cfg: dict) -> dict[str, list[str]]:
    """Return dictionary of canonical key -> list of aliases from data.yaml."""
    return cfg.get("aliases", {})


def find_column_for_key(df: pd.DataFrame, key: str, cfg: dict) -> str | None:
    """Find the exact matching column name in df for a given alias key without renaming."""
    aliases = cfg.get("aliases", {}).get(key, [])
    for col in df.columns:
        if col in aliases:
            return col
    return None


def resolve_alias_map(df: pd.DataFrame, cfg: dict) -> dict[str, str]:
    """Map canonical feature keys to the actual column names present in df."""
    mapping = {}
    for key, _ in cfg.get("aliases", {}).items():
        found = find_column_for_key(df, key, cfg)
        if found:
            mapping[key] = found
    return mapping
