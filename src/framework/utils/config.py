"""YAML configuration loading and project-root path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the repository root directory (ProgettoCapstone)."""
    # src/framework/utils/config.py -> parents[3] is ProgettoCapstone
    return Path(__file__).resolve().parents[3]


def resolve_path(path_like: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a relative path against the repository root (or base_dir)."""
    p = Path(path_like)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else get_project_root()
    return (root / p).resolve()


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and return a plain dictionary."""
    resolved = resolve_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in YAML config: {resolved}")
    return cfg
