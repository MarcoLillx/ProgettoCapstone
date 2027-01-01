"""Factory registry mapping YAML adapter names to DataAdapter classes."""

from __future__ import annotations

from typing import Any

from framework.adapters.base import DataAdapter
from framework.adapters.sandi_iec104 import SANDIIEC104Adapter
from framework.adapters.sandi_iec61850 import SANDIIEC61850Adapter
from framework.adapters.swat import SWaTAdapter

ADAPTER_REGISTRY: dict[str, type[DataAdapter]] = {
    "swat": SWaTAdapter,
    "sandi_iec104": SANDIIEC104Adapter,
    "sandi_iec61850": SANDIIEC61850Adapter,
}


def get_adapter(config: dict[str, Any]) -> DataAdapter:
    """Instantiate the appropriate DataAdapter from a loaded YAML config."""
    name = config.get("adapter")
    if name not in ADAPTER_REGISTRY:
        raise ValueError(
            f"Unknown adapter '{name}'. Available adapters: {sorted(ADAPTER_REGISTRY)}"
        )
    return ADAPTER_REGISTRY[name](config)
