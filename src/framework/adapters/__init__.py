"""Domain-agnostic Data Adapter layer."""

from framework.adapters.base import DataAdapter, DatasetBundle
from framework.adapters.registry import ADAPTER_REGISTRY, get_adapter
from framework.adapters.sandi_iec104 import SANDIIEC104Adapter
from framework.adapters.sandi_iec61850 import SANDIIEC61850Adapter
from framework.adapters.swat import SWaTAdapter

__all__ = [
    "DataAdapter",
    "DatasetBundle",
    "SWaTAdapter",
    "SANDIIEC104Adapter",
    "SANDIIEC61850Adapter",
    "ADAPTER_REGISTRY",
    "get_adapter",
]
