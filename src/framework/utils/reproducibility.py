"""Determinism, hashing, and runtime hardware/software metadata logging."""

from __future__ import annotations

import hashlib
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def hash_file(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file on disk without loading it into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def hash_array(arr: np.ndarray) -> str:
    """Compute a deterministic SHA-256 digest of a NumPy array (shape + dtype + bytes)."""
    contiguous = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contiguous.shape).encode("utf-8"))
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(contiguous.tobytes())
    return h.hexdigest()


def hash_dataframe(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 digest of a DataFrame's schema and contents."""
    h = hashlib.sha256()
    schema_sig = "|".join(f"{c}:{df[c].dtype}" for c in df.columns)
    h.update(schema_sig.encode("utf-8"))
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)
    h.update(row_hashes.tobytes())
    return h.hexdigest()


def collect_hardware_metadata() -> dict[str, Any]:
    """Capture reproducibility metadata (CPU, OS, Python, GPU, core package versions)."""
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "packages": {},
        "gpu": {"cuda_available": False, "device_name": None},
    }
    for pkg in ("numpy", "pandas", "pyarrow", "sklearn", "xgboost", "torch", "shap"):
        try:
            mod = __import__(pkg)
            meta["packages"][pkg] = getattr(mod, "__version__", "installed")
            if pkg == "torch" and mod.cuda.is_available():
                meta["gpu"] = {
                    "cuda_available": True,
                    "device_name": mod.cuda.get_device_name(0),
                    "cuda_version": getattr(mod.version, "cuda", None),
                }
        except Exception:
            meta["packages"][pkg] = None
    return meta
