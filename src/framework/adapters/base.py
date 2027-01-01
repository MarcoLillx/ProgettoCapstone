"""Base contract and leakage-validation utilities for domain-agnostic data adapters."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from framework.utils.config import resolve_path
from framework.utils.reproducibility import collect_hardware_metadata, hash_dataframe, hash_file


@dataclass
class DatasetBundle:
    """Standardized tabular dataset container returned by every DataAdapter."""

    dataset_name: str
    domain: str
    df: pd.DataFrame
    feature_columns: list[str]
    target_column: str = "Label"
    metadata_columns: list[str] = field(default_factory=list)
    parquet_path: Path | None = None
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def X(self) -> pd.DataFrame:
        return self.df[self.feature_columns]

    @property
    def y(self) -> pd.Series:
        return self.df[self.target_column].astype(np.int8)

    @property
    def meta(self) -> pd.DataFrame:
        cols = [c for c in self.metadata_columns if c in self.df.columns]
        return self.df[cols]


class DataAdapter(ABC):
    """Domain-agnostic interface for loading, auditing, and persisting OT IDS datasets."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.dataset_name: str = config["dataset_name"]
        self.domain: str = config["domain"]
        self.seed: int = int(config.get("seed", 42))
        self.output_dir: Path = resolve_path(config["paths"]["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def subset_parquet_path(self) -> Path:
        return self.output_dir / f"{self.dataset_name}_subset.parquet"

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / f"{self.dataset_name}_manifest.json"

    @abstractmethod
    def ingest(self, force: bool = False) -> DatasetBundle:
        """Stream/load raw or processed data, strip leakage, save float32 Parquet + manifest."""

    def load_parquet(self, path: Path | None = None) -> DatasetBundle:
        """Load an already-ingested Parquet dataset and its companion JSON manifest."""
        parquet_file = path if path is not None else self.subset_parquet_path
        if not parquet_file.exists():
            raise FileNotFoundError(
                f"Parquet dataset not found at {parquet_file}. Run ingest() first."
            )
        df = pd.read_parquet(parquet_file)
        manifest: dict[str, Any] = {}
        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as fh:
                manifest = json.load(fh)

        target_col = manifest.get("target_column", "Label")
        meta_cols = [c for c in manifest.get("metadata_columns", []) if c in df.columns]
        feat_cols = manifest.get(
            "feature_columns",
            [c for c in df.columns if c != target_col and c not in meta_cols],
        )
        self.assert_no_leakage(feat_cols)
        return DatasetBundle(
            dataset_name=self.dataset_name,
            domain=self.domain,
            df=df,
            feature_columns=feat_cols,
            target_column=target_col,
            metadata_columns=meta_cols,
            parquet_path=parquet_file,
            manifest=manifest,
        )

    def assert_no_leakage(self, feature_columns: list[str]) -> None:
        """Fail fast if any configured drop column or forbidden regex survives in feature_columns."""
        leak_cfg = self.config.get("leakage", {})
        drop_set = {c.strip().lower() for c in leak_cfg.get("drop_columns", [])}
        meta_set = {c.strip().lower() for c in leak_cfg.get("metadata_columns", [])}
        patterns = [re.compile(p) for p in leak_cfg.get("forbidden_patterns", [])]

        violations: list[str] = []
        for col in feature_columns:
            col_norm = col.strip().lower()
            if col_norm == "label" or col_norm in drop_set or col_norm in meta_set:
                violations.append(f"{col} (in drop/metadata/label list)")
                continue
            for pat in patterns:
                if pat.search(col):
                    violations.append(f"{col} (matched pattern {pat.pattern})")
                    break

        if violations:
            raise ValueError(
                f"Leakage audit FAILED for '{self.dataset_name}': {violations}"
            )

    def _downcast_features(
        self, df: pd.DataFrame, feature_columns: list[str], float_dtype: str = "float32"
    ) -> pd.DataFrame:
        """Replace +/-inf with NaN and downcast all feature columns to float32."""
        out = df.copy()
        for col in feature_columns:
            series = pd.to_numeric(out[col], errors="coerce")
            series = series.replace([np.inf, -np.inf], np.nan)
            out[col] = series.astype(float_dtype)
        out["Label"] = out["Label"].astype(np.int8)
        return out

    def _save_bundle(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        metadata_columns: list[str],
        extra_manifest: dict[str, Any] | None = None,
        parquet_path: Path | None = None,
    ) -> DatasetBundle:
        """Validate leakage, write Parquet + manifest JSON, and return DatasetBundle."""
        self.assert_no_leakage(feature_columns)
        target_path = parquet_path if parquet_path is not None else self.subset_parquet_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(target_path, index=False, compression="snappy")

        label_counts = {str(k): int(v) for k, v in df["Label"].value_counts().sort_index().items()}
        manifest: dict[str, Any] = {
            "dataset_name": self.dataset_name,
            "domain": self.domain,
            "seed": self.seed,
            "parquet_path": str(target_path),
            "parquet_sha256": hash_file(target_path),
            "parquet_size_mb": round(target_path.stat().st_size / (1024 * 1024), 3),
            "dataframe_sha256": hash_dataframe(df),
            "n_rows": int(len(df)),
            "n_features": int(len(feature_columns)),
            "target_column": "Label",
            "feature_columns": list(feature_columns),
            "metadata_columns": list(metadata_columns),
            "class_distribution": label_counts,
            "hardware": collect_hardware_metadata(),
        }
        if extra_manifest:
            manifest.update(extra_manifest)

        with self.manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

        return DatasetBundle(
            dataset_name=self.dataset_name,
            domain=self.domain,
            df=df,
            feature_columns=list(feature_columns),
            target_column="Label",
            metadata_columns=list(metadata_columns),
            parquet_path=target_path,
            manifest=manifest,
        )
