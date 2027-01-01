"""SANDI-2024 IEC 104 (CICFlowMeter TCP/IP Flows) DataAdapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from framework.adapters.base import DataAdapter, DatasetBundle
from framework.utils.config import resolve_path
from framework.utils.reproducibility import hash_file


class SANDIIEC104Adapter(DataAdapter):
    """Memory-safe chunked adapter for SANDI-2024 IEC 104 CICFlowMeter CSVs."""

    @property
    def full_parquet_path(self) -> Path:
        return self.output_dir / f"{self.dataset_name}_full.parquet"

    def ingest(self, force: bool = False) -> DatasetBundle:
        if not force and self.subset_parquet_path.exists() and self.manifest_path.exists():
            return self.load_parquet()

        source_dir = resolve_path(self.config["paths"]["source_dir"])
        if not source_dir.exists():
            raise FileNotFoundError(f"SANDI IEC 104 source directory not found: {source_dir}")

        csv_files = sorted(source_dir.rglob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found under {source_dir}")

        ing_cfg = self.config.get("ingestion", {})
        chunksize = int(ing_cfg.get("chunksize", 100_000))
        float_dtype = ing_cfg.get("float_dtype", "float32")
        normal_labels = {s.strip().lower() for s in ing_cfg.get("normal_labels", ["attackfree"])}
        subset_caps: dict[str, int | None] = ing_cfg.get("subset_caps", {})
        drop_lower = {c.strip().lower() for c in self.config.get("leakage", {}).get("drop_columns", [])}

        # Determine consistent behavioral columns from first CSV header
        first_header = [c.strip() for c in pd.read_csv(csv_files[0], nrows=0).columns]
        dropped_leakage = [c for c in first_header if c.lower() in drop_lower]
        feature_columns = [c for c in first_header if c.lower() not in drop_lower and c != "Label"]
        usecols = feature_columns + ["Label"]
        self.assert_no_leakage(feature_columns)

        full_chunks: list[pd.DataFrame] = []
        raw_counts_by_file: dict[str, int] = {}

        for csv_path in csv_files:
            rel = str(csv_path.relative_to(source_dir))
            file_rows = 0
            for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False):
                chunk.columns = [c.strip() for c in chunk.columns]
                subtypes = chunk["Label"].astype(str).str.strip()
                binary = (~subtypes.str.lower().isin(normal_labels)).astype(np.int8)

                for col in feature_columns:
                    vals = pd.to_numeric(chunk[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                    chunk[col] = vals.astype(float_dtype)

                chunk["attack_subtype"] = subtypes
                chunk["Label"] = binary
                full_chunks.append(chunk[feature_columns + ["attack_subtype", "Label"]])
                file_rows += len(chunk)
            raw_counts_by_file[rel] = file_rows

        full_df = pd.concat(full_chunks, ignore_index=True)

        extra_manifest: dict[str, Any] = {
            "source_dir": str(source_dir),
            "dropped_leakage_columns": dropped_leakage,
            "raw_counts_by_file": raw_counts_by_file,
            "full_n_rows": int(len(full_df)),
            "full_subtype_counts": {
                str(k): int(v) for k, v in full_df["attack_subtype"].value_counts().sort_index().items()
            },
        }

        if ing_cfg.get("save_full_parquet", True):
            full_df.to_parquet(self.full_parquet_path, index=False, compression="snappy")
            extra_manifest["full_parquet_path"] = str(self.full_parquet_path)
            extra_manifest["full_parquet_sha256"] = hash_file(self.full_parquet_path)
            extra_manifest["full_parquet_size_mb"] = round(
                self.full_parquet_path.stat().st_size / (1024 * 1024), 3
            )

        # Deterministic stratified subset honoring per-subtype caps
        rng = np.random.default_rng(self.seed)
        subset_parts: list[pd.DataFrame] = []
        for subtype in sorted(full_df["attack_subtype"].unique()):
            part = full_df[full_df["attack_subtype"] == subtype]
            cap = subset_caps.get(subtype, None)
            if cap is not None and len(part) > int(cap):
                chosen = np.sort(rng.choice(len(part), size=int(cap), replace=False))
                part = part.iloc[chosen]
            subset_parts.append(part)

        subset_df = pd.concat(subset_parts, ignore_index=True)
        # Deterministic shuffle
        perm = rng.permutation(len(subset_df))
        subset_df = subset_df.iloc[perm].reset_index(drop=True)

        extra_manifest["subset_caps"] = subset_caps
        extra_manifest["subset_subtype_counts"] = {
            str(k): int(v) for k, v in subset_df["attack_subtype"].value_counts().sort_index().items()
        }

        return self._save_bundle(
            df=subset_df,
            feature_columns=feature_columns,
            metadata_columns=["attack_subtype"],
            extra_manifest=extra_manifest,
        )
