"""SWaT / CISS 2020 (Level 0 Physical Sensors & Actuators) DataAdapter."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from framework.adapters.base import DataAdapter, DatasetBundle
from framework.utils.config import resolve_path


class SWaTAdapter(DataAdapter):
    """Adapter for CISS 2020-OL (SWaT) with strict metadata/PLC leakage removal."""

    def ingest(self, force: bool = False) -> DatasetBundle:
        if not force and self.subset_parquet_path.exists() and self.manifest_path.exists():
            return self.load_parquet()

        processed_csv = resolve_path(self.config["paths"]["processed_csv"])
        if not processed_csv.exists():
            raise FileNotFoundError(f"SWaT processed CSV not found: {processed_csv}")

        df = pd.read_csv(processed_csv)
        df.columns = [c.strip() for c in df.columns]

        if "Label" not in df.columns:
            raise ValueError(f"Expected 'Label' column in {processed_csv}")

        # Drop all configured leakage/metadata/PLC columns
        drop_lower = {c.strip().lower() for c in self.config.get("leakage", {}).get("drop_columns", [])}
        cols_to_drop = [c for c in df.columns if c.lower() in drop_lower and c != "Label"]
        df = df.drop(columns=cols_to_drop)

        feature_columns = [c for c in df.columns if c != "Label"]
        self.assert_no_leakage(feature_columns)

        float_dtype = self.config.get("ingestion", {}).get("float_dtype", "float32")
        df = self._downcast_features(df, feature_columns, float_dtype=float_dtype)
        df["Label"] = (df["Label"] != 0).astype(np.int8)

        # Preserve deterministic ordering: features + Label
        df = df[feature_columns + ["Label"]].reset_index(drop=True)

        return self._save_bundle(
            df=df,
            feature_columns=feature_columns,
            metadata_columns=[],
            extra_manifest={
                "source_file": str(processed_csv),
                "dropped_leakage_columns": cols_to_drop,
                "note": "SWaT CISS 2020-OL Level-0 physical sensors/actuators; leakage/PLC columns stripped.",
            },
        )
