"""SANDI-2024 IEC 61850 (tshark GOOSE / SV Substation Frames) DataAdapter.

Streams multi-GB CSVs using pyarrow.csv (with chunked pandas fallback), performs
exact deterministic bottom-k reservoir sampling per protocol family, strips all
site/IED/MAC/IP/timestamp/VLAN identifiers, and extracts pure behavioral GOOSE
and IEC 61850-9-2LE Sampled Values (SV) numerical features.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from framework.adapters.base import DataAdapter, DatasetBundle
from framework.utils.config import resolve_path


def _parse_hex_or_int(val: Any) -> float:
    """Parse a hex (e.g. '0x0000') or decimal scalar string into float; NaN if empty."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if not s:
        return np.nan
    if "," in s:
        s = s.split(",", 1)[0].strip()
    try:
        if s.lower().startswith("0x"):
            return float(int(s, 16))
        return float(s)
    except ValueError:
        return np.nan


def _parse_multi_int_stats(val: Any) -> tuple[float, float, float]:
    """Parse comma-separated integer strings -> (first, last, last - first)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return (np.nan, np.nan, np.nan)
    s = str(val).strip()
    if not s:
        return (np.nan, np.nan, np.nan)
    nums: list[float] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            nums.append(float(int(tok, 16)) if tok.lower().startswith("0x") else float(tok))
        except ValueError:
            continue
    if not nums:
        return (np.nan, np.nan, np.nan)
    return (nums[0], nums[-1], nums[-1] - nums[0])


def _parse_goose_boolean(val: Any) -> tuple[float, float]:
    """Parse comma-separated GOOSE booleans -> (count, true_ratio)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return (0.0, 0.0)
    s = str(val).strip()
    if not s:
        return (0.0, 0.0)
    parts = [p.strip().lower() for p in s.split(",") if p.strip()]
    if not parts:
        return (0.0, 0.0)
    trues = sum(1 for p in parts if p in ("1", "true"))
    return (float(len(parts)), float(trues) / float(len(parts)))


def _parse_goose_bitstring(val: Any) -> tuple[float, float]:
    """Parse comma-separated GOOSE bit_strings -> (count, total_char_len)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return (0.0, 0.0)
    s = str(val).strip()
    if not s:
        return (0.0, 0.0)
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return (float(len(parts)), float(sum(len(p) for p in parts)))


def _parse_goose_integer(val: Any) -> tuple[float, float, float]:
    """Parse comma-separated GOOSE integers -> (count, mean, std)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return (0.0, 0.0, 0.0)
    s = str(val).strip()
    if not s:
        return (0.0, 0.0, 0.0)
    nums: list[float] = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        try:
            nums.append(float(p))
        except ValueError:
            continue
    if not nums:
        return (0.0, 0.0, 0.0)
    arr = np.asarray(nums, dtype=np.float64)
    return (float(len(arr)), float(arr.mean()), float(arr.std()))


def _parse_goose_data_count(val: Any) -> float:
    """Count number of items in goose.Data."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).strip()
    if not s:
        return 0.0
    return float(len([p for p in s.split(",") if p.strip()]))


def _parse_sv_seqdata(val: Any) -> tuple[float, ...]:
    """Decode IEC 61850-9-2LE sv.seqData hex string into 8 electrical channels + summary.

    Standard IEC 61850-9-2LE ASDU seqData contains 8 channels (4 currents + 4 voltages),
    each encoded as 4-byte signed big-endian int32 value + 4-byte uint32 quality word
    (64 bytes = 128 hex chars per ASDU).

    Returns 13 floats:
      (nbytes, ch0..ch7, val_mean, val_std, val_abs_max, quality_nonzero_count)
    """
    zeros = (0.0,) * 13
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return zeros
    s = str(val).strip()
    if not s:
        return zeros
    # If multiple ASDUs are comma-separated, inspect the first ASDU
    first = s.split(",", 1)[0].strip().replace(":", "")
    if len(first) < 16:
        return zeros
    # Truncate to even length and at most 64 bytes (128 hex chars)
    usable_hex = first[: min(len(first) - (len(first) % 2), 128)]
    try:
        raw = bytes.fromhex(usable_hex)
    except ValueError:
        return zeros

    nbytes = float(len(first) // 2)
    ch_vals = [0.0] * 8
    qual_nonzero = 0
    n_channels = min(8, len(raw) // 8)
    valid_vals: list[float] = []
    for ch in range(n_channels):
        offset = ch * 8
        value, quality = struct.unpack(">iI", raw[offset : offset + 8])
        ch_vals[ch] = float(value)
        valid_vals.append(float(value))
        if quality != 0:
            qual_nonzero += 1

    if valid_vals:
        arr = np.asarray(valid_vals, dtype=np.float64)
        v_mean = float(arr.mean())
        v_std = float(arr.std())
        v_abs_max = float(np.max(np.abs(arr)))
    else:
        v_mean = v_std = v_abs_max = 0.0

    return (nbytes, *ch_vals, v_mean, v_std, v_abs_max, float(qual_nonzero))


class _BottomKReservoir:
    """Exact uniform random sampler without replacement over a streaming table.

    Uses bottom-k priority keys from a deterministic NumPy Generator so memory stays
    O(k) even when scanning 18 GB CSV files.
    """

    def __init__(self, k: int, rng: np.random.Generator) -> None:
        self.k = int(k)
        self.rng = rng
        self.total_seen: int = 0
        self._keys: np.ndarray | None = None
        self._df: pd.DataFrame | None = None

    def update(self, batch_df: pd.DataFrame) -> None:
        n = len(batch_df)
        if self.k <= 0 or n == 0:
            return
        self.total_seen += n
        keys = self.rng.random(n)

        if self._keys is not None and len(self._keys) >= self.k:
            thresh = float(self._keys[-1])
            mask = keys < thresh
            if not np.any(mask):
                return
            keys = keys[mask]
            batch_df = batch_df.iloc[mask]

        if self._keys is None:
            comb_keys = keys
            comb_df = batch_df.reset_index(drop=True)
        else:
            comb_keys = np.concatenate([self._keys, keys])
            comb_df = pd.concat([self._df, batch_df], ignore_index=True)

        if len(comb_keys) > self.k:
            idx = np.argpartition(comb_keys, self.k)[: self.k]
            order = idx[np.argsort(comb_keys[idx])]
        else:
            order = np.argsort(comb_keys)

        self._keys = comb_keys[order]
        self._df = comb_df.iloc[order].reset_index(drop=True)

    def update_arrow(self, batch: pa.RecordBatch, proto_mask: np.ndarray) -> None:
        """Fast Arrow-native update: only materializes rows passing both mask and key threshold."""
        if self.k <= 0:
            return
        idx_match = np.flatnonzero(proto_mask)
        n = len(idx_match)
        if n == 0:
            return
        self.total_seen += n
        keys = self.rng.random(n)

        if self._keys is not None and len(self._keys) >= self.k:
            thresh = float(self._keys[-1])
            keep = keys < thresh
            if not np.any(keep):
                return
            keys = keys[keep]
            idx_match = idx_match[keep]

        # Materialize ONLY the few surviving rows to pandas
        sub_df = batch.take(pa.array(idx_match, type=pa.int64())).to_pandas()
        if self._keys is None:
            comb_keys = keys
            comb_df = sub_df.reset_index(drop=True)
        else:
            comb_keys = np.concatenate([self._keys, keys])
            comb_df = pd.concat([self._df, sub_df], ignore_index=True)

        if len(comb_keys) > self.k:
            idx = np.argpartition(comb_keys, self.k)[: self.k]
            order = idx[np.argsort(comb_keys[idx])]
        else:
            order = np.argsort(comb_keys)

        self._keys = comb_keys[order]
        self._df = comb_df.iloc[order].reset_index(drop=True)

    def result(self) -> pd.DataFrame:
        if self._df is None:
            return pd.DataFrame()
        return self._df


def _stable_subseed(base_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


class SANDIIEC61850Adapter(DataAdapter):
    """Memory-safe streaming adapter for SANDI-2024 IEC 61850 tshark CSVs."""

    def _stream_sample_file(
        self,
        csv_path: Path,
        read_columns: list[str],
        quotas: dict[str, int],
        rel_path: str,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
        """Stream a single CSV file and reservoir-sample requested GOOSE / SV quotas."""
        goose_q = int(quotas.get("goose", 0))
        sv_q = int(quotas.get("sv", 0))
        res_goose = _BottomKReservoir(goose_q, np.random.default_rng(_stable_subseed(self.seed, f"{rel_path}:goose")))
        res_sv = _BottomKReservoir(sv_q, np.random.default_rng(_stable_subseed(self.seed, f"{rel_path}:sv")))

        read_opts = pacsv.ReadOptions(block_size=64 * 1024 * 1024, use_threads=True)
        parse_opts = pacsv.ParseOptions(delimiter=",", quote_char='"')
        convert_opts = pacsv.ConvertOptions(
            include_columns=read_columns,
            column_types={c: pa.string() for c in read_columns},
            strings_can_be_null=True,
        )

        total_rows = 0
        try:
            reader = pacsv.open_csv(
                str(csv_path),
                read_options=read_opts,
                parse_options=parse_opts,
                convert_options=convert_opts,
            )
            proto_col_idx = reader.schema.get_field_index("frame.protocols")
            for batch in reader:
                total_rows += batch.num_rows
                proto_arr = pc.fill_null(batch.column(proto_col_idx), "")
                if goose_q > 0:
                    g_mask = pc.match_substring(proto_arr, "goose").to_numpy(zero_copy_only=False).astype(bool)
                    res_goose.update_arrow(batch, g_mask)
                if sv_q > 0:
                    s_mask = pc.match_substring(proto_arr, ":sv").to_numpy(zero_copy_only=False).astype(bool)
                    res_sv.update_arrow(batch, s_mask)
        except Exception:
            # Safe chunked pandas fallback if a file has irregular quoting
            chunksize = int(self.config.get("ingestion", {}).get("chunksize", 100_000))
            total_rows = 0
            res_goose = _BottomKReservoir(goose_q, np.random.default_rng(_stable_subseed(self.seed, f"{rel_path}:goose")))
            res_sv = _BottomKReservoir(sv_q, np.random.default_rng(_stable_subseed(self.seed, f"{rel_path}:sv")))
            for df_batch in pd.read_csv(
                csv_path,
                usecols=read_columns,
                dtype=str,
                chunksize=chunksize,
                low_memory=False,
            ):
                total_rows += len(df_batch)
                protos = df_batch["frame.protocols"].fillna("").astype(str)
                if goose_q > 0:
                    g_mask = protos.str.contains("goose", regex=False)
                    if g_mask.any():
                        res_goose.update(df_batch.loc[g_mask])
                if sv_q > 0:
                    s_mask = protos.str.contains(":sv", regex=False)
                    if s_mask.any():
                        res_sv.update(df_batch.loc[s_mask])

        stats = {
            "total_rows_scanned": total_rows,
            "goose_seen": res_goose.total_seen,
            "sv_seen": res_sv.total_seen,
            "goose_sampled": len(res_goose.result()),
            "sv_sampled": len(res_sv.result()),
        }
        return {"goose": res_goose.result(), "sv": res_sv.result()}, stats

    def _extract_behavioral_features(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Convert sampled raw string columns into strictly leakage-free behavioral float32 features."""
        n = len(raw_df)
        out: dict[str, np.ndarray] = {}

        # 1. Frame-level behavioral features (NO timestamps, NO MAC/VLAN/protocols)
        for col in ("frame.time_delta", "frame.len", "frame.cap_len"):
            out[col] = pd.to_numeric(raw_df[col], errors="coerce").to_numpy(dtype=np.float64)

        # 2. GOOSE scalar behavioral features
        goose_scalars = (
            "goose.length",
            "goose.confRev",
            "goose.timeAllowedtoLive",
            "goose.stNum",
            "goose.sqNum",
            "goose.simulation",
            "goose.ndsCom",
            "goose.numDatSetEntries",
            "goose.allData",
        )
        for col in goose_scalars:
            out[col] = pd.to_numeric(raw_df[col], errors="coerce").to_numpy(dtype=np.float64)

        for col in ("goose.reserve1", "goose.reserve2"):
            out[col] = np.fromiter(
                (_parse_hex_or_int(v) for v in raw_df[col]), dtype=np.float64, count=n
            )

        # 3. GOOSE payload structural summaries
        bool_parsed = [_parse_goose_boolean(v) for v in raw_df["goose.boolean"]]
        out["goose_bool_count"] = np.fromiter((t[0] for t in bool_parsed), dtype=np.float64, count=n)
        out["goose_bool_true_ratio"] = np.fromiter((t[1] for t in bool_parsed), dtype=np.float64, count=n)

        bit_parsed = [_parse_goose_bitstring(v) for v in raw_df["goose.bit_string"]]
        out["goose_bitstr_count"] = np.fromiter((t[0] for t in bit_parsed), dtype=np.float64, count=n)
        out["goose_bitstr_total_len"] = np.fromiter((t[1] for t in bit_parsed), dtype=np.float64, count=n)

        int_parsed = [_parse_goose_integer(v) for v in raw_df["goose.integer"]]
        out["goose_int_count"] = np.fromiter((t[0] for t in int_parsed), dtype=np.float64, count=n)
        out["goose_int_mean"] = np.fromiter((t[1] for t in int_parsed), dtype=np.float64, count=n)
        out["goose_int_std"] = np.fromiter((t[2] for t in int_parsed), dtype=np.float64, count=n)

        out["goose_data_count"] = np.fromiter(
            (_parse_goose_data_count(v) for v in raw_df["goose.Data"]), dtype=np.float64, count=n
        )

        # 4. SV scalar & multi-ASDU behavioral features
        for col in ("sv.length", "sv.noASDU", "sv.seqASDU"):
            out[col] = pd.to_numeric(raw_df[col], errors="coerce").to_numpy(dtype=np.float64)

        for col in ("sv.reserve1", "sv.reserve2"):
            out[col] = np.fromiter(
                (_parse_hex_or_int(v) for v in raw_df[col]), dtype=np.float64, count=n
            )

        smp_parsed = [_parse_multi_int_stats(v) for v in raw_df["sv.smpCnt"]]
        out["sv_smpCnt_first"] = np.fromiter((t[0] for t in smp_parsed), dtype=np.float64, count=n)
        out["sv_smpCnt_last"] = np.fromiter((t[1] for t in smp_parsed), dtype=np.float64, count=n)
        out["sv_smpCnt_delta"] = np.fromiter((t[2] for t in smp_parsed), dtype=np.float64, count=n)

        out["sv_confRev_first"] = np.fromiter(
            (_parse_hex_or_int(v) for v in raw_df["sv.confRev"]), dtype=np.float64, count=n
        )
        out["sv_smpSynch_first"] = np.fromiter(
            (_parse_hex_or_int(v) for v in raw_df["sv.smpSynch"]), dtype=np.float64, count=n
        )

        # 5. IEC 61850-9-2LE SV electrical channel measurements (sv.seqData)
        seq_rows = np.array([_parse_sv_seqdata(v) for v in raw_df["sv.seqData"]], dtype=np.float64)
        seq_names = [
            "sv_seqdata_nbytes",
            "sv_ch0_iA",
            "sv_ch1_iB",
            "sv_ch2_iC",
            "sv_ch3_iN",
            "sv_ch4_vA",
            "sv_ch5_vB",
            "sv_ch6_vC",
            "sv_ch7_vN",
            "sv_val_mean",
            "sv_val_std",
            "sv_val_abs_max",
            "sv_quality_nonzero_count",
        ]
        for idx, col_name in enumerate(seq_names):
            out[col_name] = seq_rows[:, idx]

        feat_df = pd.DataFrame(out)
        feature_columns = list(feat_df.columns)
        return feat_df, feature_columns

    def ingest(self, force: bool = False) -> DatasetBundle:
        if not force and self.subset_parquet_path.exists() and self.manifest_path.exists():
            return self.load_parquet()

        source_dir = resolve_path(self.config["paths"]["source_dir"])
        if not source_dir.exists():
            raise FileNotFoundError(f"SANDI IEC 61850 source directory not found: {source_dir}")

        ing_cfg = self.config["ingestion"]
        read_columns: list[str] = list(ing_cfg["read_columns"])
        float_dtype = ing_cfg.get("float_dtype", "float32")
        file_quotas: list[dict[str, Any]] = ing_cfg["file_quotas"]

        # Fail-fast leakage check on output feature schema BEFORE scanning 41 GB!
        dummy_raw = pd.DataFrame({c: [""] for c in read_columns})
        _, expected_features = self._extract_behavioral_features(dummy_raw)
        self.assert_no_leakage(expected_features)

        sampled_parts: list[pd.DataFrame] = []
        scan_stats: dict[str, dict[str, int]] = {}

        for entry in file_quotas:
            rel_path = entry["rel_path"]
            csv_path = source_dir / rel_path
            if not csv_path.exists():
                raise FileNotFoundError(f"Expected IEC 61850 CSV not found: {csv_path}")

            print(f"  -> Streaming {rel_path} (quotas={entry['quotas']})...", flush=True)
            proto_dfs, stats = self._stream_sample_file(
                csv_path=csv_path,
                read_columns=read_columns,
                quotas=entry["quotas"],
                rel_path=rel_path,
            )
            scan_stats[rel_path] = stats
            print(
                f"     scanned={stats['total_rows_scanned']:,} | "
                f"sampled goose={stats['goose_sampled']:,}, sv={stats['sv_sampled']:,}",
                flush=True,
            )

            for proto_name, sub_df in proto_dfs.items():
                if len(sub_df) == 0:
                    continue
                sub_df = sub_df.copy()
                sub_df["Label"] = int(entry["binary_label"])
                sub_df["attack_subtype"] = str(entry["attack_subtype"])
                sub_df["has_fault"] = np.int8(entry["has_fault"])
                sub_df["protocol_family"] = proto_name
                sub_df["site"] = str(entry["site"])
                sampled_parts.append(sub_df)

        raw_combined = pd.concat(sampled_parts, ignore_index=True)

        # Extract strictly leakage-free behavioral features (frame.protocols is NOT included)
        feat_df, feature_columns = self._extract_behavioral_features(raw_combined)
        self.assert_no_leakage(feature_columns)

        meta_cols = ["attack_subtype", "has_fault", "protocol_family", "site"]
        final_df = pd.concat(
            [feat_df, raw_combined[meta_cols + ["Label"]].reset_index(drop=True)],
            axis=1,
        )
        final_df = self._downcast_features(final_df, feature_columns, float_dtype=float_dtype)

        # Deterministic shuffle
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(final_df))
        final_df = final_df.iloc[perm].reset_index(drop=True)

        # Compute cross-tab for manifest verification (protocol_family x Label)
        proto_x_label = (
            final_df.groupby(["protocol_family", "Label"]).size().unstack(fill_value=0).to_dict()
        )
        subtype_counts = {
            str(k): int(v) for k, v in final_df["attack_subtype"].value_counts().sort_index().items()
        }

        return self._save_bundle(
            df=final_df,
            feature_columns=feature_columns,
            metadata_columns=meta_cols,
            extra_manifest={
                "source_dir": str(source_dir),
                "scan_stats": scan_stats,
                "protocol_x_label": {str(k): {str(pk): int(pv) for pk, pv in v.items()} for k, v in proto_x_label.items()},
                "subtype_counts": subtype_counts,
                "ptp_excluded": bool(ing_cfg.get("exclude_ptp", True)),
                "note": "Protocol-balanced GOOSE+SV subset; MAC/IP/port/IED/APPID/timestamp/VLAN identifiers strictly excluded.",
            },
        )
