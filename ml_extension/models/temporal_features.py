"""Causal temporal feature engineering for Milestone 3.1A (development-only pilot).

Validates SWaT physical features against the SWaT equipment glossary and observed
values, constructs strictly causal segments respecting session boundaries, duplicate
timestamps, elapsed time, and logging gaps, and builds T0 / T1 / T2 representations.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Official SWaT equipment glossary prefixes
SWAT_CONTINUOUS_PREFIXES = ("FIT", "LIT", "AIT", "DPIT", "PIT")
SWAT_ACTUATOR_PREFIXES = ("MV", "P", "UV")


def _feature_prefix(col: str) -> str:
    return "".join(ch for ch in col if ch.isalpha())


def classify_swat_feature(col: str) -> str:
    """Classify a SWaT physical column using the SWaT equipment glossary."""
    prefix = _feature_prefix(col)
    if prefix in SWAT_CONTINUOUS_PREFIXES:
        return "continuous_sensor"
    if prefix in SWAT_ACTUATOR_PREFIXES:
        return "discrete_actuator"
    raise ValueError(f"Unrecognized SWaT feature prefix '{prefix}' for column '{col}'.")


def validate_swat_feature_types(
    X_dev: pd.DataFrame,
    feature_schema_path: Path | None = None,
) -> tuple[list[str], list[str], pd.DataFrame]:
    """Validate sensor vs actuator types against SWaT glossary and observed dev values.

    Returns
    -------
    continuous_cols : list[str]
        Validated continuous sensor columns (preserving input order).
    actuator_cols : list[str]
        Validated discrete actuator columns (preserving input order).
    report_df : pd.DataFrame
        Per-feature validation table comparing glossary, feature_schema.csv, and
        observed values on development.
    """
    schema_map: dict[str, str] = {}
    if feature_schema_path is not None and feature_schema_path.exists():
        sch = pd.read_csv(feature_schema_path)
        if "feature_name" in sch.columns and "semantic_type" in sch.columns:
            schema_map = dict(zip(sch["feature_name"], sch["semantic_type"]))

    continuous_cols: list[str] = []
    actuator_cols: list[str] = []
    rows = []

    for col in X_dev.columns:
        glossary_type = classify_swat_feature(col)
        if glossary_type == "continuous_sensor":
            continuous_cols.append(col)
        else:
            actuator_cols.append(col)

        s = pd.to_numeric(X_dev[col], errors="coerce").dropna()
        nunique = int(s.nunique())
        is_int = bool(np.all(np.isclose(s.to_numpy(dtype=float), np.round(s.to_numpy(dtype=float))))) if len(s) else True
        min_val = float(s.min()) if len(s) else np.nan
        max_val = float(s.max()) if len(s) else np.nan
        schema_type = schema_map.get(col, "unknown")

        schema_mismatch = (
            (glossary_type == "continuous_sensor" and schema_type not in ("physical_continuous", "unknown"))
            or (glossary_type == "discrete_actuator" and schema_type not in ("discrete_actuator", "unknown"))
        )
        observed_note = "ok"
        if glossary_type == "continuous_sensor" and nunique <= 1:
            observed_note = "constant_in_dev"
        elif glossary_type == "discrete_actuator" and not is_int:
            observed_note = "rare_non_integer_glitch_values"
        elif glossary_type == "discrete_actuator" and nunique <= 1:
            observed_note = "constant_in_dev"

        rows.append({
            "feature_name": col,
            "prefix": _feature_prefix(col),
            "glossary_type": glossary_type,
            "feature_schema_type": schema_type,
            "schema_mismatch": bool(schema_mismatch),
            "dev_nunique": nunique,
            "dev_all_integer": is_int,
            "dev_min": min_val,
            "dev_max": max_val,
            "observed_note": observed_note,
        })

    report_df = pd.DataFrame(rows)
    return continuous_cols, actuator_cols, report_df


def assign_causal_segments(
    meta_df: pd.DataFrame,
    max_gap_seconds: float = 10.0,
) -> pd.DataFrame:
    """Assign strictly causal segment IDs respecting session boundaries and logging gaps.

    Parameters
    ----------
    meta_df : pd.DataFrame
        Must contain columns ['source_session', 'normalized_timestamp', 'original_row_index'].
    max_gap_seconds : float
        Maximum allowed elapsed time between consecutive rows in the same causal segment.
        Any gap > max_gap_seconds (or negative dt) starts a new causal segment.

    Returns
    -------
    pd.DataFrame
        Sorted copy of meta_df with '_orig_pos', '_ts', 'dt_seconds', and 'causal_segment_id'.
    """
    required = {"source_session", "normalized_timestamp", "original_row_index"}
    missing = required - set(meta_df.columns)
    if missing:
        raise ValueError(f"meta_df missing required columns: {sorted(missing)}")

    work = pd.DataFrame({
        "_orig_pos": np.arange(len(meta_df), dtype=int),
        "source_session": meta_df["source_session"].astype(str).to_numpy(),
        "continuity_group": (
            meta_df["continuity_group"].astype(str).to_numpy()
            if "continuity_group" in meta_df.columns
            else np.repeat("__single_cg__", len(meta_df))
        ),
        "_ts": pd.to_datetime(meta_df["normalized_timestamp"], errors="raise").to_numpy(),
        "original_row_index": pd.to_numeric(meta_df["original_row_index"], errors="raise").to_numpy(),
    })

    work = work.sort_values(
        ["continuity_group", "source_session", "_ts", "original_row_index", "_orig_pos"],
        kind="mergesort",
    ).reset_index(drop=True)

    same_cg = work["continuity_group"].eq(work["continuity_group"].shift(1))
    same_session = same_cg & work["source_session"].eq(work["source_session"].shift(1))
    dt_seconds = work["_ts"].diff().dt.total_seconds()
    dt_seconds = dt_seconds.where(same_session, np.nan)

    # New causal segment at session boundaries, logging gaps > max_gap_seconds, or negative dt
    new_seg = (~same_session) | (dt_seconds > float(max_gap_seconds)) | (dt_seconds < 0.0)
    work["dt_seconds"] = dt_seconds.where(~new_seg, np.nan)
    work["causal_segment_id"] = new_seg.cumsum().astype(int)
    return work


def build_temporal_feature_matrix(
    X_static: pd.DataFrame,
    meta_df: pd.DataFrame,
    representation: str,
    continuous_cols: Sequence[str],
    actuator_cols: Sequence[str],
    max_gap_seconds: float = 10.0,
    short_window: str = "10s",
    long_window: str = "60s",
) -> pd.DataFrame:
    """Build T0, T1, or T2 strictly causal feature matrix aligned to X_static's index.

    Representations
    ---------------
    T0 : Static physical features (exact copy of X_static).
    T1 : T0 + causal elapsed-time-normalized 1-step rate (`rate1_*`) and 5-step causal
         difference (`diff5_*`) on continuous sensors + causal actuator transition
         indicators (`trans_*`) on discrete actuators.
    T2 : T1 + multi-scale causal time-based rolling mean/std (`10s`, `60s`) on
         continuous sensors + causal rolling transition counts (`60s`) on actuators.
    """
    rep = representation.upper()
    if rep not in ("T0", "T1", "T2"):
        raise ValueError(f"Unsupported temporal representation '{representation}'. Expected T0, T1, or T2.")

    if len(X_static) != len(meta_df):
        raise ValueError(f"Length mismatch: X_static ({len(X_static)}) vs meta_df ({len(meta_df)}).")

    if rep == "T0":
        return X_static.copy()

    cont_cols = [c for c in continuous_cols if c in X_static.columns]
    act_cols = [c for c in actuator_cols if c in X_static.columns]

    seg_df = assign_causal_segments(meta_df, max_gap_seconds=max_gap_seconds)
    order = seg_df["_orig_pos"].to_numpy()
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    # Reorder numeric view of static features into causal segment order
    X_ord = X_static.iloc[order].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    seg_ids = seg_df["causal_segment_id"].to_numpy()
    dt = seg_df["dt_seconds"].to_numpy(dtype=np.float64)
    ts_index = pd.DatetimeIndex(seg_df["_ts"])

    extra_blocks: list[pd.DataFrame] = []

    # ── T1: Causal differences / rates (continuous) & transitions (actuators) ──
    if cont_cols:
        X_cont = X_ord[cont_cols]
        grp_cont = X_cont.groupby(seg_ids, sort=False)

        diff1 = grp_cont.diff(1)
        # Guard dt <= 0 (duplicate timestamps or segment starts) -> NaN (imputed fold-locally)
        valid_dt = np.where((dt > 0.0) & np.isfinite(dt), dt, np.nan)[:, None]
        rate1 = diff1.to_numpy(dtype=np.float64) / valid_dt
        rate1_df = pd.DataFrame(rate1, columns=[f"rate1_{c}" for c in cont_cols])

        diff5 = grp_cont.diff(5)
        diff5.columns = [f"diff5_{c}" for c in cont_cols]
        extra_blocks.extend([rate1_df, diff5.reset_index(drop=True)])

    trans_df: pd.DataFrame | None = None
    if act_cols:
        X_act = X_ord[act_cols]
        prev_act = X_act.groupby(seg_ids, sort=False).shift(1)
        both_finite = X_act.notna() & prev_act.notna()
        changed = both_finite & (X_act != prev_act)
        trans_df = changed.astype(np.float64)
        trans_df.columns = [f"trans_{c}" for c in act_cols]
        extra_blocks.append(trans_df.reset_index(drop=True))

    # ── T2: Multi-scale causal time-based rolling statistics ──
    if rep == "T2":
        # Compute strictly within each causal segment using time-based windows.
        # Because segments are contiguous in sorted order, iterate per segment
        # to guarantee zero cross-segment bleed and strict positional causality
        # even on duplicate timestamps.
        seg_starts = np.flatnonzero(np.r_[True, seg_ids[1:] != seg_ids[:-1]])
        seg_ends = np.r_[seg_starts[1:], len(seg_ids)]

        if cont_cols:
            n_rows = len(X_ord)
            n_cont = len(cont_cols)
            rm_short = np.full((n_rows, n_cont), np.nan, dtype=np.float64)
            rs_short = np.full((n_rows, n_cont), np.nan, dtype=np.float64)
            rm_long = np.full((n_rows, n_cont), np.nan, dtype=np.float64)
            rs_long = np.full((n_rows, n_cont), np.nan, dtype=np.float64)

            X_cont_vals = X_ord[cont_cols]
            for s, e in zip(seg_starts, seg_ends):
                seg_slice = X_cont_vals.iloc[s:e].copy()
                seg_slice.index = ts_index[s:e]
                r_s = seg_slice.rolling(short_window, min_periods=1)
                rm_short[s:e] = r_s.mean().to_numpy(dtype=np.float64)
                rs_short[s:e] = seg_slice.rolling(short_window, min_periods=2).std().to_numpy(dtype=np.float64)
                r_l = seg_slice.rolling(long_window, min_periods=1)
                rm_long[s:e] = r_l.mean().to_numpy(dtype=np.float64)
                rs_long[s:e] = seg_slice.rolling(long_window, min_periods=2).std().to_numpy(dtype=np.float64)

            extra_blocks.extend([
                pd.DataFrame(rm_short, columns=[f"roll_mean_{short_window}_{c}" for c in cont_cols]),
                pd.DataFrame(rs_short, columns=[f"roll_std_{short_window}_{c}" for c in cont_cols]),
                pd.DataFrame(rm_long, columns=[f"roll_mean_{long_window}_{c}" for c in cont_cols]),
                pd.DataFrame(rs_long, columns=[f"roll_std_{long_window}_{c}" for c in cont_cols]),
            ])

        if act_cols and trans_df is not None:
            n_rows = len(X_ord)
            n_act = len(act_cols)
            rt_long = np.full((n_rows, n_act), np.nan, dtype=np.float64)
            for s, e in zip(seg_starts, seg_ends):
                seg_slice = trans_df.iloc[s:e].copy()
                seg_slice.index = ts_index[s:e]
                rt_long[s:e] = seg_slice.rolling(long_window, min_periods=1).sum().to_numpy(dtype=np.float64)

            extra_blocks.append(
                pd.DataFrame(rt_long, columns=[f"roll_trans_{long_window}_{c}" for c in act_cols])
            )

    extra_all = pd.concat(extra_blocks, axis=1)
    # Restore exact original row order and index
    extra_restored = extra_all.iloc[inv_order].reset_index(drop=True)
    extra_restored.index = X_static.index

    out = pd.concat([X_static.copy(), extra_restored], axis=1)
    return out
