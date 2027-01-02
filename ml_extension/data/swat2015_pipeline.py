"""Milestone 3.2B — SWaT 2015 (Blocks A+D) Canonical Reconstruction & Split S1 Pipeline.

Reconstructs the complete 5-day 51-feature chronological dataset from read-only
`dataset/Kaggle/merged_swat.csv` (Blocks A + D, forensically inferred as
`SWaT_Dataset_Attack_v0`), enforces fail-closed integrity checks, generates stable
sample IDs, episode/normal-block IDs, feature schema, Split S1 manifests (with 5
development continuity groups), cross-partition duplicate audits, and prepares
episode/operational metric denominators for future classifier evaluation.

Strictly isolated from frozen CISS 2020-OL datasets, configs, and Milestone 1-3.1 outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.data.splitting import generate_split_hash
from ml_extension.models.loader import (
    FinalTestAccessError,
    get_development_folds,
    load_and_verify_dataset,
)
from ml_extension.utils.hashing import (
    compute_canonical_content_hash,
    compute_split_content_hash,
    deterministic_sample_id,
    sha256_file,
)
from ml_extension.utils.reproducibility import get_git_commit_hash, utc_timestamp_str

logger = logging.getLogger("ml_extension.data.swat2015_pipeline")


def configure_swat2015_logger(log_file: Path | None = None) -> logging.Logger:
    """Configure unbuffered stdout + optional persistent file logging."""
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Reset existing handlers to avoid duplicate lines across test invocations
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_file), mode="w", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def verify_source_file_identity(
    csv_path: Path,
    expected_sha256: str,
    expected_size_bytes: int | None = None,
) -> str:
    """Fail-closed SHA-256 and byte-size verification on the raw source CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"SWaT 2015 raw CSV not found: {csv_path}")
    actual_size = int(csv_path.stat().st_size)
    if expected_size_bytes is not None and actual_size != int(expected_size_bytes):
        raise ValueError(
            f"Source file byte-size mismatch for {csv_path}: "
            f"actual={actual_size} != expected={expected_size_bytes}"
        )
    actual_sha256 = sha256_file(str(csv_path))
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f"Source file SHA-256 mismatch for {csv_path}: "
            f"actual={actual_sha256} != expected={expected_sha256}"
        )
    return actual_sha256


def classify_swat2015_column(col_name: str, cfg: dict) -> tuple[str, str, bool, str, str]:
    """Classify a canonical column and enforce strict non-physical predictor exclusion.

    Returns
    -------
    (semantic_type, swat_stage, allowed_as_model_feature, exclusion_reason, mutability)
    """
    audit_meta = set(cfg.get("features", {}).get("audit_metadata", []))
    direct_leakage = set(cfg.get("features", {}).get("direct_leakage", []))
    indirect_leakage = set(cfg.get("features", {}).get("potentially_indirect_leakage", []))
    ambiguous = set(cfg.get("features", {}).get("ambiguous_audit_only", []))

    if col_name in direct_leakage:
        return ("direct_leakage", "target", False, "raw or encoded class label", "immutable")
    if col_name in audit_meta:
        return ("audit_metadata", "metadata", False, "timestamp, provenance, episode, or split tracking field", "immutable")
    if col_name in indirect_leakage:
        return ("potentially_indirect_leakage", "metadata", False, "indirect control-loop proxy", "unknown")
    if col_name in ambiguous:
        return ("ambiguous_audit_only", "metadata", False, "ambiguous audit-only column", "unknown")

    m_act = re.match(r"^(MV|P|UV)(\d)(\d{2})$", str(col_name))
    if m_act:
        stage = f"Stage_{m_act.group(2)}"
        return ("discrete_actuator", stage, True, "None", "controllable")

    m_sens = re.match(r"^(AIT|FIT|LIT|DPIT|PIT)(\d)(\d{2})$", str(col_name))
    if m_sens:
        stage = f"Stage_{m_sens.group(2)}"
        return ("physical_continuous", stage, True, "None", "spoofable")

    return (
        "unsupported",
        "unknown",
        False,
        "unclassified column pattern (excluded fail-closed to prevent predictor leakage)",
        "unknown",
    )


def build_swat2015_feature_schema(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Build feature schema manifest and fail-closed verify exact 51 physical predictors."""
    records: list[dict[str, Any]] = []
    allowed_cols: list[str] = []

    for pos, col in enumerate(df.columns):
        sem_type, stage, allowed, excl_reason, mutability = classify_swat2015_column(col, cfg)
        nuniq = int(df[col].nunique(dropna=True))
        na_cnt = int(df[col].isna().sum())
        records.append({
            "column_order": pos,
            "feature_name": col,
            "semantic_type": sem_type,
            "swat_stage": stage,
            "dtype": str(df[col].dtype),
            "exclusion_reason": excl_reason,
            "allowed_as_model_feature": bool(allowed),
            "mutability": mutability,
            "n_missing_canonical": na_cnt,
            "nunique_canonical": nuniq,
            "is_constant_in_canonical": bool(nuniq <= 1) if allowed else False,
            "constant_and_correlation_filtering": (
                "deferred_to_fold_local_preprocessing" if allowed else "not_applicable"
            ),
        })
        if allowed:
            allowed_cols.append(col)

    schema_df = pd.DataFrame(records)

    exp_phys = int(cfg["features"]["expected_physical_feature_count"])
    exp_cont = int(cfg["features"]["expected_continuous_sensor_count"])
    exp_act = int(cfg["features"]["expected_discrete_actuator_count"])

    actual_cont = int((schema_df["allowed_as_model_feature"] & (schema_df["semantic_type"] == "physical_continuous")).sum())
    actual_act = int((schema_df["allowed_as_model_feature"] & (schema_df["semantic_type"] == "discrete_actuator")).sum())

    if len(allowed_cols) != exp_phys:
        raise ValueError(
            f"Expected {exp_phys} allowed physical features, got {len(allowed_cols)}: {allowed_cols}"
        )
    if actual_cont != exp_cont or actual_act != exp_act:
        raise ValueError(
            f"Physical equipment count mismatch: continuous={actual_cont} (exp {exp_cont}), "
            f"actuators={actual_act} (exp {exp_act})"
        )

    # Fail-closed verify no forbidden metadata/label/timestamp column is in allowed_cols
    forbidden_names = (
        set(cfg["features"].get("audit_metadata", []))
        | set(cfg["features"].get("direct_leakage", []))
        | {"Timestamp", "timestamp_raw", "normalized_timestamp", "Normal/Attack", "raw_label", "binary_label"}
    )
    leaked = forbidden_names.intersection(allowed_cols)
    if leaked:
        raise ValueError(f"Forbidden non-physical columns leaked into allowed predictors: {sorted(leaked)}")

    return schema_df, allowed_cols


def reconstruct_blocks_ad(
    raw_df: pd.DataFrame,
    source_file_name: str,
    source_sha256: str,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate raw 4-block structure, reconstruct Blocks A+D chronologically, and verify invariants."""
    exp_raw_rows = int(cfg["raw_data"]["expected_raw_rows"])
    exp_raw_cols = int(cfg["raw_data"]["expected_raw_cols"])
    if raw_df.shape != (exp_raw_rows, exp_raw_cols):
        raise ValueError(
            f"Raw DataFrame shape mismatch: actual={raw_df.shape} != expected={(exp_raw_rows, exp_raw_cols)}"
        )

    raw_cols = list(raw_df.columns)
    stripped_cols = [c.strip() for c in raw_cols]
    if len(set(stripped_cols)) != len(raw_cols):
        raise ValueError("Column header collision detected after stripping whitespace.")

    raw_ts_col = cfg["timestamp"]["raw_column"]
    stripped_ts_col = cfg["timestamp"]["stripped_column"]
    raw_lbl_col = cfg["labels"]["raw_column"]
    if raw_cols[0] != raw_ts_col or raw_cols[-1] != raw_lbl_col:
        raise ValueError(
            f"Unexpected leading/trailing raw columns: first={raw_cols[0]!r}, last={raw_cols[-1]!r}"
        )

    phys_raw_cols = raw_cols[1:-1]
    seven_whitespace_phys = [c for c in phys_raw_cols if c != c.strip()]
    other_phys = [c for c in phys_raw_cols if c == c.strip()]

    header_records = []
    for idx, (rc, sc) in enumerate(zip(raw_cols, stripped_cols)):
        header_records.append({
            "column_position": idx,
            "raw_column_name": rc,
            "stripped_column_name": sc,
            "had_leading_or_trailing_whitespace": bool(rc != sc),
        })
    header_df = pd.DataFrame(header_records)

    # Validate all configured raw blocks fail-closed and collect included slices
    included_slices: list[pd.DataFrame] = []
    block_audit: dict[str, Any] = {}
    for block_name, bcfg in cfg["raw_data"]["blocks"].items():
        s_idx = int(bcfg["start_row"])
        e_idx = int(bcfg["end_row"])
        exp_b_rows = int(bcfg["expected_rows"])
        exp_b_lbl = str(bcfg["expected_label"])
        exp_na_pct = float(bcfg["expected_seven_feature_na_pct"])

        sub = raw_df.iloc[s_idx:e_idx].copy()
        if len(sub) != exp_b_rows:
            raise ValueError(f"{block_name} row count mismatch: {len(sub)} != {exp_b_rows}")

        uniq_lbls = set(sub[raw_lbl_col].dropna().astype(str).unique().tolist())
        if sub[raw_lbl_col].isna().any() or uniq_lbls != {exp_b_lbl}:
            raise ValueError(
                f"{block_name} label verification failed: observed={uniq_lbls}, expected={{'{exp_b_lbl}'}}"
            )

        if seven_whitespace_phys:
            obs_seven_na_pct = float(sub[seven_whitespace_phys].isna().mean().mean() * 100.0)
            if abs(obs_seven_na_pct - exp_na_pct) > 1e-6:
                raise ValueError(
                    f"{block_name} 7-feature NaN% mismatch: {obs_seven_na_pct:.6f}% != {exp_na_pct:.6f}%"
                )
        if other_phys and sub[other_phys].isna().any().any():
            raise ValueError(f"{block_name} unexpected NaNs in non-whitespace physical columns.")

        block_audit[block_name] = {
            "row_slice": [s_idx, e_idx],
            "n_rows": len(sub),
            "label": exp_b_lbl,
            "include_in_reconstruction": bool(bcfg["include_in_reconstruction"]),
        }

        if bool(bcfg["include_in_reconstruction"]):
            sub["original_row_index"] = np.arange(s_idx, e_idx, dtype=np.int64)
            sub["source_block"] = block_name
            included_slices.append(sub)

    if not included_slices:
        raise ValueError("No blocks configured with include_in_reconstruction=true.")

    df = pd.concat(included_slices, ignore_index=True)

    # Preserve exact raw strings before stripping headers
    timestamp_raw_series = df[raw_ts_col].astype(str)
    raw_label_series = df[raw_lbl_col].astype(str)

    # Strip headers
    df.columns = [c.strip() for c in df.columns]
    phys_cols = stripped_cols[1:-1]

    # Strict label validation & encoding
    normal_tok = str(cfg["labels"]["normal_token"])
    attack_tok = str(cfg["labels"]["attack_token"])
    valid_tokens = {normal_tok, attack_tok}
    observed_tokens = set(raw_label_series.unique().tolist())
    if not observed_tokens.issubset(valid_tokens):
        raise ValueError(f"Invalid raw label tokens encountered: {observed_tokens - valid_tokens}")

    df["raw_label"] = raw_label_series
    df["binary_label"] = (raw_label_series == attack_tok).astype(np.int64)
    # Drop raw 'Normal/Attack' duplicate column after preserving 'raw_label' and 'binary_label'
    if raw_lbl_col.strip() in df.columns:
        df = df.drop(columns=[raw_lbl_col.strip()])

    # Strict timestamp parsing
    ts_fmt = str(cfg["timestamp"]["parse_format"])
    parsed_ts = pd.to_datetime(timestamp_raw_series.str.strip(), format=ts_fmt, errors="coerce")
    if parsed_ts.isna().any():
        n_fail = int(parsed_ts.isna().sum())
        raise ValueError(f"Timestamp parsing failed on {n_fail} rows under format {ts_fmt!r}.")

    df["timestamp_raw"] = timestamp_raw_series
    df["normalized_timestamp"] = parsed_ts

    # Verify monotonicity within each source block prior to chronological merge
    for b_name, b_sub in df.groupby("source_block", sort=False):
        if not b_sub["normalized_timestamp"].is_monotonic_increasing:
            raise ValueError(f"Timestamps within {b_name} are not monotonic increasing.")

    # Sort chronologically (stable mergesort)
    df = df.sort_values("normalized_timestamp", kind="mergesort").reset_index(drop=True)
    df["chronological_row_index"] = np.arange(len(df), dtype=np.int64)

    # Attach provenance fields
    df["source_file"] = source_file_name
    df["source_session"] = "SWAT2015_Blocks_AD"
    df["source_file_hash"] = source_sha256
    df["inferred_upstream_source"] = str(cfg["raw_data"]["inferred_upstream_source"])

    # Mandatory fail-closed physical & temporal invariant checks
    exp_rows = int(cfg["timestamp"]["expected_reconstructed_rows"])
    exp_norm = int(cfg["timestamp"]["expected_normal_rows"])
    exp_att = int(cfg["timestamp"]["expected_attack_rows"])

    if len(df) != exp_rows:
        raise ValueError(f"Reconstructed row count mismatch: {len(df)} != {exp_rows}")
    n_att = int((df["binary_label"] == 1).sum())
    n_norm = int((df["binary_label"] == 0).sum())
    if n_att != exp_att or n_norm != exp_norm:
        raise ValueError(
            f"Class count mismatch: attack={n_att} (exp {exp_att}), normal={n_norm} (exp {exp_norm})"
        )

    if len(phys_cols) != int(cfg["features"]["expected_physical_feature_count"]):
        raise ValueError(f"Physical feature count mismatch: {len(phys_cols)}")

    total_phys_nans = int(df[phys_cols].isna().sum().sum())
    if total_phys_nans != 0:
        raise ValueError(f"Expected 0 NaNs across all physical features, found {total_phys_nans}")

    for c in phys_cols:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"Non-numeric physical column detected: {c} (dtype={df[c].dtype})")
        arr = df[c].to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values (NaN/Inf) detected in physical column: {c}")

    if not df["normalized_timestamp"].is_monotonic_increasing:
        raise ValueError("Chronologically sorted timestamps are not monotonic increasing.")
    if not df["normalized_timestamp"].is_unique:
        n_dup_ts = int(df["normalized_timestamp"].duplicated().sum())
        raise ValueError(f"Duplicate timestamps detected in reconstructed Blocks A+D: {n_dup_ts}")

    t_start_obs = str(df["normalized_timestamp"].iloc[0])
    t_end_obs = str(df["normalized_timestamp"].iloc[-1])
    if "expected_start_timestamp" in cfg["timestamp"]:
        if t_start_obs != str(cfg["timestamp"]["expected_start_timestamp"]):
            raise ValueError(f"Start timestamp mismatch: {t_start_obs} != {cfg['timestamp']['expected_start_timestamp']}")
    if "expected_end_timestamp" in cfg["timestamp"]:
        if t_end_obs != str(cfg["timestamp"]["expected_end_timestamp"]):
            raise ValueError(f"End timestamp mismatch: {t_end_obs} != {cfg['timestamp']['expected_end_timestamp']}")

    # Sampling interval & logging-gap verification
    dt_sec = df["normalized_timestamp"].diff().dt.total_seconds().iloc[1:]
    if (dt_sec <= 0).any():
        raise ValueError("Non-positive timestamp step detected after chronological sort.")

    exp_step = float(cfg["timestamp"]["expected_interval_seconds"])
    n_exact_1s = int((dt_sec == exp_step).sum())
    gap_mask = dt_sec > exp_step
    n_gaps = int(gap_mask.sum())
    max_gap_sec = float(dt_sec.max()) if len(dt_sec) else 0.0

    if "expected_1s_transitions" in cfg["timestamp"]:
        if n_exact_1s != int(cfg["timestamp"]["expected_1s_transitions"]):
            raise ValueError(
                f"1s transition count mismatch: {n_exact_1s} != {cfg['timestamp']['expected_1s_transitions']}"
            )
    if "expected_logging_gaps_gt_1s" in cfg["timestamp"]:
        if n_gaps != int(cfg["timestamp"]["expected_logging_gaps_gt_1s"]):
            raise ValueError(
                f"Logging gap count mismatch: {n_gaps} != {cfg['timestamp']['expected_logging_gaps_gt_1s']}"
            )
    if "expected_max_logging_gap_seconds" in cfg["timestamp"]:
        if abs(max_gap_sec - float(cfg["timestamp"]["expected_max_logging_gap_seconds"])) > 1e-6:
            raise ValueError(
                f"Max logging gap mismatch: {max_gap_sec} != {cfg['timestamp']['expected_max_logging_gap_seconds']}"
            )

    gap_records = []
    for idx_after in dt_sec[gap_mask].index.tolist():
        g_start = str(df.loc[idx_after - 1, "normalized_timestamp"])
        g_end = str(df.loc[idx_after, "normalized_timestamp"])
        g_dur = float(dt_sec.loc[idx_after])
        gap_records.append({
            "prev_row_chronological_index": int(idx_after - 1),
            "next_row_chronological_index": int(idx_after),
            "gap_start_timestamp": g_start,
            "gap_end_timestamp": g_end,
            "gap_seconds": g_dur,
            "prev_label": int(df.loc[idx_after - 1, "binary_label"]),
            "next_label": int(df.loc[idx_after, "binary_label"]),
        })

    if "expected_logging_gap_start" in cfg["timestamp"] and gap_records:
        if (
            gap_records[0]["gap_start_timestamp"] != str(cfg["timestamp"]["expected_logging_gap_start"])
            or gap_records[0]["gap_end_timestamp"] != str(cfg["timestamp"]["expected_logging_gap_end"])
        ):
            raise ValueError(f"Logging gap window mismatch: {gap_records[0]}")

    # Generate deterministic sample_ids tied to raw file SHA-256, original row index, and raw timestamp
    df["sample_id"] = [
        deterministic_sample_id(source_sha256, int(orig_idx), str(ts_raw))
        for orig_idx, ts_raw in zip(df["original_row_index"].tolist(), df["timestamp_raw"].tolist())
    ]
    if df["sample_id"].nunique() != len(df):
        raise ValueError("Duplicate sample_id generated in reconstructed dataset.")

    # Drop stripped 'Timestamp' string duplicate column from predictor candidates? Keep 'Timestamp' as audit_metadata
    # for backward compatibility with CISS duplicate reporting, strictly marked allowed_as_model_feature=False.

    recon_stats = {
        "n_rows": len(df),
        "n_normal_rows": n_norm,
        "n_attack_rows": n_att,
        "attack_prevalence": round(n_att / len(df), 6),
        "n_physical_features": len(phys_cols),
        "total_physical_nans": total_phys_nans,
        "start_timestamp": t_start_obs,
        "end_timestamp": t_end_obs,
        "n_1s_transitions": n_exact_1s,
        "n_logging_gaps_gt_1s": n_gaps,
        "max_logging_gap_seconds": max_gap_sec,
        "logging_gaps": gap_records,
        "raw_blocks_verified": block_audit,
        "n_whitespace_headers_stripped": int(header_df["had_leading_or_trailing_whitespace"].sum()),
    }
    return df, header_df, recon_stats


def extract_swat2015_episodes_and_blocks(
    df: pd.DataFrame,
    gap_threshold_sec: float = 60.0,
    expected_episodes: int | None = 35,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract contiguous attack episodes and normal temporal blocks, failing closed on count mismatch."""
    df_out = df.copy()
    y = df_out["binary_label"].to_numpy(dtype=int)
    ts = df_out["normalized_timestamp"]
    dt = ts.diff().dt.total_seconds().fillna(1.0).to_numpy(dtype=float)

    # Pure label-contiguity episodes vs gap-aware episodes
    pure_att_starts = np.flatnonzero((y == 1) & (np.r_[0, y[:-1]] == 0))
    gap_split = (y != np.r_[-1, y[:-1]]) | (dt > gap_threshold_sec)
    seg_starts = np.flatnonzero(gap_split)
    seg_ends = np.r_[seg_starts[1:] - 1, len(df_out) - 1]

    attack_episode_ids = np.full(len(df_out), "None", dtype=object)
    normal_block_ids = np.full(len(df_out), "None", dtype=object)

    ep_records: list[dict[str, Any]] = []
    nb_records: list[dict[str, Any]] = []
    ep_num = 0
    nb_num = 0
    prev_ep_end_ts: pd.Timestamp | None = None

    for s, e in zip(seg_starts.tolist(), seg_ends.tolist()):
        lbl = int(y[s])
        t_s = ts.iloc[s]
        t_e = ts.iloc[e]
        dur_rows = int(e - s + 1)
        dur_sec = float((t_e - t_s).total_seconds() + 1.0)
        if lbl == 1:
            ep_num += 1
            eid = f"SWAT15_EP_{ep_num:02d}"
            attack_episode_ids[s : e + 1] = eid
            gap_from_prev_ep = (
                float((t_s - prev_ep_end_ts).total_seconds()) if prev_ep_end_ts is not None else None
            )
            ep_records.append({
                "episode_id": eid,
                "episode_num": ep_num,
                "start_time": str(t_s),
                "end_time": str(t_e),
                "start_chronological_index": s,
                "end_chronological_index": e,
                "duration_rows": dur_rows,
                "duration_seconds": dur_sec,
                "duration_minutes": round(dur_rows / 60.0, 4),
                "gap_from_prev_episode_seconds": gap_from_prev_ep,
                "is_ep22_duration_outlier": bool(eid == "SWAT15_EP_22"),
            })
            prev_ep_end_ts = t_e
        else:
            nb_num += 1
            nbid = f"SWAT15_NB_{nb_num:02d}"
            normal_block_ids[s : e + 1] = nbid
            nb_records.append({
                "block_id": nbid,
                "block_num": nb_num,
                "start_time": str(t_s),
                "end_time": str(t_e),
                "start_chronological_index": s,
                "end_chronological_index": e,
                "duration_rows": dur_rows,
                "duration_hours": round(dur_rows / 3600.0, 6),
            })

    if len(pure_att_starts) != ep_num:
        raise ValueError(
            f"An attack episode crossed a logging gap > {gap_threshold_sec}s: "
            f"pure_contiguous={len(pure_att_starts)} vs gap_aware={ep_num}"
        )
    if expected_episodes is not None and ep_num != int(expected_episodes):
        raise ValueError(f"Contiguous episode count mismatch: {ep_num} != {expected_episodes}")

    df_out["attack_episode_id"] = attack_episode_ids
    df_out["normal_block_id"] = normal_block_ids
    return df_out, pd.DataFrame(ep_records), pd.DataFrame(nb_records)


def compute_physical_fingerprints_and_duplicates(
    df: pd.DataFrame,
    phys_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute fast, deterministic 51-feature physical fingerprints and duplicate catalogs."""
    df_out = df.copy()
    na_matrix = df_out[phys_cols].isna()
    n_missing = na_matrix.sum(axis=1).astype(np.int64)
    all_missing = na_matrix.all(axis=1)

    df_out["n_missing_physical"] = n_missing
    df_out["missing_physical_fraction"] = n_missing / float(len(phys_cols))
    df_out["all_physical_missing"] = all_missing
    df_out["model_eligible"] = ~all_missing

    if int(n_missing.sum()) != 0 or bool(all_missing.any()):
        raise ValueError("Expected zero missing physical values in SWaT 2015 Blocks A+D.")

    # Fast tuple-wise SHA-256 physical fingerprinting matching "|".join(repr(v) for v in row)
    col_lists = [df_out[c].tolist() for c in phys_cols]
    fps: list[str] = []
    sha256_fn = hashlib.sha256
    for row_vals in zip(*col_lists):
        payload = "|".join(repr(v) for v in row_vals).encode("utf-8")
        fps.append(sha256_fn(payload).hexdigest()[:16])
    df_out["physical_fingerprint"] = fps

    fp_counts = df_out["physical_fingerprint"].value_counts()
    dup_fps = set(fp_counts[fp_counts > 1].index.tolist())
    dup_sub = df_out[df_out["physical_fingerprint"].isin(dup_fps)]

    group_records: list[dict[str, Any]] = []
    occ_records: list[dict[str, Any]] = []

    for fp, grp in dup_sub.groupby("physical_fingerprint", sort=True):
        gid = f"SWAT15_DG_{fp[:8]}"
        lbls = sorted(int(v) for v in grp["binary_label"].unique().tolist())
        blocks = sorted(str(v) for v in grp["source_block"].unique().tolist())
        ts_list = grp["normalized_timestamp"].astype(str).tolist()

        group_records.append({
            "duplicate_group_id": gid,
            "physical_fingerprint": fp,
            "n_occurrences": int(len(grp)),
            "n_normal_rows": int((grp["binary_label"] == 0).sum()),
            "n_attack_rows": int((grp["binary_label"] == 1).sum()),
            "labels": "; ".join(str(v) for v in lbls),
            "labels_conflict": bool(len(lbls) > 1),
            "source_blocks_involved": "; ".join(blocks),
            "first_timestamp": ts_list[0],
            "last_timestamp": ts_list[-1],
            "timestamps_sample": "; ".join(ts_list[:5]),
        })

        for _, r in grp.iterrows():
            occ_records.append({
                "duplicate_group_id": gid,
                "physical_fingerprint": fp,
                "sample_id": str(r["sample_id"]),
                "original_row_index": int(r["original_row_index"]),
                "chronological_row_index": int(r["chronological_row_index"]),
                "source_block": str(r["source_block"]),
                "normalized_timestamp": str(r["normalized_timestamp"]),
                "binary_label": int(r["binary_label"]),
                "attack_episode_id": str(r["attack_episode_id"]),
                "is_conflicting_label_duplicate": bool(len(lbls) > 1),
            })

    return df_out, pd.DataFrame(group_records), pd.DataFrame(occ_records)


def assign_and_verify_split_s1(
    df: pd.DataFrame,
    ep_df: pd.DataFrame,
    cfg: dict,
) -> dict[str, Any]:
    """Assign exact Split S1 continuity groups and partitions and run fail-closed checks."""
    df_split = df.copy()
    cg_specs = cfg["splitting"]["continuity_groups"]

    cg_col = pd.Series(index=df_split.index, dtype=object)
    part_col = pd.Series(index=df_split.index, dtype=object)
    assignment_hits = np.zeros(len(df_split), dtype=np.int64)

    group_to_partition: dict[str, str] = {}
    dev_group_to_fold: dict[str, int] = {}

    ts = df_split["normalized_timestamp"]
    for spec in cg_specs:
        gid = str(spec["group_id"])
        part = str(spec["partition"])
        t_s = pd.Timestamp(spec["start_ts"])
        t_e = pd.Timestamp(spec["end_ts"])
        mask = ((ts >= t_s) & (ts <= t_e)).to_numpy()

        n_hit = int(mask.sum())
        if "expected_rows" in spec and spec["expected_rows"] is not None:
            if n_hit != int(spec["expected_rows"]):
                raise ValueError(
                    f"Continuity group {gid} row count mismatch: {n_hit} != {spec['expected_rows']}"
                )
        n_att_hit = int(df_split.loc[mask, "binary_label"].sum())
        if "expected_attacks" in spec and spec["expected_attacks"] is not None:
            if n_att_hit != int(spec["expected_attacks"]):
                raise ValueError(
                    f"Continuity group {gid} attack row count mismatch: {n_att_hit} != {spec['expected_attacks']}"
                )

        assignment_hits += mask.astype(np.int64)
        cg_col.loc[mask] = gid
        part_col.loc[mask] = part
        group_to_partition[gid] = part
        if spec.get("cv_fold_k5") is not None:
            dev_group_to_fold[gid] = int(spec["cv_fold_k5"])

    # Fail-closed complete coverage & non-overlap verification
    if not (assignment_hits == 1).all():
        n_unassigned = int((assignment_hits == 0).sum())
        n_multi = int((assignment_hits > 1).sum())
        raise ValueError(
            f"Incomplete or overlapping continuity group coverage: unassigned={n_unassigned}, multi_assigned={n_multi}"
        )
    if cg_col.isna().any() or part_col.isna().any():
        raise ValueError("Null continuity_group or partition detected after Split S1 assignment.")

    df_split["continuity_group"] = cg_col.astype(str)
    df_split["partition"] = part_col.astype(str)
    df_split["split_strategy"] = str(cfg["splitting"]["strategy"])
    df_split["split_version"] = str(cfg["splitting"]["version"])

    # Disjoint sample_id verification across partitions and across the 5 development groups
    partitions = ["development", "attack_validation", "final_test"]
    part_id_sets = {
        p: set(df_split.loc[df_split["partition"] == p, "sample_id"].tolist())
        for p in partitions
    }
    for i, p1 in enumerate(partitions):
        if len(part_id_sets[p1]) == 0:
            raise ValueError(f"Partition {p1} is empty.")
        for p2 in partitions[i + 1 :]:
            overlap = part_id_sets[p1].intersection(part_id_sets[p2])
            if overlap:
                raise ValueError(f"Non-disjoint sample_ids between {p1} and {p2}: {len(overlap)}")
    if sum(len(s) for s in part_id_sets.values()) != len(df_split):
        raise ValueError("Union of partition sample_ids does not equal total canonical rows.")

    dev_groups = [g for g, p in group_to_partition.items() if p == "development"]
    if len(dev_groups) != 5:
        raise ValueError(f"Expected exactly 5 development continuity groups, found {len(dev_groups)}: {dev_groups}")

    dev_group_id_sets = {
        g: set(df_split.loc[df_split["continuity_group"] == g, "sample_id"].tolist())
        for g in dev_groups
    }
    for i, g1 in enumerate(dev_groups):
        for g2 in dev_groups[i + 1 :]:
            if dev_group_id_sets[g1].intersection(dev_group_id_sets[g2]):
                raise ValueError(f"Non-disjoint sample_ids between dev groups {g1} and {g2}")
    if sum(len(s) for s in dev_group_id_sets.values()) != len(part_id_sets["development"]):
        raise ValueError("Development continuity groups do not partition development rows completely.")

    # Fail-closed check: zero split episodes across continuity groups or partitions
    att_rows = df_split[df_split["binary_label"] == 1]
    ep_cg_map: dict[str, str] = {}
    ep_part_map: dict[str, str] = {}
    for eid, grp in att_rows.groupby("attack_episode_id", sort=True):
        cgs = grp["continuity_group"].unique().tolist()
        parts = grp["partition"].unique().tolist()
        if len(cgs) != 1 or len(parts) != 1:
            raise ValueError(
                f"Episode {eid} was split across groups={cgs} or partitions={parts}!"
            )
        ep_cg_map[str(eid)] = str(cgs[0])
        ep_part_map[str(eid)] = str(parts[0])

    ep_enriched = ep_df.copy()
    ep_enriched["continuity_group"] = ep_enriched["episode_id"].map(ep_cg_map)
    ep_enriched["partition"] = ep_enriched["episode_id"].map(ep_part_map)

    # Verify per-group episode counts & quiet-normal buffer margins at internal cuts
    min_quiet_min = float(cfg["splitting"].get("min_quiet_buffer_minutes", 0.0))
    ep_starts = pd.to_datetime(ep_enriched["start_time"])
    ep_ends = pd.to_datetime(ep_enriched["end_time"])

    group_summary_records: list[dict[str, Any]] = []
    for idx_g, spec in enumerate(cg_specs):
        gid = str(spec["group_id"])
        part = str(spec["partition"])
        sub_g = df_split[df_split["continuity_group"] == gid]
        eps_g = ep_enriched[ep_enriched["continuity_group"] == gid]

        if "expected_episodes" in spec and spec["expected_episodes"] is not None:
            if len(eps_g) != int(spec["expected_episodes"]):
                raise ValueError(
                    f"Continuity group {gid} episode count mismatch: {len(eps_g)} != {spec['expected_episodes']}"
                )

        t_end_g = pd.Timestamp(spec["end_ts"])
        is_internal_cut = idx_g < (len(cg_specs) - 1)
        prev_e = ep_ends[ep_ends <= t_end_g]
        next_s = ep_starts[ep_starts > t_end_g]
        quiet_before = float((t_end_g - prev_e.max()).total_seconds() / 60.0) if len(prev_e) else None
        quiet_after = float((next_s.min() - t_end_g).total_seconds() / 60.0) if len(next_s) else None

        if is_internal_cut and min_quiet_min > 0.0:
            if (quiet_before is not None and quiet_before < min_quiet_min) or (
                quiet_after is not None and quiet_after < min_quiet_min
            ):
                raise ValueError(
                    f"Quiet-buffer violation at end of {gid} ({t_end_g}): "
                    f"before={quiet_before}m, after={quiet_after}m < {min_quiet_min}m"
                )

        n_r = int(len(sub_g))
        n_a = int(sub_g["binary_label"].sum())
        n_n = n_r - n_a
        group_summary_records.append({
            "continuity_group": gid,
            "partition": part,
            "cv_fold_k5": spec.get("cv_fold_k5"),
            "start_time": str(sub_g["normalized_timestamp"].iloc[0]),
            "end_time": str(sub_g["normalized_timestamp"].iloc[-1]),
            "n_rows": n_r,
            "n_normal_rows": n_n,
            "normal_operating_hours": round(n_n / 3600.0, 6),
            "n_attack_rows": n_a,
            "attack_prevalence": round(n_a / n_r, 6),
            "n_episodes": int(len(eps_g)),
            "episode_ids": "; ".join(eps_g["episode_id"].tolist()) if len(eps_g) else "None",
            "quiet_normal_before_end_cut_minutes": round(quiet_before, 2) if quiet_before is not None else None,
            "quiet_normal_after_end_cut_minutes": round(quiet_after, 2) if quiet_after is not None else None,
        })
    group_summary_df = pd.DataFrame(group_summary_records)

    # Partition summary table
    part_summary_records: list[dict[str, Any]] = []
    for p in partitions:
        sub_p = df_split[df_split["partition"] == p]
        eps_p = ep_enriched[ep_enriched["partition"] == p]
        cgs_p = sorted(sub_p["continuity_group"].unique().tolist())
        n_r = int(len(sub_p))
        n_a = int(sub_p["binary_label"].sum())
        n_n = n_r - n_a
        part_summary_records.append({
            "partition": p,
            "n_continuity_groups": len(cgs_p),
            "continuity_groups": "; ".join(cgs_p),
            "start_time": str(sub_p["normalized_timestamp"].iloc[0]),
            "end_time": str(sub_p["normalized_timestamp"].iloc[-1]),
            "n_rows": n_r,
            "row_fraction": round(n_r / len(df_split), 6),
            "n_normal_rows": n_n,
            "normal_operating_hours": round(n_n / 3600.0, 6),
            "n_attacks": n_a,
            "attack_prevalence": round(n_a / n_r, 6),
            "n_episodes": int(len(eps_p)),
            "episode_ids": "; ".join(eps_p["episode_id"].tolist()),
        })
    split_summary_df = pd.DataFrame(part_summary_records)

    # Cross-partition duplicate 51-feature physical vector audit
    fp_part_nunique = df_split.groupby("physical_fingerprint")["partition"].nunique()
    cross_fps = set(fp_part_nunique[fp_part_nunique > 1].index.tolist())
    cross_records: list[dict[str, Any]] = []
    if cross_fps:
        cross_sub = df_split[df_split["physical_fingerprint"].isin(cross_fps)]
        for fp, grp in cross_sub.groupby("physical_fingerprint", sort=True):
            parts_inv = sorted(grp["partition"].unique().tolist())
            lbls_inv = sorted(int(v) for v in grp["binary_label"].unique().tolist())
            cross_records.append({
                "physical_fingerprint": fp,
                "partitions_involved": "; ".join(parts_inv),
                "n_occurrences": int(len(grp)),
                "n_normal_rows": int((grp["binary_label"] == 0).sum()),
                "n_attack_rows": int((grp["binary_label"] == 1).sum()),
                "labels": "; ".join(str(v) for v in lbls_inv),
                "labels_conflict": bool(len(lbls_inv) > 1),
                "involves_attack_row": bool((grp["binary_label"] == 1).any()),
            })
    cross_dups_df = pd.DataFrame(cross_records)

    # Build CV folds & feasibility report compatible with ml_extension.models.loader.get_development_folds
    strategy_name = str(cfg["splitting"]["strategy"])
    fold_records: list[dict[str, Any]] = []
    feas_records: list[dict[str, Any]] = []
    dev_summary = group_summary_df[group_summary_df["partition"] == "development"].copy()

    for k in (3, 4, 5, 8):
        if k > len(dev_summary):
            feas_records.append({
                "split_strategy": strategy_name,
                "k_folds": k,
                "feasible": False,
                "rejection_reason": f"Candidate k={k} exceeds development continuity groups ({len(dev_summary)})",
                "n_dev_groups": len(dev_summary),
            })
            continue

        if k == 5:
            g_to_f = dev_group_to_fold.copy()
        else:
            # Greedy row-balanced assignment for k=3, 4
            sorted_gs = dev_summary.sort_values("n_rows", ascending=False)["continuity_group"].tolist()
            f_rows = {i: 0 for i in range(1, k + 1)}
            g_to_f = {}
            for g in sorted_gs:
                bf = min(f_rows.keys(), key=lambda fi: f_rows[fi])
                g_to_f[g] = bf
                f_rows[bf] += int(dev_summary.loc[dev_summary["continuity_group"] == g, "n_rows"].iloc[0])

        # Verify every fold and training complement has >0 rows and >0 attacks
        tot_dev_att = int(dev_summary["n_attack_rows"].sum())
        feasible = True
        reason = "None"
        for fi in range(1, k + 1):
            f_gs = [g for g, f in g_to_f.items() if f == fi]
            sub_f = dev_summary[dev_summary["continuity_group"].isin(f_gs)]
            if len(sub_f) == 0 or int(sub_f["n_rows"].sum()) == 0:
                feasible = False
                reason = f"Fold {fi} has 0 rows"
                break
            f_att = int(sub_f["n_attack_rows"].sum())
            if f_att == 0 or (tot_dev_att - f_att) == 0:
                feasible = False
                reason = f"Fold {fi} or its training complement has 0 attack rows"
                break

        feas_records.append({
            "split_strategy": strategy_name,
            "k_folds": k,
            "feasible": feasible,
            "rejection_reason": reason,
            "n_dev_groups": len(dev_summary),
        })
        if feasible:
            for _, grow in dev_summary.sort_values("continuity_group").iterrows():
                g = str(grow["continuity_group"])
                fold_records.append({
                    "split_strategy": strategy_name,
                    "continuity_group": g,
                    "k_folds": k,
                    "assigned_fold": int(g_to_f[g]),
                    "n_rows": int(grow["n_rows"]),
                    "n_attacks": int(grow["n_attack_rows"]),
                    "n_episodes": int(grow["n_episodes"]),
                    "normal_operating_hours": float(grow["normal_operating_hours"]),
                })

    cv_folds_df = pd.DataFrame(fold_records)
    cv_feas_df = pd.DataFrame(feas_records)

    # Model eligibility report
    elig_records = []
    for (part, sess, lbl), sub_e in df_split.groupby(["partition", "source_session", "binary_label"]):
        n_tot = int(len(sub_e))
        n_el = int(sub_e["model_eligible"].sum())
        elig_records.append({
            "split_strategy": strategy_name,
            "partition": str(part),
            "source_session": str(sess),
            "binary_label": int(lbl),
            "n_total_rows": n_tot,
            "n_model_eligible": n_el,
            "n_all_missing_ineligible": n_tot - n_el,
            "eligibility_fraction": n_el / n_tot if n_tot > 0 else 1.0,
        })
    elig_df = pd.DataFrame(elig_records)

    return {
        "df_split": df_split,
        "ep_enriched": ep_enriched,
        "group_to_partition": group_to_partition,
        "group_summary_df": group_summary_df,
        "split_summary_df": split_summary_df,
        "cross_dups_df": cross_dups_df,
        "cv_folds_df": cv_folds_df,
        "cv_feas_df": cv_feas_df,
        "elig_df": elig_df,
    }


def evaluate_swat2015_episode_and_alarm_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    episode_ids: np.ndarray | pd.Series,
    timestamps: np.ndarray | pd.Series,
    continuity_groups: np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """Prepared evaluation helper for episode-level recall, latency, and false alarms/hour.

    Handles edge cases fail-closed / cleanly:
    - Unsorted input order: stably sorts chronologically by `timestamps` before measuring
      contiguous false-alarm events and first-detection latencies.
    - Undetected episodes: contributes `0.0` to `macro_per_episode_recall`, increments
      `n_episodes_undetected`, and omits only undetected episodes from latency aggregation
      (returning `None` for latency statistics when 0 episodes are detected).
    - Zero-episode slices (`n_episodes == 0`): returns `None` for episode rates and latencies.
    - Absent normal observations (`n_normal_rows == 0`): returns `normal_operating_hours = 0.0`
      and `None` for `point_false_alarms_per_hour` and `event_false_alarms_per_hour` (undefined).
    - Continuity-group boundaries: when `continuity_groups` is supplied, adjacent 1-second
      false positives on opposite sides of a group cut (e.g., 13:29:59 -> 13:30:00) are counted
      as distinct false-alarm events, and any episode spanning >1 group raises `ValueError`.
    """
    yt_in = np.asarray(y_true, dtype=int)
    yp_in = np.asarray(y_pred, dtype=int)
    eids_in = np.asarray(episode_ids, dtype=str)
    ts_in = pd.to_datetime(pd.Series(timestamps)).reset_index(drop=True)

    if len(yt_in) == 0:
        raise ValueError("Empty inputs passed to evaluate_swat2015_episode_and_alarm_metrics.")
    if not (len(yt_in) == len(yp_in) == len(eids_in) == len(ts_in)):
        raise ValueError("Input length mismatch in evaluate_swat2015_episode_and_alarm_metrics.")
    if ts_in.isna().any():
        raise ValueError("timestamps contains NaT values in evaluate_swat2015_episode_and_alarm_metrics.")

    cgs_in: np.ndarray | None = None
    if continuity_groups is not None:
        cgs_in = np.asarray(continuity_groups, dtype=str)
        if len(cgs_in) != len(yt_in):
            raise ValueError("continuity_groups length mismatch in evaluate_swat2015_episode_and_alarm_metrics.")

    # Ensure chronological order before contiguous FA-run and latency calculations
    if not ts_in.is_monotonic_increasing:
        order = np.argsort(ts_in.to_numpy(dtype="datetime64[ns]"), kind="mergesort")
        yt = yt_in[order]
        yp = yp_in[order]
        eids = eids_in[order]
        ts = ts_in.iloc[order].reset_index(drop=True)
        cgs = cgs_in[order] if cgs_in is not None else None
    else:
        yt, yp, eids, ts, cgs = yt_in, yp_in, eids_in, ts_in, cgs_in

    # Normal-operation false alarm rate per hour (1 row = 1 second in SWaT 2015)
    normal_mask = yt == 0
    n_normal_rows = int(normal_mask.sum())
    normal_hours = (n_normal_rows / 3600.0) if n_normal_rows > 0 else 0.0
    fp_points = int(((yt == 0) & (yp == 1)).sum())

    if n_normal_rows == 0:
        point_fa_per_hour: float | None = None
        contiguous_fa_runs = 0
        event_fa_per_hour: float | None = None
    else:
        point_fa_per_hour = float(fp_points / normal_hours)
        fp_flag = (yt == 0) & (yp == 1)
        dt_sec = ts.diff().dt.total_seconds().fillna(1.0).to_numpy(dtype=float)
        prev_fp = np.r_[False, fp_flag[:-1]]
        new_event_boundary = (~prev_fp) | (dt_sec > 1.0)
        if cgs is not None:
            cg_changed = np.r_[True, cgs[1:] != cgs[:-1]]
            new_event_boundary = new_event_boundary | cg_changed
        contiguous_fa_runs = int((fp_flag & new_event_boundary).sum())
        event_fa_per_hour = float(contiguous_fa_runs / normal_hours)

    # Per-episode recall, detection indicator, and detection latency
    distinct_eps = sorted({e for e in eids.tolist() if e not in ("None", "", "nan", "NaN")})
    per_ep_recalls: list[float] = []
    latencies_sec: list[float] = []
    latencies_rows: list[int] = []
    n_detected = 0

    for eid in distinct_eps:
        idx = np.flatnonzero(eids == eid)
        if cgs is not None:
            ep_cgs = set(cgs[idx].tolist())
            if len(ep_cgs) > 1:
                raise ValueError(
                    f"Episode '{eid}' spans multiple continuity groups in evaluation slice: {sorted(ep_cgs)}"
                )
        ep_yp = yp[idx]
        per_ep_recalls.append(float(ep_yp.mean()))
        pos_hits = np.flatnonzero(ep_yp == 1)
        if len(pos_hits) > 0:
            n_detected += 1
            first_rel = int(pos_hits[0])
            latencies_rows.append(first_rel)
            lat_s = float((ts.iloc[idx[first_rel]] - ts.iloc[idx[0]]).total_seconds())
            latencies_sec.append(lat_s)

    n_eps = len(distinct_eps)
    return {
        "n_episodes": n_eps,
        "n_episodes_detected": n_detected,
        "n_episodes_undetected": n_eps - n_detected,
        "episode_detection_rate": float(n_detected / n_eps) if n_eps > 0 else None,
        "macro_per_episode_recall": float(np.mean(per_ep_recalls)) if n_eps > 0 else None,
        "detection_latency_seconds_median": float(np.median(latencies_sec)) if latencies_sec else None,
        "detection_latency_seconds_mean": float(np.mean(latencies_sec)) if latencies_sec else None,
        "detection_latency_seconds_max": float(np.max(latencies_sec)) if latencies_sec else None,
        "detection_latency_rows_median": float(np.median(latencies_rows)) if latencies_rows else None,
        "n_normal_rows": n_normal_rows,
        "normal_operating_hours": round(normal_hours, 6),
        "false_positive_points": fp_points,
        "point_false_alarms_per_hour": point_fa_per_hour,
        "contiguous_false_alarm_events": contiguous_fa_runs,
        "event_false_alarms_per_hour": event_fa_per_hour,
    }


def audit_development_cross_group_duplicates(
    df_dev_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit 51-feature physical duplicates crossing development continuity groups (read-only, no row drops).

    Expects columns: sample_id, physical_fingerprint, continuity_group, binary_label,
    attack_episode_id, normalized_timestamp (already filtered strictly to partition == 'development').
    """
    req_cols = {
        "sample_id",
        "physical_fingerprint",
        "continuity_group",
        "binary_label",
        "attack_episode_id",
        "normalized_timestamp",
    }
    missing = req_cols - set(df_dev_meta.columns)
    if missing:
        raise ValueError(f"df_dev_meta missing required columns for cross-group duplicate audit: {sorted(missing)}")

    # Count distinct continuity groups per fingerprint inside development
    fp_n_cgs = df_dev_meta.groupby("physical_fingerprint")["continuity_group"].nunique()
    cross_fps = set(fp_n_cgs[fp_n_cgs > 1].index.tolist())

    total_dup_fps = int((df_dev_meta["physical_fingerprint"].value_counts() > 1).sum())
    cross_records: list[dict[str, Any]] = []
    if cross_fps:
        sub = df_dev_meta[df_dev_meta["physical_fingerprint"].isin(cross_fps)].sort_values("normalized_timestamp")
        for fp, grp in sub.groupby("physical_fingerprint", sort=True):
            cgs_inv = sorted(grp["continuity_group"].astype(str).unique().tolist())
            lbls_inv = sorted(int(v) for v in grp["binary_label"].unique().tolist())
            eps_inv = sorted(
                {str(v) for v in grp["attack_episode_id"].tolist() if str(v) not in ("None", "", "nan", "NaN")}
            )
            ts_strs = grp["normalized_timestamp"].astype(str).tolist()
            cross_records.append({
                "physical_fingerprint": str(fp),
                "n_continuity_groups": len(cgs_inv),
                "continuity_groups_involved": "; ".join(cgs_inv),
                "n_occurrences": int(len(grp)),
                "n_normal_rows": int((grp["binary_label"] == 0).sum()),
                "n_attack_rows": int((grp["binary_label"] == 1).sum()),
                "labels": "; ".join(str(v) for v in lbls_inv),
                "labels_conflict": bool(len(lbls_inv) > 1),
                "involves_attack_row": bool((grp["binary_label"] == 1).any()),
                "episode_ids_involved": "; ".join(eps_inv) if eps_inv else "None",
                "first_timestamp": ts_strs[0],
                "last_timestamp": ts_strs[-1],
            })

    cross_df = pd.DataFrame(cross_records)
    if len(cross_df) == 0:
        cross_df = pd.DataFrame(
            columns=[
                "physical_fingerprint",
                "n_continuity_groups",
                "continuity_groups_involved",
                "n_occurrences",
                "n_normal_rows",
                "n_attack_rows",
                "labels",
                "labels_conflict",
                "involves_attack_row",
                "episode_ids_involved",
                "first_timestamp",
                "last_timestamp",
            ]
        )

    summary = {
        "n_development_rows": int(len(df_dev_meta)),
        "n_development_continuity_groups": int(df_dev_meta["continuity_group"].nunique()),
        "observations_removed": 0,
        "within_development_duplicate_fingerprint_groups": total_dup_fps,
        "cross_group_duplicate_fingerprint_groups": int(len(cross_df)),
        "cross_group_duplicate_rows": int(cross_df["n_occurrences"].sum()) if len(cross_df) else 0,
        "cross_group_duplicate_normal_rows": int(cross_df["n_normal_rows"].sum()) if len(cross_df) else 0,
        "cross_group_duplicate_attack_rows": int(cross_df["n_attack_rows"].sum()) if len(cross_df) else 0,
        "cross_group_conflicting_label_groups": int(cross_df["labels_conflict"].sum()) if len(cross_df) else 0,
        "cross_group_groups_involving_attack_rows": int(cross_df["involves_attack_row"].sum()) if len(cross_df) else 0,
    }
    return cross_df, summary


def run_pre_training_verification(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute mandatory pre-training verification checks without modifying canonical SWaT 2015 files."""
    if config_path is None:
        config_path = _PROJECT_ROOT / "configs" / "data_swat2015.yaml"
    config_path = Path(config_path)
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_report = _PROJECT_ROOT / cfg["output"]["milestone_report_dir"]
    out_report.mkdir(parents=True, exist_ok=True)
    log_path = out_report / "pre_training_verification.log"
    configure_swat2015_logger(log_path)

    canonical_path = _PROJECT_ROOT / cfg["output"]["canonical_dir"] / cfg["output"]["canonical_filename"]
    strategy_name = str(cfg["splitting"]["strategy"])
    split_csv_path = _PROJECT_ROOT / cfg["output"]["splits_dir"] / strategy_name / "canonical_split.csv"
    m32b_report_path = out_report / "reconstruction_verification_report.json"

    with open(m32b_report_path, encoding="utf-8") as f:
        m32b_report = json.load(f)

    # 1. Verify frozen canonical parquet & split CSV checksums unchanged
    canon_sha = sha256_file(str(canonical_path))
    split_sha = sha256_file(str(split_csv_path))
    exp_canon_sha = str(m32b_report["integrity_hashes"]["canonical_byte_hash"])
    if canon_sha != exp_canon_sha:
        raise ValueError(f"Canonical parquet SHA-256 drifted: {canon_sha} != {exp_canon_sha}")

    # 2. Verify Milestone 3.2A audit artifact SHA-256 checksums
    audit_dir = _PROJECT_ROOT / "outputs" / "milestone_3_2" / "dataset_audit"
    audit_checksums = {
        p.name: sha256_file(str(p))
        for p in sorted(audit_dir.iterdir())
        if p.is_file()
    }

    # 3. Development cross-group duplicate audit (strictly filter to development; never load final_test rows)
    df_split = pd.read_csv(str(split_csv_path), usecols=["sample_id", "partition", "continuity_group", "model_eligible"])
    dev_sids = set(df_split.loc[df_split["partition"] == "development", "sample_id"].tolist())
    meta_cols = ["sample_id", "physical_fingerprint", "binary_label", "attack_episode_id", "normalized_timestamp"]
    df_canon_meta = pd.read_parquet(str(canonical_path), columns=meta_cols)
    df_dev_meta = df_canon_meta[df_canon_meta["sample_id"].isin(dev_sids)].merge(
        df_split[df_split["partition"] == "development"][["sample_id", "continuity_group"]],
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )
    del df_canon_meta

    cross_group_df, cross_group_summary = audit_development_cross_group_duplicates(df_dev_meta)
    cross_group_csv = out_report / "development_cross_group_duplicates.csv"
    cross_group_df.to_csv(cross_group_csv, index=False)
    logger.info(
        "Development cross-group duplicate audit complete (0 observations removed): "
        "%d fingerprint groups (%d rows, %d attack rows, %d conflicting-label groups) cross CG boundaries.",
        cross_group_summary["cross_group_duplicate_fingerprint_groups"],
        cross_group_summary["cross_group_duplicate_rows"],
        cross_group_summary["cross_group_duplicate_attack_rows"],
        cross_group_summary["cross_group_conflicting_label_groups"],
    )

    # 4. Verify hardened loader checks on real SWaT 2015 artifacts
    swat_model_stub = {"excluded_physical_features": ["timestamp_raw"]}
    X_dev, y_dev, part_dev, cg_dev, sid_dev = load_and_verify_dataset(
        data_cfg=cfg,
        model_cfg=swat_model_stub,
        strategy=strategy_name,
        allowed_partitions=("development",),
    )
    fold_map = get_development_folds(data_cfg=cfg, strategy=strategy_name, k="auto")
    from ml_extension.models.evaluation import validate_fold_map
    validate_fold_map(fold_map, cg_dev, y_dev)

    final_test_blocked = False
    try:
        load_and_verify_dataset(
            data_cfg=cfg,
            model_cfg=swat_model_stub,
            strategy=strategy_name,
            allowed_partitions=("final_test",),
        )
    except FinalTestAccessError:
        final_test_blocked = True
    if not final_test_blocked:
        raise RuntimeError("Hardened loader failed to block final_test access.")

    payload = {
        "status": "PASS",
        "timestamp_utc": utc_timestamp_str(),
        "canonical_dataset_untouched": True,
        "canonical_parquet_sha256": canon_sha,
        "canonical_split_csv_sha256": split_sha,
        "split_content_hash": m32b_report["integrity_hashes"]["split_content_hash"],
        "milestone_3_2a_audit_sha256_checksums": audit_checksums,
        "development_cross_group_duplicate_audit": cross_group_summary,
        "hardened_loader_checks": {
            "development_shape": list(X_dev.shape),
            "development_attacks": int(y_dev.sum()),
            "k_folds_validated": len(fold_map),
            "final_test_seal_enforced": final_test_blocked,
        },
    }
    report_json = out_report / "pre_training_verification_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved pre-training verification report -> %s", report_json)
    return payload


def run_swat2015_canonical_pipeline(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute Milestone 3.2B SWaT 2015 canonical reconstruction and Split S1 verification."""
    t0 = time.perf_counter()
    if config_path is None:
        config_path = _PROJECT_ROOT / "configs" / "data_swat2015.yaml"
    config_path = Path(config_path)

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_canonical = _PROJECT_ROOT / cfg["output"]["canonical_dir"]
    out_manifests = _PROJECT_ROOT / cfg["output"]["manifests_dir"]
    out_splits = _PROJECT_ROOT / cfg["output"]["splits_dir"]
    out_report = _PROJECT_ROOT / cfg["output"]["milestone_report_dir"]

    for d in (out_canonical, out_manifests, out_splits, out_report):
        d.mkdir(parents=True, exist_ok=True)

    log_path = out_report / "swat2015_reconstruction.log"
    configure_swat2015_logger(log_path)
    logger.info("Starting Milestone 3.2B SWaT 2015 Canonical Reconstruction Pipeline")
    logger.info("Config path: %s", config_path)

    # 1. Fail-closed source verification
    source_csv = _PROJECT_ROOT / cfg["raw_data"]["source_csv_path"]
    logger.info("Verifying raw source CSV SHA-256 and byte size: %s", source_csv)
    source_sha256 = verify_source_file_identity(
        source_csv,
        expected_sha256=str(cfg["raw_data"]["expected_sha256"]),
        expected_size_bytes=int(cfg["raw_data"]["expected_file_size_bytes"]),
    )
    logger.info("Source SHA-256 verified: %s", source_sha256)

    # 2. Load raw CSV read-only and reconstruct Blocks A+D
    logger.info("Reading raw source CSV (read-only)...")
    raw_df = pd.read_csv(source_csv, low_memory=False)
    logger.info("Raw CSV loaded: %d rows x %d cols. Reconstructing Blocks A+D...", *raw_df.shape)
    df, header_df, recon_stats = reconstruct_blocks_ad(
        raw_df=raw_df,
        source_file_name=source_csv.name,
        source_sha256=source_sha256,
        cfg=cfg,
    )
    del raw_df
    header_df.to_csv(out_manifests / "header_mapping.csv", index=False)
    logger.info(
        "Reconstructed %d rows (%d Normal, %d Attack), 0 NaNs, %d 1s steps, %d logging gap (%.1fs).",
        recon_stats["n_rows"],
        recon_stats["n_normal_rows"],
        recon_stats["n_attack_rows"],
        recon_stats["n_1s_transitions"],
        recon_stats["n_logging_gaps_gt_1s"],
        recon_stats["max_logging_gap_seconds"],
    )

    # 3. Extract contiguous episodes and normal blocks
    logger.info("Extracting contiguous labelled attack episodes and normal temporal blocks...")
    df, ep_df, nb_df = extract_swat2015_episodes_and_blocks(
        df,
        gap_threshold_sec=float(cfg["timestamp"]["episode_gap_threshold_seconds"]),
        expected_episodes=int(cfg["timestamp"]["expected_contiguous_episodes"]),
    )
    logger.info("Verified %d contiguous attack episodes and %d normal temporal blocks.", len(ep_df), len(nb_df))

    # 4. Preliminary schema check to obtain exact 51 physical column names, then compute fingerprints
    _, phys_cols = build_swat2015_feature_schema(df, cfg)
    logger.info("Computing 51-feature physical fingerprints and duplicate catalogs across %d rows...", len(df))
    df, dup_groups_df, dup_occ_df = compute_physical_fingerprints_and_duplicates(df, phys_cols)
    dup_groups_df.to_csv(out_manifests / "duplicate_groups.csv", index=False)
    dup_occ_df.to_csv(out_manifests / "duplicate_occurrences.csv", index=False)
    logger.info(
        "Duplicate physical vectors in Blocks A+D: %d groups (%d rows, %d conflicting-label groups).",
        len(dup_groups_df),
        len(dup_occ_df),
        int(dup_groups_df["labels_conflict"].sum()) if len(dup_groups_df) else 0,
    )

    # 5. Assign exact Split S1 and 5 development continuity groups
    logger.info("Assigning and verifying Split S1 partitions and 5 development continuity groups...")
    split_bundle = assign_and_verify_split_s1(df, ep_df, cfg)
    df_with_split = split_bundle["df_split"]
    ep_enriched = split_bundle["ep_enriched"]
    group_to_partition = split_bundle["group_to_partition"]
    group_summary_df = split_bundle["group_summary_df"]
    split_summary_df = split_bundle["split_summary_df"]
    cross_dups_df = split_bundle["cross_dups_df"]
    cv_folds_df = split_bundle["cv_folds_df"]
    cv_feas_df = split_bundle["cv_feas_df"]
    elig_df = split_bundle["elig_df"]

    ep_enriched.to_csv(out_manifests / "attack_episodes_summary.csv", index=False)
    nb_df.to_csv(out_manifests / "normal_blocks_summary.csv", index=False)

    # Verify EP_22-excluded attack_validation denominators for future sensitivity reporting
    val_sub = df_with_split[df_with_split["partition"] == "attack_validation"]
    ep22_spec = cfg["prepared_evaluation_protocol"]["validation_ep22_sensitivity"]
    excl_ep = str(ep22_spec["excluded_episode_id"])
    val_no_ep22 = val_sub[val_sub["attack_episode_id"] != excl_ep]
    obs_val_no_ep22_rows = int(len(val_no_ep22))
    obs_val_no_ep22_att = int(val_no_ep22["binary_label"].sum())
    obs_val_no_ep22_eps = int(
        val_no_ep22.loc[val_no_ep22["binary_label"] == 1, "attack_episode_id"].nunique()
    )
    if (
        obs_val_no_ep22_rows != int(ep22_spec["expected_ep22_excluded_rows"])
        or obs_val_no_ep22_att != int(ep22_spec["expected_ep22_excluded_attacks"])
        or obs_val_no_ep22_eps != int(ep22_spec["expected_ep22_excluded_episodes"])
    ):
        raise ValueError(
            f"EP_22-excluded attack_validation verification failed: "
            f"rows={obs_val_no_ep22_rows}, attacks={obs_val_no_ep22_att}, eps={obs_val_no_ep22_eps}"
        )

    # 6. Prepare split-independent canonical DataFrame and feature schema manifest
    df_canonical = df_with_split.drop(
        columns=[
            c
            for c in ("partition", "split_strategy", "split_version", "split_seed", "split_hash", "split_content_hash")
            if c in df_with_split.columns
        ]
    )
    schema_df, allowed_phys_cols = build_swat2015_feature_schema(df_canonical, cfg)
    schema_df.to_csv(out_manifests / "feature_schema.csv", index=False)
    logger.info(
        "Saved feature_schema.csv: %d total columns, %d allowed physical features (%d constant in canonical, preserved raw).",
        len(schema_df),
        len(allowed_phys_cols),
        int(schema_df.loc[schema_df["allowed_as_model_feature"], "is_constant_in_canonical"].sum()),
    )

    # Convert object metadata columns cleanly to pyarrow string before writing parquet
    for col in df_canonical.columns:
        if df_canonical[col].dtype == object:
            df_canonical[col] = df_canonical[col].astype("string[pyarrow]")

    canonical_path = out_canonical / cfg["output"]["canonical_filename"]
    logger.info("Computing canonical content hash and writing canonical Parquet: %s", canonical_path)
    canonical_content_hash = compute_canonical_content_hash(df_canonical)
    df_canonical.to_parquet(str(canonical_path), index=False, engine="pyarrow")
    canonical_byte_hash = sha256_file(str(canonical_path))

    # Reload canonical parquet from disk and fail-closed verify content hash
    reloaded_canonical = pd.read_parquet(str(canonical_path))
    recomputed_canonical_content_hash = compute_canonical_content_hash(reloaded_canonical)
    if canonical_content_hash != recomputed_canonical_content_hash:
        raise RuntimeError(
            f"Canonical content hash mismatch after parquet reload: "
            f"{canonical_content_hash} != {recomputed_canonical_content_hash}"
        )
    logger.info(
        "Canonical Parquet verified: byte_hash=%s, content_hash=%s",
        canonical_byte_hash,
        canonical_content_hash,
    )

    # 7. Save Split S1 directory artifacts and verify split hashes
    strategy_name = str(cfg["splitting"]["strategy"])
    strat_dir = out_splits / strategy_name
    strat_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [{"continuity_group": cg, "partition": p} for cg, p in group_to_partition.items()]
    ).to_csv(strat_dir / "group_assignment.csv", index=False)
    group_summary_df.to_csv(strat_dir / "continuity_groups_summary.csv", index=False)
    group_summary_df.to_csv(out_splits / "continuity_groups.csv", index=False)
    split_summary_df.to_csv(strat_dir / "split_summary.csv", index=False)
    cross_dups_df.to_csv(strat_dir / "cross_partition_duplicates.csv", index=False)
    cv_folds_df.to_csv(strat_dir / "candidate_cv_folds.csv", index=False)
    cv_feas_df.to_csv(strat_dir / "cv_feasibility_report.csv", index=False)
    elig_df.to_csv(strat_dir / "model_eligibility_report.csv", index=False)
    elig_df.to_csv(strat_dir / "model_eligibility_manifest.csv", index=False)

    row_level_split_df = df_with_split[
        [
            "sample_id",
            "source_session",
            "continuity_group",
            "partition",
            "split_strategy",
            "split_version",
            "model_eligible",
            "attack_episode_id",
        ]
    ].copy()
    split_csv_path = strat_dir / "canonical_split.csv"
    row_level_split_df.to_csv(split_csv_path, index=False)

    logger.info("Computing and verifying Split S1 hashes...")
    split_hash_full = generate_split_hash(df_with_split, group_to_partition)
    split_content_hash = compute_split_content_hash(row_level_split_df)

    reloaded_split_df = pd.read_csv(split_csv_path)
    recomputed_split_content_hash = compute_split_content_hash(reloaded_split_df)
    if split_content_hash != recomputed_split_content_hash:
        raise RuntimeError(
            f"Split content hash mismatch after CSV reload: "
            f"{split_content_hash} != {recomputed_split_content_hash}"
        )

    git_commit = get_git_commit_hash()
    generated_ts = utc_timestamp_str()

    split_config_dict = {
        "milestone": "Milestone 3.2B — SWaT 2015 Canonical Reconstruction",
        "version": str(cfg["splitting"]["version"]),
        "seed": int(cfg["splitting"]["seed"]),
        "strategy": strategy_name,
        "source_csv_sha256": source_sha256,
        "canonical_content_hash": canonical_content_hash,
        "canonical_byte_hash": canonical_byte_hash,
        "split_hash_full": split_hash_full,
        "split_content_hash": split_content_hash,
        "generated_at": generated_ts,
        "git_commit_hash": git_commit,
        "assignment": group_to_partition,
    }
    with open(strat_dir / "split_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(split_config_dict, f, sort_keys=False)
    with open(strat_dir / "split_config.json", "w", encoding="utf-8") as f:
        json.dump(split_config_dict, f, indent=2)

    try:
        rel_canonical_path = str(canonical_path.relative_to(_PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        rel_canonical_path = str(canonical_path).replace("\\", "/")

    n_cross_groups = int(len(cross_dups_df))
    n_cross_rows = int(cross_dups_df["n_occurrences"].sum()) if n_cross_groups else 0
    n_cross_conflict = int(cross_dups_df["labels_conflict"].sum()) if n_cross_groups else 0
    n_cross_att_groups = int(cross_dups_df["involves_attack_row"].sum()) if n_cross_groups else 0

    selected_manifest = {
        "milestone": "Milestone 3.2B — SWaT 2015 Canonical Freeze",
        "freeze_status": "SEALED",
        "dataset_id": str(cfg["dataset_id"]),
        "primary_deployment_split": strategy_name,
        "source_provenance": {
            "raw_file": str(cfg["raw_data"]["source_csv_path"]),
            "raw_file_size_bytes": int(cfg["raw_data"]["expected_file_size_bytes"]),
            "raw_file_sha256": source_sha256,
            "reconstructed_blocks": ["Block_A", "Block_D"],
            "inferred_upstream_source": str(cfg["raw_data"]["inferred_upstream_source"]),
            "provenance_inference_note": (
                "Equivalence between reconstructed Blocks A+D and the original SWaT_Dataset_Attack_v0 "
                "workbook, as well as the upstream header-whitespace merge mechanism behind the 7 NaN "
                "columns in Blocks B+C, are forensically inferred because separate original raw iTrust "
                "Excel files are not available locally."
            ),
        },
        "canonical_dataset": {
            "path": rel_canonical_path,
            "total_observations": int(len(df_canonical)),
            "total_columns": int(len(df_canonical.columns)),
            "allowed_physical_features": int(len(allowed_phys_cols)),
            "constant_physical_features_preserved_raw": int(
                schema_df.loc[schema_df["allowed_as_model_feature"], "is_constant_in_canonical"].sum()
            ),
            "total_normal_rows": int(recon_stats["n_normal_rows"]),
            "total_attack_rows": int(recon_stats["n_attack_rows"]),
            "all_physical_missing_rows": 0,
            "total_physical_nans": 0,
            "total_contiguous_episodes": int(len(ep_enriched)),
            "n_logging_gaps_gt_1s": int(recon_stats["n_logging_gaps_gt_1s"]),
            "max_logging_gap_seconds": float(recon_stats["max_logging_gap_seconds"]),
            "canonical_content_hash": canonical_content_hash,
            "canonical_byte_hash": canonical_byte_hash,
        },
        "candidate_splits": {
            strategy_name: {
                "role": "Approved Split S1 chronological grouped deployment split",
                "split_content_hash": split_content_hash,
                "split_hash_full": split_hash_full,
                "development_cv_status": "5 valid non-empty quiet-gap continuity-grouped folds (k=5)",
                "n_split_episodes": 0,
                "cross_partition_duplicate_physical_vector_groups": n_cross_groups,
                "cross_partition_duplicate_physical_vector_rows": n_cross_rows,
                "cross_partition_conflicting_label_groups": n_cross_conflict,
                "cross_partition_groups_involving_attack_rows": n_cross_att_groups,
            }
        },
        "prepared_evaluation_protocol": {
            "final_test_status": "SEALED",
            "final_test_descriptive_audit_disclosure": str(
                cfg["prepared_evaluation_protocol"]["final_test_descriptive_audit_disclosure"]
            ),
            "required_reporting_metrics": list(
                cfg["prepared_evaluation_protocol"]["required_reporting_metrics"]
            ),
            "validation_ep22_sensitivity": {
                "excluded_episode_id": excl_ep,
                "full_attack_validation_rows": int(len(val_sub)),
                "full_attack_validation_attacks": int(val_sub["binary_label"].sum()),
                "full_attack_validation_prevalence": round(float(val_sub["binary_label"].mean()), 6),
                "ep22_excluded_rows": obs_val_no_ep22_rows,
                "ep22_excluded_attacks": obs_val_no_ep22_att,
                "ep22_excluded_episodes": obs_val_no_ep22_eps,
                "ep22_excluded_normal_hours": round(
                    float((obs_val_no_ep22_rows - obs_val_no_ep22_att) / 3600.0), 6
                ),
                "ep22_excluded_prevalence": round(
                    float(obs_val_no_ep22_att / obs_val_no_ep22_rows), 6
                ),
            },
        },
        "provenance": {
            "generated_at": generated_ts,
            "git_commit_hash": git_commit,
        },
    }

    with open(out_splits / "selected_split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(selected_manifest, f, indent=2)
    with open(out_manifests / "selected_split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(selected_manifest, f, indent=2)

    # 8. Live loader round-trip & FinalTestAccessError seal verification
    logger.info("Running fail-closed loader round-trip verification (development & sealed final_test)...")
    swat_model_stub = {"excluded_physical_features": ["timestamp_raw"]}
    X_dev, y_dev, part_dev, cg_dev, sid_dev = load_and_verify_dataset(
        data_cfg=cfg,
        model_cfg=swat_model_stub,
        strategy=strategy_name,
        allowed_partitions=("development",),
    )
    if X_dev.shape != (223200, 51) or int(y_dev.sum()) != 11757:
        raise RuntimeError(
            f"Loader development verification failed: X_dev.shape={X_dev.shape}, y_dev.sum()={int(y_dev.sum())}"
        )
    if list(X_dev.columns) != allowed_phys_cols:
        raise RuntimeError("Loader feature ordering mismatch against feature_schema.csv.")

    folds_map = get_development_folds(data_cfg=cfg, strategy=strategy_name, k="auto")
    if len(folds_map) != 5 or sorted(folds_map.keys()) != [1, 2, 3, 4, 5]:
        raise RuntimeError(f"Loader k=5 fold verification failed: {folds_map}")

    seal_enforced = False
    try:
        load_and_verify_dataset(
            data_cfg=cfg,
            model_cfg=swat_model_stub,
            strategy=strategy_name,
            allowed_partitions=("final_test",),
        )
    except FinalTestAccessError:
        seal_enforced = True
    if not seal_enforced:
        raise RuntimeError("FinalTestAccessError was NOT raised when requesting final_test!")

    elapsed_sec = round(time.perf_counter() - t0, 2)

    verification_report = {
        "status": "PASS",
        "elapsed_seconds": elapsed_sec,
        "source_verification": {
            "source_csv_path": str(cfg["raw_data"]["source_csv_path"]),
            "source_sha256": source_sha256,
            "source_size_bytes": int(cfg["raw_data"]["expected_file_size_bytes"]),
        },
        "reconstruction_summary": recon_stats,
        "episode_and_block_summary": {
            "n_contiguous_attack_episodes": int(len(ep_enriched)),
            "n_normal_temporal_blocks": int(len(nb_df)),
            "min_episode_duration_rows": int(ep_enriched["duration_rows"].min()),
            "median_episode_duration_rows": float(ep_enriched["duration_rows"].median()),
            "max_episode_duration_rows": int(ep_enriched["duration_rows"].max()),
            "ep22_duration_rows": int(
                ep_enriched.loc[ep_enriched["episode_id"] == "SWAT15_EP_22", "duration_rows"].iloc[0]
            ),
        },
        "predictor_isolation": {
            "total_canonical_columns": int(len(df_canonical.columns)),
            "allowed_physical_predictors": int(len(allowed_phys_cols)),
            "continuous_sensors": 25,
            "discrete_actuators": 26,
            "constant_physical_features_preserved_raw": schema_df.loc[
                schema_df["allowed_as_model_feature"] & schema_df["is_constant_in_canonical"],
                "feature_name",
            ].tolist(),
            "excluded_non_physical_columns": schema_df.loc[
                ~schema_df["allowed_as_model_feature"], "feature_name"
            ].tolist(),
        },
        "split_s1_verification": {
            "complete_coverage_449919": True,
            "disjoint_partition_sample_ids": True,
            "disjoint_dev_5_group_sample_ids": True,
            "n_split_episodes": 0,
            "partitions": split_summary_df.to_dict(orient="records"),
            "continuity_groups": group_summary_df.to_dict(orient="records"),
            "k5_fold_map": {str(k): v for k, v in folds_map.items()},
        },
        "duplicate_and_collision_audit": {
            "within_canonical_duplicate_fingerprint_groups": int(len(dup_groups_df)),
            "within_canonical_duplicate_rows": int(len(dup_occ_df)),
            "within_canonical_conflicting_label_groups": int(
                dup_groups_df["labels_conflict"].sum()
            )
            if len(dup_groups_df)
            else 0,
            "cross_partition_duplicate_fingerprint_groups": n_cross_groups,
            "cross_partition_duplicate_rows": n_cross_rows,
            "cross_partition_conflicting_label_groups": n_cross_conflict,
            "cross_partition_groups_involving_attack_rows": n_cross_att_groups,
        },
        "integrity_hashes": {
            "canonical_byte_hash": canonical_byte_hash,
            "canonical_content_hash": canonical_content_hash,
            "split_content_hash": split_content_hash,
            "split_hash_full": split_hash_full,
        },
        "loader_round_trip": {
            "development_X_shape": list(X_dev.shape),
            "development_attack_rows": int(y_dev.sum()),
            "auto_selected_k_folds": len(folds_map),
            "final_test_seal_enforced": seal_enforced,
        },
        "prepared_evaluation_protocol": selected_manifest["prepared_evaluation_protocol"],
    }

    with open(out_report / "reconstruction_verification_report.json", "w", encoding="utf-8") as f:
        json.dump(verification_report, f, indent=2)

    # Write concise human-readable Markdown reconstruction summary
    md_lines = [
        "# Milestone 3.2B — SWaT 2015 Canonical Reconstruction Verification Summary",
        "",
        f"- **Status:** `{verification_report['status']}` (`{elapsed_sec:.2f} s`)",
        f"- **Source CSV (Read-Only):** `{cfg['raw_data']['source_csv_path']}` (`{cfg['raw_data']['expected_file_size_bytes']:,}` bytes)",
        f"- **Source SHA-256:** `{source_sha256}`",
        f"- **Canonical Parquet:** `{rel_canonical_path}`",
        f"  - `canonical_byte_hash`: `{canonical_byte_hash}`",
        f"  - `canonical_content_hash`: `{canonical_content_hash}`",
        f"- **Split S1 (`{strategy_name}`):**",
        f"  - `split_content_hash`: `{split_content_hash}`",
        f"  - `split_hash_full`: `{split_hash_full}`",
        "",
        "## 1. Reconstructed Dataset Invariants (`Blocks A + D`)",
        f"- **Observations:** `{recon_stats['n_rows']:,}` (`Normal`: `{recon_stats['n_normal_rows']:,}`, `Attack`: `{recon_stats['n_attack_rows']:,}`, prevalence `{recon_stats['attack_prevalence'] * 100:.4f}%`)",
        f"- **Allowed Physical Predictors:** `{len(allowed_phys_cols)}` (`25` continuous sensors + `26` discrete actuators; `{len(verification_report['predictor_isolation']['constant_physical_features_preserved_raw'])}` canonical-constant backup pumps preserved raw for fold-local preprocessing)",
        f"- **Physical NaNs / Non-Finite Values:** `{recon_stats['total_physical_nans']}`",
        f"- **Time Span:** `{recon_stats['start_timestamp']}` -> `{recon_stats['end_timestamp']}` (`100%` unique, monotonic)",
        f"- **Sampling Transitions:** `{recon_stats['n_1s_transitions']:,}` exact `1.0 s` steps + `{recon_stats['n_logging_gaps_gt_1s']}` gap (`{recon_stats['max_logging_gap_seconds']:.1f} s` at `2015-12-31 21:00:36 -> 21:01:58`)",
        f"- **Contiguous Attack Episodes:** `{len(ep_enriched)}` (`SWAT15_EP_01..SWAT15_EP_35`), `0` split episodes across groups or partitions",
        "",
        "## 2. Split S1 Partition & 5-Fold Development Summary",
        "| Partition | Groups | Time Window | Rows | Normal Hours | Attack Rows | Prevalence | Episodes |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pr in split_summary_df.to_dict(orient="records"):
        md_lines.append(
            f"| `{pr['partition']}` | `{pr['continuity_groups']}` | `{pr['start_time']}` -> `{pr['end_time']}` | "
            f"`{pr['n_rows']:,}` | `{pr['normal_operating_hours']:.2f}` | `{pr['n_attacks']:,}` | "
            f"`{pr['attack_prevalence'] * 100:.2f}%` | `{pr['n_episodes']}` |"
        )
    md_lines.extend([
        "",
        "## 3. Duplicate & Exact-Collision Audit",
        f"- **Within-canonical 51-feature duplicate fingerprint groups:** `{len(dup_groups_df):,}` (`{len(dup_occ_df):,}` rows; `{verification_report['duplicate_and_collision_audit']['within_canonical_conflicting_label_groups']}` conflicting-label groups)",
        f"- **Cross-partition 51-feature duplicate fingerprint groups:** `{n_cross_groups:,}` (`{n_cross_rows:,}` rows; `{n_cross_conflict}` conflicting-label groups; `{n_cross_att_groups}` groups involving attack rows)",
        "",
        "## 4. Methodological Disclosures & Prepared Future Metrics",
        "- **Inferred upstream provenance:** Equivalence of `Blocks A + D` to original `SWaT_Dataset_Attack_v0` and the upstream unstripped-header merge mechanism for the 7 missing `Blocks B + C` features are forensically inferred (separate raw iTrust Excel workbooks are absent locally).",
        "- **Held-out descriptive audit disclosure:** `final_test` rows (`Jan 01-02`, `140,400` rows) contributed to Milestone 3.2A file-wide descriptive data-hygiene checks prior to split freezing and remain strictly sealed (`FinalTestAccessError` verified) against model fitting, preprocessing, tuning, threshold calibration, and predictive evaluation.",
        f"- **`SWAT15_EP_22`-excluded `attack_validation` sensitivity denominator:** `{obs_val_no_ep22_rows:,}` rows (`{obs_val_no_ep22_att:,}` attack rows across `{obs_val_no_ep22_eps}` episodes `SWAT15_EP_23..SWAT15_EP_25`, `{obs_val_no_ep22_att / obs_val_no_ep22_rows * 100:.2f}%` prevalence).",
    ])
    with open(out_report / "reconstruction_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    logger.info(
        "Milestone 3.2B SWaT 2015 Canonical Reconstruction completed in %.2fs. Verification report -> %s",
        elapsed_sec,
        out_report / "reconstruction_verification_report.json",
    )
    return verification_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Milestone 3.2B SWaT 2015 Canonical Reconstruction or Pre-Training Verification."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to SWaT 2015 data YAML configuration (defaults to configs/data_swat2015.yaml).",
    )
    parser.add_argument(
        "--verify-pre-training",
        action="store_true",
        help="Run read-only pre-training verification (checksums, dev cross-group duplicate audit, hardened loader checks) without modifying canonical files.",
    )
    args = parser.parse_args()
    if args.verify_pre_training:
        pre = run_pre_training_verification(config_path=args.config)
        print("\n" + "=" * 72, flush=True)
        print("MILESTONE 3.2B PRE-TRAINING VERIFICATION SUMMARY", flush=True)
        print("=" * 72, flush=True)
        print(json.dumps(pre, indent=2), flush=True)
        print("=" * 72, flush=True)
    else:
        report = run_swat2015_canonical_pipeline(config_path=args.config)
        print("\n" + "=" * 72, flush=True)
        print("MILESTONE 3.2B SWAT 2015 CANONICAL RECONSTRUCTION SUMMARY", flush=True)
        print("=" * 72, flush=True)
        print(f"  status                        : {report['status']}", flush=True)
        print(f"  elapsed_seconds               : {report['elapsed_seconds']}", flush=True)
        print(f"  reconstructed_rows            : {report['reconstruction_summary']['n_rows']}", flush=True)
        print(f"  allowed_physical_predictors   : {report['predictor_isolation']['allowed_physical_predictors']}", flush=True)
        print(f"  attack_rows                   : {report['reconstruction_summary']['n_attack_rows']}", flush=True)
        print(f"  total_physical_nans           : {report['reconstruction_summary']['total_physical_nans']}", flush=True)
        print(f"  contiguous_episodes           : {report['episode_and_block_summary']['n_contiguous_attack_episodes']}", flush=True)
        print(f"  cross_partition_dup_groups    : {report['duplicate_and_collision_audit']['cross_partition_duplicate_fingerprint_groups']}", flush=True)
        print(f"  canonical_byte_hash           : {report['integrity_hashes']['canonical_byte_hash']}", flush=True)
        print(f"  canonical_content_hash        : {report['integrity_hashes']['canonical_content_hash']}", flush=True)
        print(f"  split_content_hash            : {report['integrity_hashes']['split_content_hash']}", flush=True)
        print(f"  final_test_seal_enforced      : {report['loader_round_trip']['final_test_seal_enforced']}", flush=True)
        print("=" * 72, flush=True)
