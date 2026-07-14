"""Per-session independent label validation and construction module for CISS 2020 Milestone 1."""

from __future__ import annotations

import pandas as pd
from pathlib import Path
import sys

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.utils.aliases import find_column_for_key
from ml_extension.utils.logging_utils import setup_logger

logger = setup_logger("ml_extension.data.labels")


def construct_labels(
    df: pd.DataFrame, cfg: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate label-source columns independently per session and assign binary_label.

    Returns:
        (df_labeled, session_validation_report_df, label_disagreement_report_df)
    """
    normal_values = set(cfg.get("label_columns", {}).get("normal_values", ["None", "", "nan", "NaN", "normal", "Normal"]))

    session_records = []
    disagreement_records = []
    df_labeled = df.copy()
    df_labeled["binary_label"] = 0
    df_labeled["has_attack_id_column"] = False
    df_labeled["has_attack_name_column"] = False

    for session, sub in df_labeled.groupby("source_session"):
        aid_col = find_column_for_key(sub, "attack_id", cfg)
        aname_col = find_column_for_key(sub, "attack_name", cfg)

        has_aid = aid_col is not None and sub[aid_col].notna().any()
        has_aname = aname_col is not None and sub[aname_col].notna().any()

        session_records.append({
            "source_session": session,
            "has_attack_id_column": has_aid,
            "has_attack_name_column": has_aname,
            "attack_id_column_name": aid_col if aid_col else "None",
            "attack_name_column_name": aname_col if aname_col else "None",
        })

        if not has_aid and not has_aname:
            msg = f"Session {session} has no label-source columns (neither Attack Id nor Attack Name)."
            if cfg.get("validation", {}).get("strict_labels", True):
                raise ValueError(msg)
            else:
                logger.error(msg)
                continue

        df_labeled.loc[sub.index, "has_attack_id_column"] = has_aid
        df_labeled.loc[sub.index, "has_attack_name_column"] = has_aname

        aid_series = sub[aid_col].fillna("None").astype(str).str.strip() if has_aid else pd.Series(["None"] * len(sub), index=sub.index)
        aname_series = sub[aname_col].fillna("None").astype(str).str.strip() if has_aname else pd.Series(["None"] * len(sub), index=sub.index)

        aid_is_attack = ~aid_series.isin(normal_values)
        aname_is_attack = ~aname_series.isin(normal_values)

        # Final label is positive if either column indicates an attack
        final_label = (aid_is_attack | aname_is_attack).astype(int)
        df_labeled.loc[sub.index, "binary_label"] = final_label

        # Compute scenario_key_source, final_scenario_key, and binary_label_resolution_reason
        sources = []
        keys = []
        reasons = []
        for idx in sub.index:
            aid_att = aid_is_attack.loc[idx]
            aname_att = aname_is_attack.loc[idx]
            aid_val = aid_series.loc[idx]
            aname_val = aname_series.loc[idx]

            if aid_att and aname_att:
                sources.append("Attack Id")
                keys.append(f"{session}__ID_{aid_val}")
                reasons.append("both_positive")
            elif aid_att:
                sources.append("Attack Id")
                keys.append(f"{session}__ID_{aid_val}")
                reasons.append("positive_attack_id")
            elif aname_att:
                sources.append("Attack Name")
                keys.append(f"{session}__NAME_{aname_val}")
                reasons.append("positive_attack_name")
            else:
                sources.append("None")
                keys.append("None")
                reasons.append("normal_both_negative")

        df_labeled.loc[sub.index, "scenario_key_source"] = sources
        df_labeled.loc[sub.index, "final_scenario_key"] = keys
        df_labeled.loc[sub.index, "binary_label_resolution_reason"] = reasons

        # Check disagreements between attack_id and attack_name
        disagree_mask = aid_is_attack != aname_is_attack
        if disagree_mask.any():
            for idx in sub.index[disagree_mask]:
                disagreement_records.append({
                    "sample_id": sub.loc[idx, "sample_id"] if "sample_id" in sub.columns else str(idx),
                    "source_session": session,
                    "Timestamp": str(sub.loc[idx, "Timestamp"]) if "Timestamp" in sub.columns else "",
                    "raw_attack_id_value": aid_series.loc[idx],
                    "raw_attack_name_value": aname_series.loc[idx],
                    "attack_id_raw": aid_series.loc[idx],
                    "attack_name_raw": aname_series.loc[idx],
                    "aid_indicates_attack": bool(aid_is_attack.loc[idx]),
                    "aname_indicates_attack": bool(aname_is_attack.loc[idx]),
                    "attack_id_is_attack": bool(aid_is_attack.loc[idx]),
                    "attack_name_is_attack": bool(aname_is_attack.loc[idx]),
                    "scenario_key_source": sources[sub.index.get_loc(idx)],
                    "final_scenario_key": keys[sub.index.get_loc(idx)],
                    "binary_label_resolution_reason": reasons[sub.index.get_loc(idx)],
                    "final_binary_label": int(final_label.loc[idx]),
                })

    report_df = pd.DataFrame(session_records)
    disagreement_df = pd.DataFrame(disagreement_records)
    return df_labeled, report_df, disagreement_df
