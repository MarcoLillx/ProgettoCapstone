"""Attack episode and normal temporal block extraction module for CISS 2020 Milestone 1."""

from __future__ import annotations

import pandas as pd
from pathlib import Path
import sys

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.utils.aliases import find_column_for_key
from ml_extension.utils.logging_utils import setup_logger

logger = setup_logger("ml_extension.data.episodes")


def extract_episodes_and_blocks(
    df: pd.DataFrame, cfg: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract both contiguous attack episodes and normal temporal blocks.

    Returns:
        (df_with_ids, episode_summary_df, normal_block_summary_df, pr_summary_df, scenario_summary_df, campaign_summary_df, campaign_sensitivity_df)
    """
    df_out = df.copy()
    df_out["attack_positive_run_id"] = "None"
    df_out["attack_scenario_id"] = "None"
    df_out["attack_campaign_id"] = "None"

    # Populate attack_scenario_id directly from final_scenario_key computed during labeling
    if "final_scenario_key" in df_out.columns:
        df_out.loc[df_out["binary_label"] == 1, "attack_scenario_id"] = df_out.loc[df_out["binary_label"] == 1, "final_scenario_key"]

    gap_threshold = cfg.get("timestamp", {}).get("episode_gap_threshold_seconds", 60)
    aid_col = find_column_for_key(df_out, "attack_id", cfg)
    aname_col = find_column_for_key(df_out, "attack_name", cfg)

    ep_records = []
    nb_records = []
    pr_records = []

    ep_counter = 0
    nb_counter = 0
    pr_counter = 0

    for session, sub in df_out.groupby("source_session"):
        sub_sorted = sub.sort_values("original_row_index")
        indices = sub_sorted.index.tolist()
        n = len(indices)

        if n == 0:
            continue

        ts_col = "normalized_timestamp" if "normalized_timestamp" in sub_sorted.columns else "Timestamp"

        # 1. Extract attack positive runs (contiguous binary_label == 1)
        pr_indices = []
        for i, idx in enumerate(indices):
            lbl = int(sub_sorted.loc[idx, "binary_label"])
            if lbl == 1:
                pr_indices.append(idx)
            if (lbl == 0 or i == n - 1) and pr_indices:
                pr_counter += 1
                pr_id = f"PR_{pr_counter:04d}"
                df_out.loc[pr_indices, "attack_positive_run_id"] = pr_id
                pr_records.append({
                    "positive_run_id": pr_id,
                    "source_session": session,
                    "start_time": str(sub_sorted.loc[pr_indices[0], ts_col]),
                    "end_time": str(sub_sorted.loc[pr_indices[-1], ts_col]),
                    "duration_rows": len(pr_indices),
                })
                pr_indices = []

        # 2. Extract episodes and normal blocks (existing legacy compatibility logic)
        curr_label = int(sub_sorted.loc[indices[0], "binary_label"])
        curr_block_indices = [indices[0]]
        curr_aid = str(sub_sorted.loc[indices[0], aid_col]) if aid_col else "None"
        curr_aname = str(sub_sorted.loc[indices[0], aname_col]) if aname_col else "None"

        for i in range(1, n):
            idx = indices[i]
            prev_idx = indices[i - 1]

            label = int(sub_sorted.loc[idx, "binary_label"])
            aid = str(sub_sorted.loc[idx, aid_col]) if aid_col else "None"
            aname = str(sub_sorted.loc[idx, aname_col]) if aname_col else "None"

            ts_curr = pd.to_datetime(sub_sorted.loc[idx, ts_col], errors="coerce")
            ts_prev = pd.to_datetime(sub_sorted.loc[prev_idx, ts_col], errors="coerce")
            if pd.notna(ts_curr) and pd.notna(ts_prev):
                gap = (ts_curr - ts_prev).total_seconds()
            else:
                gap = 1.0

            split_block = False
            if label != curr_label:
                split_block = True
            elif gap > gap_threshold:
                split_block = True
            elif label == 1 and aid != curr_aid and aid != "None" and curr_aid != "None":
                split_block = True

            if split_block:
                if curr_label == 1:
                    ep_counter += 1
                    ep_id = f"EP_{ep_counter:04d}"
                    df_out.loc[curr_block_indices, "attack_episode_id"] = ep_id
                    ep_records.append({
                        "episode_id": ep_id,
                        "source_session": session,
                        "start_time": str(sub_sorted.loc[curr_block_indices[0], ts_col]),
                        "end_time": str(sub_sorted.loc[curr_block_indices[-1], ts_col]),
                        "duration_rows": len(curr_block_indices),
                        "attack_id": curr_aid,
                        "attack_name": curr_aname,
                    })
                else:
                    nb_counter += 1
                    nb_id = f"NB_{nb_counter:04d}"
                    df_out.loc[curr_block_indices, "normal_block_id"] = nb_id
                    nb_records.append({
                        "block_id": nb_id,
                        "source_session": session,
                        "start_time": str(sub_sorted.loc[curr_block_indices[0], ts_col]),
                        "end_time": str(sub_sorted.loc[curr_block_indices[-1], ts_col]),
                        "duration_rows": len(curr_block_indices),
                    })

                curr_label = label
                curr_block_indices = [idx]
                curr_aid = aid
                curr_aname = aname
            else:
                curr_block_indices.append(idx)

        if curr_block_indices:
            if curr_label == 1:
                ep_counter += 1
                ep_id = f"EP_{ep_counter:04d}"
                df_out.loc[curr_block_indices, "attack_episode_id"] = ep_id
                ep_records.append({
                    "episode_id": ep_id,
                    "source_session": session,
                    "start_time": str(sub_sorted.loc[curr_block_indices[0], ts_col]),
                    "end_time": str(sub_sorted.loc[curr_block_indices[-1], ts_col]),
                    "duration_rows": len(curr_block_indices),
                    "attack_id": curr_aid,
                    "attack_name": curr_aname,
                })
            else:
                nb_counter += 1
                nb_id = f"NB_{nb_counter:04d}"
                df_out.loc[curr_block_indices, "normal_block_id"] = nb_id
                nb_records.append({
                    "block_id": nb_id,
                    "source_session": session,
                    "start_time": str(sub_sorted.loc[curr_block_indices[0], ts_col]),
                    "end_time": str(sub_sorted.loc[curr_block_indices[-1], ts_col]),
                    "duration_rows": len(curr_block_indices),
                })

    ep_df = pd.DataFrame(ep_records)
    nb_df = pd.DataFrame(nb_records)
    pr_df = pd.DataFrame(pr_records)

    # 3. Summarize Attack Scenarios (unique attack_scenario_id)
    scenario_records = []
    for sc_key, sub_sc in df_out[df_out["binary_label"] == 1].groupby("attack_scenario_id"):
        ts_col = "normalized_timestamp" if "normalized_timestamp" in sub_sc.columns else "Timestamp"
        scenario_records.append({
            "attack_scenario_id": sc_key,
            "source_session": str(sub_sc["source_session"].iloc[0]),
            "n_attack_rows": len(sub_sc),
            "start_time": str(sub_sc[ts_col].min()),
            "end_time": str(sub_sc[ts_col].max()),
        })
    scenario_df = pd.DataFrame(scenario_records)

    # 4. Campaign Clustering & Sensitivity Analysis
    campaign_threshold = cfg.get("timestamp", {}).get("campaign_gap_threshold_seconds", 3600)
    sensitivity_thresholds = cfg.get("timestamp", {}).get("campaign_gap_sensitivity_thresholds", [30, 60, 300, 3600])

    def _cluster_campaigns(thresh_seconds: float, assign_ids: bool = False) -> tuple[int, pd.DataFrame]:
        att_df = df_out[df_out["binary_label"] == 1].sort_values(["source_session", "original_row_index"])
        if len(att_df) == 0:
            return 0, pd.DataFrame()

        ts_col = "normalized_timestamp" if "normalized_timestamp" in att_df.columns else "Timestamp"
        c_records = []
        c_counter = 0
        curr_indices = []
        curr_session = None
        curr_sc = None
        curr_last_ts = None

        for idx, row in att_df.iterrows():
            sess = row["source_session"]
            sc = row["attack_scenario_id"]
            ts = pd.to_datetime(row[ts_col], errors="coerce")

            split_c = False
            if curr_session is None:
                split_c = True
            elif sess != curr_session or sc != curr_sc:
                split_c = True
            elif pd.notna(ts) and pd.notna(curr_last_ts) and (ts - curr_last_ts).total_seconds() > thresh_seconds:
                split_c = True

            if split_c and curr_indices:
                c_counter += 1
                c_id = f"AC_{c_counter:04d}"
                if assign_ids:
                    df_out.loc[curr_indices, "attack_campaign_id"] = c_id
                c_records.append({
                    "campaign_id": c_id,
                    "attack_scenario_id": curr_sc,
                    "source_session": curr_session,
                    "start_time": str(att_df.loc[curr_indices[0], ts_col]),
                    "end_time": str(att_df.loc[curr_indices[-1], ts_col]),
                    "duration_rows": len(curr_indices),
                })
                curr_indices = [idx]
                curr_session = sess
                curr_sc = sc
                curr_last_ts = ts
            elif split_c:
                curr_indices = [idx]
                curr_session = sess
                curr_sc = sc
                curr_last_ts = ts
            else:
                curr_indices.append(idx)
                curr_last_ts = ts

        if curr_indices:
            c_counter += 1
            c_id = f"AC_{c_counter:04d}"
            if assign_ids:
                df_out.loc[curr_indices, "attack_campaign_id"] = c_id
            c_records.append({
                "campaign_id": c_id,
                "attack_scenario_id": curr_sc,
                "source_session": curr_session,
                "start_time": str(att_df.loc[curr_indices[0], ts_col]),
                "end_time": str(att_df.loc[curr_indices[-1], ts_col]),
                "duration_rows": len(curr_indices),
            })

        return c_counter, pd.DataFrame(c_records)

    _, campaign_df = _cluster_campaigns(campaign_threshold, assign_ids=True)

    sens_records = []
    for thresh in sorted(sensitivity_thresholds):
        n_c, c_summary = _cluster_campaigns(float(thresh), assign_ids=False)
        if n_c > 0:
            sens_records.append({
                "gap_threshold_seconds": thresh,
                "n_campaigns": n_c,
                "mean_duration_rows": c_summary["duration_rows"].mean(),
                "max_duration_rows": c_summary["duration_rows"].max(),
                "n_singleton_campaigns": int((c_summary["duration_rows"] == 1).sum()),
            })
        else:
            sens_records.append({
                "gap_threshold_seconds": thresh,
                "n_campaigns": 0,
                "mean_duration_rows": 0.0,
                "max_duration_rows": 0,
                "n_singleton_campaigns": 0,
            })
    campaign_sensitivity_df = pd.DataFrame(sens_records)

    logger.info("Extracted %d attack positive runs, %d attack scenarios, and %d attack campaigns (thresh=%ds).", len(pr_df), len(scenario_df), len(campaign_df), campaign_threshold)
    return df_out, ep_df, nb_df, pr_df, scenario_df, campaign_df, campaign_sensitivity_df
