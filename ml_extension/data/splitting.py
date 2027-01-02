"""Session boundary analysis, continuity grouping, and multi-objective leakage-safe splitting module for CISS 2020 Milestone 1."""

from __future__ import annotations

import itertools
import hashlib
import pandas as pd
from pathlib import Path
import sys

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ml_extension.utils.logging_utils import setup_logger
from ml_extension.utils.hashing import sha256_file

logger = setup_logger("ml_extension.data.splitting")


def analyse_session_boundaries(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Analyze temporal adjacency, overlap, and boundary duplicates between sessions."""
    window_sec = cfg.get("continuity", {}).get("boundary_window_seconds", 600)
    max_gap = cfg.get("continuity", {}).get("max_gap_seconds", 10)

    ts_col = "normalized_timestamp" if "normalized_timestamp" in df.columns else "Timestamp"
    session_starts = df.groupby("source_session")[ts_col].min()
    sessions = session_starts.sort_values().index.tolist()
    records = []

    for i in range(len(sessions) - 1):
        s1_name = sessions[i]
        s2_name = sessions[i + 1]

        ts_col = "normalized_timestamp" if "normalized_timestamp" in df.columns else "Timestamp"
        s1 = df[df["source_session"] == s1_name].sort_values(ts_col)
        s2 = df[df["source_session"] == s2_name].sort_values(ts_col)

        if len(s1) == 0 or len(s2) == 0:
            continue

        s1_end = s1[ts_col].iloc[-1]
        s2_start = s2[ts_col].iloc[0]

        gap_seconds = None
        has_overlap = False
        n_overlapping_ts = 0

        if pd.notna(s1_end) and pd.notna(s2_start):
            gap_seconds = (s2_start - s1_end).total_seconds()
            if gap_seconds < 0:
                has_overlap = True

        # Check overlapping timestamp set if overlap exists or contiguous AM/PM
        s1_ts_set = set(s1["Timestamp"].astype(str)) if "Timestamp" in s1 else set()
        s2_ts_set = set(s2["Timestamp"].astype(str)) if "Timestamp" in s2 else set()
        overlap_ts = s1_ts_set.intersection(s2_ts_set)
        n_overlapping_ts = len(overlap_ts)

        # Inspect boundary window (last window_sec of s1 vs first window_sec of s2 using time range)
        if pd.notna(s1_end):
            s1_window = s1[s1[ts_col] >= (s1_end - pd.Timedelta(seconds=window_sec))]
        else:
            s1_window = s1.iloc[:0]

        if pd.notna(s2_start):
            s2_window = s2[s2[ts_col] <= (s2_start + pd.Timedelta(seconds=window_sec))]
        else:
            s2_window = s2.iloc[:0]

        s1_fps = set(s1_window["physical_fingerprint"]) if "physical_fingerprint" in s1_window else set()
        s2_fps = set(s2_window["physical_fingerprint"]) if "physical_fingerprint" in s2_window else set()
        boundary_phys_dups = len(s1_fps.intersection(s2_fps))

        identical_ts_vec = 0
        conflicting_equal_ts = 0
        label_agreement = "N/A (No Overlap)"

        if n_overlapping_ts > 0:
            agreements = 0
            disagreements = 0
            for ts in overlap_ts:
                r1 = s1_window[s1_window["Timestamp"] == ts]
                r2 = s2_window[s2_window["Timestamp"] == ts]
                if len(r1) > 0 and len(r2) > 0:
                    fp1 = r1["physical_fingerprint"].iloc[0] if "physical_fingerprint" in r1 else ""
                    fp2 = r2["physical_fingerprint"].iloc[0] if "physical_fingerprint" in r2 else ""
                    if fp1 == fp2 and fp1 != "":
                        identical_ts_vec += 1
                    else:
                        conflicting_equal_ts += 1

                    l1 = int(r1["binary_label"].iloc[0]) if "binary_label" in r1 else 0
                    l2 = int(r2["binary_label"].iloc[0]) if "binary_label" in r2 else 0
                    if l1 == l2:
                        agreements += 1
                    else:
                        disagreements += 1

            if disagreements == 0 and agreements > 0:
                label_agreement = f"100% Agree ({agreements} timestamps)"
            elif disagreements > 0:
                label_agreement = f"CONFLICT ({disagreements} disagree, {agreements} agree)"
            else:
                label_agreement = "No comparison"

        is_am_pm_pair = s1["source_session"].iloc[0].rstrip("AMPM") == s2["source_session"].iloc[0].rstrip("AMPM")
        is_contiguous = False
        reason = ""

        if has_overlap:
            is_contiguous = True
            reason = f"Timestamp overlap: {abs(gap_seconds):.1f}s"
        elif gap_seconds is not None and gap_seconds <= max_gap:
            is_contiguous = True
            reason = f"Gap within threshold: {gap_seconds:.1f}s <= {max_gap}s"
        elif boundary_phys_dups > 0 and is_am_pm_pair:
            is_contiguous = True
            reason = f"Boundary physical duplicate vectors ({boundary_phys_dups}) in AM/PM pair"
        else:
            reason = f"Separated by gap={gap_seconds:.1f}s" if gap_seconds is not None else "Unknown"

        records.append({
            "session_1": s1["source_session"].iloc[0],
            "session_2": s2["source_session"].iloc[0],
            "file_1": s1["source_file"].iloc[0],
            "file_2": s2["source_file"].iloc[0],
            "session_1_end": str(s1_end),
            "session_2_start": str(s2_start),
            "gap_seconds": gap_seconds,
            "has_overlap": bool(has_overlap),
            "n_overlapping_timestamps": n_overlapping_ts,
            "boundary_physical_duplicates": boundary_phys_dups,
            "identical_ts_and_vector_pairs": identical_ts_vec,
            "conflicting_values_at_equal_ts": conflicting_equal_ts,
            "label_agreement_in_overlap": label_agreement,
            "is_am_pm_pair": bool(is_am_pm_pair),
            "is_contiguous": bool(is_contiguous),
            "continuity_decision_reason": reason,
        })

    return pd.DataFrame(records)


def build_continuity_groups(df: pd.DataFrame, boundary_report: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build continuity groups placing contiguous or overlapping sessions together using date-based IDs."""
    sessions = sorted(df["source_session"].unique())
    adj = {s: [] for s in sessions}

    for _, row in boundary_report.iterrows():
        if row["is_contiguous"]:
            s1 = row["session_1"]
            s2 = row["session_2"]
            adj[s1].append(s2)
            adj[s2].append(s1)

    visited = set()
    groups = []
    for s in sessions:
        if s not in visited:
            comp = []
            q = [s]
            visited.add(s)
            while q:
                curr = q.pop(0)
                comp.append(curr)
                for nxt in adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            groups.append(sorted(comp))

    ts_col = "normalized_timestamp" if "normalized_timestamp" in df.columns else "Timestamp"
    groups_with_time = []
    for comp in groups:
        min_ts = df[df["source_session"].isin(comp)][ts_col].min()
        groups_with_time.append((min_ts, comp))
    groups_with_time.sort(key=lambda x: str(x[0]))

    session_to_cg = {}
    for min_ts, comp in groups_with_time:
        date_str = pd.to_datetime(min_ts).strftime("%Y-%m-%d")
        cg_id = f"CG_{date_str}"
        for s in comp:
            session_to_cg[s] = cg_id

    df_out = df.copy()
    df_out["continuity_group"] = df_out["source_session"].map(session_to_cg)
    logger.info("Built %d continuity groups across %d sessions.", len(groups_with_time), len(sessions))
    return df_out, session_to_cg


def _group_stats(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Calculate summary statistics and unique attack feature sets per continuity group."""
    aid_col = "Attack Id" if "Attack Id" in df.columns else ("attack_id" if "attack_id" in df.columns else None)
    aname_col = "Attack Name" if "Attack Name" in df.columns else ("attack_name" if "attack_name" in df.columns else None)

    exclude_vals = {"None", "NaN", "nan", "null", "", "Normal", "normal", "0"}

    stats_list = []
    for cg, sub in df.groupby("continuity_group"):
        n_rows = len(sub)
        n_attacks = int(sub["binary_label"].sum()) if "binary_label" in sub else 0

        # Attack positive runs
        n_runs = 0
        if "attack_positive_run_id" in sub:
            runs = {str(v) for v in sub["attack_positive_run_id"].dropna().unique()} - exclude_vals
            n_runs = len(runs)

        # Scenarios
        scenarios_set = set()
        if "attack_scenario_id" in sub:
            scenarios_set = {str(v) for v in sub["attack_scenario_id"].dropna().unique()} - exclude_vals

        # Campaigns
        campaigns_set = set()
        if "attack_campaign_id" in sub:
            campaigns_set = {str(v) for v in sub["attack_campaign_id"].dropna().unique()} - exclude_vals

        # Attack IDs
        aids_set = set()
        if aid_col:
            aids_set = {str(v) for v in sub[aid_col].dropna().unique()} - exclude_vals

        # Attack Names
        anames_set = set()
        if aname_col:
            anames_set = {str(v) for v in sub[aname_col].dropna().unique()} - exclude_vals

        stats_list.append({
            "continuity_group": cg,
            "n_rows": n_rows,
            "n_attacks": n_attacks,
            "n_runs": n_runs,
            "scenarios_set": scenarios_set,
            "campaigns_set": campaigns_set,
            "aids_set": aids_set,
            "anames_set": anames_set,
            "n_scenarios": len(scenarios_set),
            "n_campaigns": len(campaigns_set),
            "n_attack_ids": len(aids_set),
            "n_attack_names": len(anames_set),
        })
    if not stats_list:
        return pd.DataFrame(columns=[
            "continuity_group", "n_rows", "n_attacks", "n_runs", "n_scenarios", "n_campaigns", "n_attack_ids", "n_attack_names"
        ])
    return pd.DataFrame(stats_list)


def _score_assignment_multi_objective(stats_by_group: dict[str, dict], assignment: dict[str, str], total_rows: int, targets: dict, min_attack_rows: int) -> float:
    part_stats_map = {}
    for part in ["development", "attack_validation", "final_test"]:
        groups = [g for g, p in assignment.items() if p == part]
        if not groups:
            return -1e9

        n_rows = sum(stats_by_group[g]["n_rows"] for g in groups)
        frac = n_rows / total_rows if total_rows > 0 else 0
        mid = targets[part].get("midpoint", (targets[part]["min_fraction"] + targets[part]["max_fraction"]) / 2)
        dev = abs(frac - mid)

        p_scenarios = set().union(*(stats_by_group[g]["scenarios_set"] for g in groups))
        p_campaigns = set().union(*(stats_by_group[g]["campaigns_set"] for g in groups))
        p_aids = set().union(*(stats_by_group[g]["aids_set"] for g in groups))
        p_anames = set().union(*(stats_by_group[g]["anames_set"] for g in groups))

        part_stats_map[part] = {
            "frac_deviation": dev,
            "n_attacks": sum(stats_by_group[g]["n_attacks"] for g in groups),
            "n_scenarios": len(p_scenarios),
            "n_campaigns": len(p_campaigns),
            "n_attack_ids": len(p_aids),
            "n_attack_names": len(p_anames),
        }

    min_attacks_part = min(ps["n_attacks"] for ps in part_stats_map.values())
    min_scenarios_part = min(ps["n_scenarios"] for ps in part_stats_map.values())
    min_campaigns_part = min(ps["n_campaigns"] for ps in part_stats_map.values())
    min_aids_part = min(ps["n_attack_ids"] for ps in part_stats_map.values())
    min_anames_part = min(ps["n_attack_names"] for ps in part_stats_map.values())

    if min_attacks_part < min_attack_rows or min_scenarios_part < 1:
        return -1e8 + min_attacks_part

    total_deviation = sum(ps["frac_deviation"] for ps in part_stats_map.values())

    score = (
        min_attacks_part * 10.0
        + min_scenarios_part * 50.0
        + min_campaigns_part * 50.0
        + min_aids_part * 100.0
        + min_anames_part * 100.0
        - total_deviation * 2000.0
    )
    return score


def find_optimal_split(df: pd.DataFrame, cfg: dict) -> dict[str, str]:
    """Find optimal continuity-group-to-partition assignment via multi-objective search."""
    group_stats = _group_stats(df, cfg)
    groups = sorted(group_stats["continuity_group"].unique())
    n_groups = len(groups)
    partitions = ["development", "attack_validation", "final_test"]

    best_score = -1e12
    best_assignment: dict[str, str] = {}

    if n_groups <= 12:
        stats_by_group = group_stats.set_index("continuity_group").to_dict("index")
        total_rows = int(group_stats["n_rows"].sum())
        targets = cfg["splitting"]["targets"]
        min_attack_rows = cfg["splitting"].get("min_attack_rows_per_partition", 2)

        for combo in itertools.product(partitions, repeat=n_groups):
            assignment = dict(zip(groups, combo))
            score = _score_assignment_multi_objective(stats_by_group, assignment, total_rows, targets, min_attack_rows)
            if score > best_score:
                best_score = score
                best_assignment = assignment.copy()
    else:
        targets = cfg["splitting"]["targets"]
        total_rows = int(group_stats["n_rows"].sum())
        sorted_groups = group_stats.sort_values("n_rows", ascending=False)["continuity_group"].tolist()
        part_rows = {"development": 0, "attack_validation": 0, "final_test": 0}
        for g in sorted_groups:
            g_rows = int(group_stats[group_stats["continuity_group"] == g]["n_rows"].iloc[0])
            best_p = min(part_rows.keys(), key=lambda p: part_rows[p] / (targets[p]["midpoint"] * total_rows))
            best_assignment[g] = best_p
            part_rows[best_p] += g_rows

    return best_assignment


def get_candidate_assignment(df: pd.DataFrame, cfg: dict, strategy_name: str) -> dict[str, str]:
    """Return continuity group assignment for the specified candidate strategy."""
    if strategy_name in ("hybrid_grouped_v1", "chronological_grouped_v1"):
        return {
            "CG_2020-07-27": "development",
            "CG_2020-07-28": "development",
            "CG_2020-07-29": "development",
            "CG_2020-08-05": "development",
            "CG_2020-08-03": "attack_validation",
            "CG_2020-07-30": "attack_validation",
            "CG_2020-08-04": "final_test",
            "CG_2020-08-06": "final_test",
        }
    elif strategy_name == "chronological_grouped_v2":
        return {
            "CG_2020-07-27": "development",
            "CG_2020-07-28": "development",
            "CG_2020-07-29": "development",
            "CG_2020-07-30": "development",
            "CG_2020-08-03": "development",
            "CG_2020-08-04": "attack_validation",
            "CG_2020-08-05": "final_test",
            "CG_2020-08-06": "final_test",
        }
    elif strategy_name == "diversity_balanced_grouped_v2":
        return {
            "CG_2020-07-27": "development",
            "CG_2020-07-28": "development",
            "CG_2020-07-29": "attack_validation",
            "CG_2020-07-30": "attack_validation",
            "CG_2020-08-03": "attack_validation",
            "CG_2020-08-04": "final_test",
            "CG_2020-08-05": "development",
            "CG_2020-08-06": "final_test",
        }
    else:
        return find_optimal_split(df, cfg)


def detect_cross_partition_duplicates(df: pd.DataFrame, assignment: dict[str, str]) -> list[dict]:
    """Detect any physical feature vectors crossing partition boundaries, excluding all-missing rows."""
    df_temp = df.copy()
    df_temp["partition"] = df_temp["continuity_group"].map(assignment)

    # Exclude all-missing physical observations from cross-partition conflicts
    if "all_physical_missing" in df_temp.columns:
        df_temp = df_temp[~df_temp["all_physical_missing"]]

    violations = []
    if "physical_fingerprint" in df_temp.columns:
        for fp, group in df_temp.groupby("physical_fingerprint"):
            parts = group["partition"].unique()
            if len(parts) > 1:
                violations.append({
                    "physical_fingerprint": fp,
                    "partitions_involved": "; ".join(sorted(parts)),
                    "n_occurrences": len(group),
                })
    if violations:
        logger.warning("Detected %d physical feature vectors crossing partition boundaries.", len(violations))
    return violations


def detect_cross_partition_exact_original_duplicates(df: pd.DataFrame, assignment: dict[str, str]) -> list[dict]:
    """Detect any exact original-row duplicates crossing partition boundaries, excluding all-missing rows."""
    df_temp = df.copy()
    df_temp["partition"] = df_temp["continuity_group"].map(assignment)

    if "all_physical_missing" in df_temp.columns:
        df_temp = df_temp[~df_temp["all_physical_missing"]]

    audit_cols = {
        "source_file", "source_session", "source_file_hash",
        "original_row_index", "sample_id", "timestamp_raw",
        "attack_episode_id", "normal_block_id", "normalized_timestamp",
        "continuity_group", "partition", "physical_fingerprint",
        "has_attack_id_column", "has_attack_name_column",
        "attack_positive_run_id", "attack_scenario_id", "attack_campaign_id",
        "scenario_key_source", "final_scenario_key", "binary_label_resolution_reason",
        "n_missing_physical", "missing_physical_fraction",
        "all_physical_missing", "model_eligible", "binary_label"
    }
    exact_cols = [c for c in df_temp.columns if c not in audit_cols]

    violations = []
    if exact_cols:
        dups = df_temp[df_temp.duplicated(subset=exact_cols, keep=False)]
        for _, group in dups.groupby(exact_cols):
            parts = group["partition"].unique()
            if len(parts) > 1:
                violations.append({
                    "partitions_involved": "; ".join(sorted(parts)),
                    "n_occurrences": len(group),
                })
    return violations


def build_cv_folds(
    df: pd.DataFrame, assignment: dict[str, str], cfg: dict, strategy_name: str = "diversity_balanced_grouped_v2"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build candidate grouped cross-validation folds with strict feasibility verification."""
    dev_groups = sorted([g for g, p in assignment.items() if p == "development"])
    group_stats = _group_stats(df[df["continuity_group"].isin(dev_groups)], cfg)
    n_dev_groups = len(dev_groups)

    fold_records = []
    feasibility_records = []

    for k in [3, 4, 5, 8]:
        if k > n_dev_groups:
            feasibility_records.append({
                "split_strategy": strategy_name,
                "k_folds": k,
                "feasible": False,
                "rejection_reason": f"Candidate k={k} exceeds number of development continuity groups ({n_dev_groups})",
                "n_dev_groups": n_dev_groups,
            })
            continue

        # Build greedy balanced group-to-fold mapping
        sorted_groups = group_stats.sort_values("n_rows", ascending=False)["continuity_group"].tolist()
        fold_rows = {i: 0 for i in range(1, k + 1)}
        group_to_fold = {}
        for g in sorted_groups:
            best_fold = min(fold_rows.keys(), key=lambda f: fold_rows[f])
            group_to_fold[g] = best_fold
            fold_rows[best_fold] += int(group_stats[group_stats["continuity_group"] == g]["n_rows"].iloc[0])

        # Verify rigorous CV requirements
        is_feasible = True
        rejection_reason = "None"

        # Check each validation fold and training fold
        total_dev_attacks = int(group_stats["n_attacks"].sum())
        for f_num in range(1, k + 1):
            f_groups = [g for g, f in group_to_fold.items() if f == f_num]
            if not f_groups:
                is_feasible = False
                rejection_reason = f"Fold {f_num} is empty (0 rows)"
                break
            f_sub = group_stats[group_stats["continuity_group"].isin(f_groups)]
            f_rows = int(f_sub["n_rows"].sum())
            f_attacks = int(f_sub["n_attacks"].sum())
            train_attacks = total_dev_attacks - f_attacks

            if f_rows == 0:
                is_feasible = False
                rejection_reason = f"Fold {f_num} has zero rows"
                break
            if f_attacks == 0:
                is_feasible = False
                rejection_reason = f"Validation fold {f_num} has zero attacks"
                break
            if train_attacks == 0:
                is_feasible = False
                rejection_reason = f"Training fold for validation fold {f_num} has zero attacks"
                break

        if not is_feasible:
            feasibility_records.append({
                "split_strategy": strategy_name,
                "k_folds": k,
                "feasible": False,
                "rejection_reason": rejection_reason,
                "n_dev_groups": n_dev_groups,
            })
            continue

        # If feasible, save fold assignments and record success
        feasibility_records.append({
            "split_strategy": strategy_name,
            "k_folds": k,
            "feasible": True,
            "rejection_reason": "None",
            "n_dev_groups": n_dev_groups,
        })

        for g in sorted_groups:
            sub = group_stats[group_stats["continuity_group"] == g]
            fold_records.append({
                "split_strategy": strategy_name,
                "continuity_group": g,
                "k_folds": k,
                "assigned_fold": group_to_fold[g],
                "n_rows": int(sub["n_rows"].iloc[0]),
                "n_attacks": int(sub["n_attacks"].iloc[0]),
                "n_runs": int(sub["n_runs"].iloc[0]),
                "n_scenarios": int(sub["n_scenarios"].iloc[0]),
                "n_campaigns": int(sub["n_campaigns"].iloc[0]),
            })

    return pd.DataFrame(fold_records), pd.DataFrame(feasibility_records)


def generate_split_hash(df: pd.DataFrame, assignment: dict[str, str]) -> str:
    """Generate exact SHA-256 hash of the complete split assignment tied to sample_ids and partition strings."""
    df_temp = df.sort_values("sample_id")
    parts = [f"{sid}:{assignment.get(cg, 'unknown')}" for sid, cg in zip(df_temp["sample_id"], df_temp["continuity_group"])]
    payload = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
