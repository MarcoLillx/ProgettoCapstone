"""Deterministic, episode-balanced source sampling for Milestone 4 evasion experiments.

Selects ONLY initially correctly detected attack rows (`y_true == 1` and
`p_attack >= tau_deploy`) per frozen victim, distributing selections round-robin
across distinct attack episodes so long episodes (e.g., EP_22) do not monopolize
the entire sample budget. The exact same `sample_id`s are reused across all four
attacks and both threat models for each victim.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def select_episode_balanced_tp_samples(
    df_preds: pd.DataFrame,
    episode_ids: np.ndarray | pd.Series,
    tau_deploy: float,
    max_samples: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Select up to `max_samples` eligible TP attack rows in an episode-balanced, deterministic way.

    Parameters
    ----------
    df_preds : pd.DataFrame
        Aligned table containing `sample_id`, `y_true`, `y_prob` (and optional `row_idx`).
    episode_ids : array-like
        Aligned `attack_episode_id` for each row in `df_preds`.
    tau_deploy : float
        Frozen deployment threshold defining initial detection (`y_prob >= tau_deploy`).
    max_samples : int
        Maximum number of source attack rows to select (uses all eligible when fewer exist).
    seed : int
        Deterministic random seed.

    Returns
    -------
    selected_df : pd.DataFrame
        Selected source rows with columns `row_idx`, `sample_id`, `episode_id`, `y_prob`.
    stats : dict[str, int]
        Summary counts (`n_total_attacks`, `n_eligible_tp`, `n_selected`,
        `n_eligible_episodes`, `n_selected_episodes`).
    """
    ep_arr = np.asarray(episode_ids, dtype=str)
    yt = df_preds["y_true"].to_numpy(dtype=int)
    yp = df_preds["y_prob"].to_numpy(dtype=float)

    eligible_mask = (yt == 1) & (yp >= float(tau_deploy))
    eligible_idx = np.flatnonzero(eligible_mask)
    n_total_att = int((yt == 1).sum())
    n_elig = int(len(eligible_idx))

    if n_elig == 0 or max_samples <= 0:
        empty = pd.DataFrame(columns=["row_idx", "sample_id", "episode_id", "y_prob"])
        return empty, {
            "n_total_attacks": n_total_att,
            "n_eligible_tp": 0,
            "n_selected": 0,
            "n_eligible_episodes": 0,
            "n_selected_episodes": 0,
        }

    elig_df = pd.DataFrame({
        "row_idx": eligible_idx,
        "sample_id": df_preds["sample_id"].to_numpy()[eligible_idx],
        "episode_id": ep_arr[eligible_idx],
        "y_prob": yp[eligible_idx],
    }).sort_values(["episode_id", "sample_id"]).reset_index(drop=True)

    distinct_eps = sorted(elig_df["episode_id"].unique().tolist())
    rng = np.random.default_rng(int(seed))

    # Build deterministic per-episode shuffled pools
    pools: dict[str, list[int]] = {}
    for eid in distinct_eps:
        idxs = elig_df.index[elig_df["episode_id"] == eid].to_numpy()
        perm = rng.permutation(len(idxs))
        pools[eid] = idxs[perm].tolist()

    # Round-robin across episodes until max_samples reached or all pools exhausted
    chosen_local: list[int] = []
    target_n = min(int(max_samples), n_elig)
    while len(chosen_local) < target_n:
        progressed = False
        for eid in distinct_eps:
            if len(chosen_local) >= target_n:
                break
            if pools[eid]:
                chosen_local.append(pools[eid].pop(0))
                progressed = True
        if not progressed:
            break

    selected_df = elig_df.iloc[chosen_local].sort_values(["episode_id", "sample_id"]).reset_index(drop=True)
    stats = {
        "n_total_attacks": n_total_att,
        "n_eligible_tp": n_elig,
        "n_selected": int(len(selected_df)),
        "n_eligible_episodes": int(len(distinct_eps)),
        "n_selected_episodes": int(selected_df["episode_id"].nunique()),
    }
    return selected_df, stats
