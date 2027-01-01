"""Reproducible vector PDF figure generator for the ML Course Project Paper.

Reads strictly from frozen/saved CSV, YAML, and JSON outputs without retraining
models, running attacks, or modifying any experimental artifact.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
FIG_DIR = PAPER_DIR / "figures"
PROJECT_ROOT = PAPER_DIR.parent.parent

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHORT_CLF = {
    "LogReg": "LogReg",
    "FeatureTokenTransformer": "Transformer",
    "RF": "RF",
    "XGB": "XGB",
    "DT": "DT",
}
SHORT_CFG = {"full_physical": "Full", "refined_physical": "Ref."}
ATTACK_ORDER = ["ZOO", "HopSkipJump", "Boundary", "Sign-OPT"]


def _model_label(fc: str, cn: str) -> str:
    return f"{SHORT_CLF[cn]} ({SHORT_CFG[fc]})"


def fig1_dataset_chronological_splits() -> None:
    """SWaT 2015 chronological split diagram (8 continuity groups, imbalance & episodes)."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/data_swat2015.yaml").read_text(encoding="utf-8"))
    cgs = cfg["splitting"]["continuity_groups"]

    labels = [f"{g['group_id'].replace('SWAT15_', '')}\n({g['start_ts'][5:10]})" for g in cgs]
    n_rows = np.array([g["expected_rows"] for g in cgs], dtype=float)
    n_att = np.array([g["expected_attacks"] for g in cgs], dtype=float)
    n_norm = n_rows - n_att
    prev_pct = 100.0 * n_att / n_rows
    n_eps = [g["expected_episodes"] for g in cgs]
    parts = [g["partition"] for g in cgs]

    part_colors = {
        "development": "#2b6cb0",
        "attack_validation": "#d97706",
        "final_test": "#2f855a",
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})
    x = np.arange(len(cgs))

    # Top: Normal vs Attack row counts (in thousands)
    bar_colors = [part_colors[p] for p in parts]
    ax1.bar(x, n_norm / 1000.0, color=bar_colors, alpha=0.35, edgecolor=bar_colors, linewidth=0.9, label="Normal rows")
    ax1.bar(x, n_att / 1000.0, bottom=n_norm / 1000.0, color=bar_colors, alpha=0.95, edgecolor="#1a202c", linewidth=0.6, label="Attack rows")

    for i in range(len(cgs)):
        ax1.text(i, n_rows[i] / 1000.0 + 1.8, f"{n_eps[i]} ep", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1a202c")

    # Partition dividers & annotations
    ax1.axvline(4.5, color="#4a5568", linestyle="--", linewidth=1.0)
    ax1.axvline(5.5, color="#4a5568", linestyle="--", linewidth=1.0)
    ax1.text(2.0, 121.0, "Development (5-Fold Grouped CV)\n223,200 rows | 5.27% attacks | 21 eps", ha="center", va="top", fontsize=7.5, color="#2b6cb0", fontweight="bold")
    ax1.text(5.0, 121.0, "Attack Val.\n86,319 rows\n43.5% att.", ha="center", va="top", fontsize=6.9, color="#b45309", fontweight="bold")
    ax1.text(6.5, 121.0, "Sealed Final Test\n140,400 rows | 3.78% att.\n10 eps", ha="center", va="top", fontsize=7.2, color="#276749", fontweight="bold")

    ax1.set_ylabel("Observations (thousands)")
    ax1.set_ylim(0, 126)
    ax1.set_title("SWaT 2015 Canonical Reconstruction (Blocks A+D, 449,919 rows): Chronological Split S1")
    ax1.grid(axis="y", alpha=0.25)

    # Bottom: Attack prevalence (%) per continuity group
    ax2.bar(x, prev_pct, color=bar_colors, alpha=0.88, edgecolor="#1a202c", linewidth=0.6)
    ax2.axvline(4.5, color="#4a5568", linestyle="--", linewidth=1.0)
    ax2.axvline(5.5, color="#4a5568", linestyle="--", linewidth=1.0)
    for i, pct in enumerate(prev_pct):
        ax2.text(i, pct + 1.2, f"{pct:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax2.set_ylabel("Attack Prevalence (%)")
    ax2.set_ylim(0, 52)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Chronological Continuity Group (Start Date in Dec 2015 – Jan 2016)")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_dataset_chronological_splits.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_clean_performance_overview() -> None:
    """Clean final_test Accuracy Paradox vs Attack F1, Recall, PR-AUC, and Episode Detection."""
    df = pd.read_csv(PROJECT_ROOT / "outputs/milestone_3_3/final_test_consolidated_results.csv")
    df = df.sort_values("development_rank")
    labels = [_model_label(r["feature_config"], r["classifier_name"]) for _, r in df.iterrows()]
    y = np.arange(len(df))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.1), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Accuracy vs Attack F1, Recall, PR-AUC
    h = 0.24
    ax1.barh(y - h, df["final_test_accuracy"] if "final_test_accuracy" in df else df["accuracy"], height=h, color="#cbd5e0", edgecolor="#4a5568", linewidth=0.5, label="Accuracy (96.2–96.8%)")
    ax1.barh(y, df["pr_auc"], height=h, color="#3182ce", label="Average Precision (AP)")
    ax1.barh(y + h, df["attack_f1"], height=h, color="#e53e3e", label="Attack F1")
    ax1.scatter(df["attack_recall"], y + h, color="#1a202c", s=16, zorder=5, label="Attack Recall")
    ax1.axvline(0.0378, color="#718096", linestyle=":", linewidth=0.9, label="AP baseline (0.038)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.04)
    ax1.set_xlabel("Metric Value (Final Test, 3.78% Attack Prevalence)")
    ax1.set_title("(a) Accuracy Paradox vs. Attack Metrics", pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=6.5)
    ax1.grid(axis="x", alpha=0.25)

    # Panel B: Episode Detection Rate & Macro Episode Recall
    h2 = 0.34
    ax2.barh(y - h2 / 2, df["episode_detection_rate"], height=h2, color="#2f855a", label="Episode Detection Rate")
    ax2.barh(y + h2 / 2, df["macro_per_episode_recall"], height=h2, color="#805ad5", label="Macro Episode Recall")
    for i, (_, r) in enumerate(df.iterrows()):
        ax2.text(r["episode_detection_rate"] + 0.015, i - h2 / 2, f"{int(r['n_episodes_detected'])}/10", va="center", fontsize=7.0, color="#22543d")
    ax2.set_xlim(0, 0.56)
    ax2.set_xlabel("Fraction of 10 Final-Test Attack Episodes")
    ax2.set_title("(b) Episode-Level Detection")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_clean_performance_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_learning_curves() -> None:
    """Training vs 5-Fold Grouped-CV Learning Curves (full_physical, 25/50/100%)."""
    lc = pd.read_csv(PROJECT_ROOT / "outputs/milestone_3_2/transformer_and_refinement/learning_curves/learning_curves_summary.csv")
    lc_full = lc[lc["feature_config"] == "full_physical"].copy()

    order = ["LogReg", "FeatureTokenTransformer", "RF", "XGB", "DT"]
    fig, axes = plt.subplots(1, 5, figsize=(9.2, 2.55), sharey=True)
    fracs = [25, 50, 100]

    for ax, clf in zip(axes, order):
        sub = lc_full[lc_full["classifier_name"] == clf].sort_values("fraction")
        x = sub["fraction"].to_numpy() * 100.0

        tr_ap, tr_ap_sd = sub["train_pr_auc_mean"].to_numpy(), sub["train_pr_auc_std"].to_numpy()
        va_ap, va_ap_sd = sub["val_pr_auc_mean"].to_numpy(), sub["val_pr_auc_std"].to_numpy()
        va_f1 = sub["val_attack_f1_mean"].to_numpy()

        ax.plot(x, tr_ap, "o-", color="#2b6cb0", linewidth=1.6, markersize=4, label="Train AP")
        ax.fill_between(x, np.clip(tr_ap - tr_ap_sd, 0, 1), np.clip(tr_ap + tr_ap_sd, 0, 1), color="#2b6cb0", alpha=0.15)
        ax.plot(x, va_ap, "s-", color="#e53e3e", linewidth=1.6, markersize=4, label="CV Val AP")
        ax.fill_between(x, np.clip(va_ap - va_ap_sd, 0, 1), np.clip(va_ap + va_ap_sd, 0, 1), color="#e53e3e", alpha=0.15)
        ax.plot(x, va_f1, "^--", color="#2f855a", linewidth=1.2, markersize=4, label="CV Val F1")
        ax.axhline(0.0524, color="#718096", linestyle=":", linewidth=0.8)

        ax.set_title(SHORT_CLF[clf])
        ax.set_xticks(fracs)
        ax.set_xlabel("Train (%)")
        ax.set_ylim(0, 1.04)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Score (Mean ± 1 SD across 5 Folds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "fig3_learning_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_full_vs_refined_comparison() -> None:
    """Full (43 feats) vs Refined (35 feats): Clean final_test F1/AP and Primary Adversarial ASR."""
    clean = pd.read_csv(PROJECT_ROOT / "outputs/milestone_3_3/final_test_consolidated_results.csv")
    fvr = pd.read_csv(PROJECT_ROOT / "outputs/milestone_4/final_test_evaluation/final_test_full_vs_refined_comparison.csv")
    fvr_p = fvr[fvr["threat_model"] == "sensor_only_bounded"].copy()

    clfs = ["LogReg", "FeatureTokenTransformer", "RF", "XGB", "DT"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.35), gridspec_kw={"width_ratios": [1.0, 1.25]})

    x = np.arange(len(clfs))
    w = 0.34
    f_f1 = [float(clean[(clean["classifier_name"] == c) & (clean["feature_config"] == "full_physical")]["attack_f1"].iloc[0]) for c in clfs]
    r_f1 = [float(clean[(clean["classifier_name"] == c) & (clean["feature_config"] == "refined_physical")]["attack_f1"].iloc[0]) for c in clfs]
    f_ap = [float(clean[(clean["classifier_name"] == c) & (clean["feature_config"] == "full_physical")]["pr_auc"].iloc[0]) for c in clfs]
    r_ap = [float(clean[(clean["classifier_name"] == c) & (clean["feature_config"] == "refined_physical")]["pr_auc"].iloc[0]) for c in clfs]

    ax1.bar(x - w / 2, f_f1, width=w, color="#2b6cb0", label="Full F1 (43 feats)")
    ax1.bar(x + w / 2, r_f1, width=w, color="#63b3ed", label="Refined F1 (35 feats)")
    ax1.scatter(x - w / 2, f_ap, color="#1a202c", marker="D", s=22, zorder=5, label="Full AP")
    ax1.scatter(x + w / 2, r_ap, color="#e53e3e", marker="o", s=22, zorder=5, label="Refined AP")
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_CLF[c] for c in clfs])
    ax1.set_ylim(0, 0.38)
    ax1.set_ylabel("Clean Final-Test Score")
    ax1.set_title("(a) Clean Attack F1 & Average Precision")
    ax1.legend(loc="upper right", fontsize=6.7, frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Delta ASR (Refined - Full) per attack under primary sensor_only_bounded
    atk_colors = {"ZOO": "#2b6cb0", "HopSkipJump": "#2f855a", "Boundary": "#d97706", "Sign-OPT": "#c53030"}
    bw = 0.19
    for j, atk in enumerate(ATTACK_ORDER):
        deltas = [
            float(fvr_p[(fvr_p["classifier_name"] == c) & (fvr_p["attack_name"] == atk)]["delta_asr_refined_minus_full"].iloc[0])
            for c in clfs
        ]
        ax2.bar(x + (j - 1.5) * bw, deltas, width=bw, color=atk_colors[atk], label=atk)

    ax2.axhline(0.0, color="#1a202c", linewidth=0.8)
    # Annotate shared sample_id counts above x-axis
    for i, c in enumerate(clfs):
        row0 = fvr_p[fvr_p["classifier_name"] == c].iloc[0]
        shared = int(row0["n_shared_selected_sample_ids"])
        att_n = int(row0["refined_n_attempted"])
        ax2.text(i, -0.34, f"shared:\n{shared}/{att_n}", ha="center", va="top", fontsize=6.5, color="#4a5568")

    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_CLF[c] for c in clfs])
    ax2.set_ylim(-0.46, 0.48)
    ax2.set_ylabel("Δ Conditional ASR (Refined − Full)")
    ax2.set_title("(b) Primary Sensor-Only ASR Shift (Non-Identical Pools)")
    ax2.legend(loc="upper right", ncol=2, fontsize=6.8, frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_full_vs_refined_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_adversarial_asr_heatmaps() -> None:
    """Conditional ASR Heatmaps: Primary sensor_only_bounded vs Secondary unconstrained_bounded_baseline."""
    df = pd.read_csv(PROJECT_ROOT / "outputs/milestone_4/final_test_evaluation/final_test_summary_by_model_attack_threat.csv")

    models = (
        df[["development_rank", "feature_config", "classifier_name", "n_eligible_tp", "n_attempted"]]
        .drop_duplicates()
        .sort_values("development_rank")
    )
    y_labels = [
        f"{_model_label(r['feature_config'], r['classifier_name'])}  [TP={int(r['n_eligible_tp'])}, n={int(r['n_attempted'])}]"
        for _, r in models.iterrows()
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.4), sharey=True, gridspec_kw={"wspace": 0.10})
    cmap = plt.get_cmap("YlOrRd")

    for ax, tm, title in (
        (ax1, "sensor_only_bounded", "(a) Primary: Sensor-Only Bounded"),
        (ax2, "unconstrained_bounded_baseline", "(b) Secondary: Unconstrained Baseline"),
    ):
        mat = np.zeros((len(models), len(ATTACK_ORDER)))
        mat_art = np.zeros((len(models), len(ATTACK_ORDER)))
        for i, (_, m) in enumerate(models.iterrows()):
            for j, atk in enumerate(ATTACK_ORDER):
                row = df[
                    (df["feature_config"] == m["feature_config"])
                    & (df["classifier_name"] == m["classifier_name"])
                    & (df["threat_model"] == tm)
                    & (df["attack_name"] == atk)
                ].iloc[0]
                mat[i, j] = float(row["conditional_asr"])
                mat_art[i, j] = float(row["conditional_asr_art_returned_only"])

        im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(len(models)):
            for j in range(len(ATTACK_ORDER)):
                val, art_v = mat[i, j], mat_art[i, j]
                txt_col = "white" if val >= 0.62 else "#1a202c"
                ax.text(j, i, f"{val:.2f}\n({art_v:.2f})", ha="center", va="center", fontsize=6.7, color=txt_col, fontweight="bold")

        ax.set_xticks(np.arange(len(ATTACK_ORDER)))
        ax.set_xticklabels(ATTACK_ORDER)
        ax.set_title(title)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    ax1.set_yticks(np.arange(len(models)))
    ax1.set_yticklabels(y_labels)
    cbar = fig.colorbar(im, ax=[ax1, ax2], fraction=0.025, pad=0.02)
    cbar.set_label("Query-Observed Conditional ASR")
    fig.suptitle("Final-Test Conditional ASR: Query-Observed Top / (ART-Returned Bottom)", fontsize=9.8, fontweight="bold", y=1.01)
    fig.savefig(FIG_DIR / "fig5_adversarial_asr_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def fig6_attack_outcome_breakdown() -> None:
    """Stacked outcome breakdown (full_physical, primary sensor_only_bounded) highlighting init_failed."""
    df = pd.read_csv(PROJECT_ROOT / "outputs/milestone_4/final_test_evaluation/final_test_summary_by_model_attack_threat.csv")
    sub = df[(df["threat_model"] == "sensor_only_bounded") & (df["feature_config"] == "full_physical")].copy()

    clfs = ["LogReg", "FeatureTokenTransformer", "RF", "XGB", "DT"]
    fig, axes = plt.subplots(1, 4, figsize=(8.8, 2.75), sharey=True)

    colors = {
        "success": "#c53030",
        "success_before_budget_exhaustion": "#ed8936",
        "init_failed": "#4299e1",
        "unsuccessful_search": "#a0aec0",
    }
    labels_map = {
        "success": "Success (clean stop)",
        "success_before_budget_exhaustion": "Success (budget exh.)",
        "init_failed": "Init. failed",
        "unsuccessful_search": "Unsuccessful search",
    }

    y = np.arange(len(clfs))
    for ax, atk in zip(axes, ATTACK_ORDER):
        s_atk = sub[sub["attack_name"] == atk].set_index("classifier_name").loc[clfs]
        n_att = s_atk["n_attempted"].to_numpy(dtype=float)
        p_s = 100.0 * s_atk["n_success_clean_stop"].to_numpy() / n_att
        p_se = 100.0 * s_atk["n_success_before_budget_exhaustion"].to_numpy() / n_att
        p_if = 100.0 * s_atk["n_init_failed"].to_numpy() / n_att
        p_us = 100.0 * s_atk["n_unsuccessful_search"].to_numpy() / n_att

        ax.barh(y, p_s, color=colors["success"], label=labels_map["success"])
        ax.barh(y, p_se, left=p_s, color=colors["success_before_budget_exhaustion"], label=labels_map["success_before_budget_exhaustion"])
        ax.barh(y, p_if, left=p_s + p_se, color=colors["init_failed"], label=labels_map["init_failed"])
        ax.barh(y, p_us, left=p_s + p_se + p_if, color=colors["unsuccessful_search"], label=labels_map["unsuccessful_search"])

        ax.set_title(atk)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Attempts (%)")
        ax.grid(axis="x", alpha=0.25)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{SHORT_CLF[c]}" for c in clfs])
    axes[0].invert_yaxis()
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig6_attack_outcome_breakdown.pdf", bbox_inches="tight")
    plt.close(fig)


def fig7_queries_and_perturbations() -> None:
    """First successful evasion query distribution + found L2_norm_dev perturbation magnitudes."""
    att = pd.read_csv(PROJECT_ROOT / "outputs/milestone_4/final_test_evaluation/final_test_per_attempt_results.csv")
    succ = att[att["success"] == True].copy()
    succ_prim = succ[succ["threat_model"] == "sensor_only_bounded"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3))

    # Panel A: First evasion query (all 1,356 successful attempts by attack)
    q_data = [succ[succ["attack_name"] == atk]["first_evasion_query"].dropna().to_numpy() for atk in ATTACK_ORDER]
    bp1 = ax1.boxplot(q_data, tick_labels=ATTACK_ORDER, patch_artist=True, showfliers=True, flierprops={"markersize": 2.5, "alpha": 0.4})
    atk_cols = ["#2b6cb0", "#2f855a", "#d97706", "#c53030"]
    for patch, col in zip(bp1["boxes"], atk_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for med in bp1["medians"]:
        med.set_color("#1a202c")
        med.set_linewidth(1.4)
    ax1.axhline(40, color="#1a202c", linestyle="--", linewidth=1.0, label="Init budget (40 q)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.8, 1200)
    ax1.set_ylabel("First Valid Evasion Query (log scale)")
    ax1.set_title("(a) First Evasion Query (n = 1,356 successes)")
    ax1.legend(loc="upper right", fontsize=7.0)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Found dev-range-normalized L2 perturbation magnitude (primary sensor_only_bounded)
    clfs = ["LogReg", "FeatureTokenTransformer", "RF", "XGB", "DT"]
    l2_data = [succ_prim[succ_prim["classifier_name"] == c]["l2_norm_dev"].to_numpy() for c in clfs]
    bp2 = ax2.boxplot(l2_data, tick_labels=[SHORT_CLF[c] for c in clfs], patch_artist=True, showfliers=True, flierprops={"markersize": 2.5, "alpha": 0.4})
    clf_cols = ["#2b6cb0", "#805ad5", "#2f855a", "#d97706", "#c53030"]
    for patch, col in zip(bp2["boxes"], clf_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for med in bp2["medians"]:
        med.set_color("#1a202c")
        med.set_linewidth(1.4)
    ax2.set_yscale("log")
    ax2.set_ylabel("Found L2 Perturbation (dev-range norm., log)")
    ax2.set_title("(b) Found Perturbations (Primary Sensor-Only)")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_queries_and_perturbations.pdf", bbox_inches="tight")
    plt.close(fig)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 7.4,
    bold_first: bool = True,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.1,
    )
    ax.add_patch(patch)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        title_frac = 0.76 if len(lines) >= 4 else 0.67
        body_frac = 0.33 if len(lines) >= 4 else 0.30
        ax.text(x + w / 2, y + h * title_frac, lines[0], ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#1a202c")
        ax.text(x + w / 2, y + h * body_frac, "\n".join(lines[1:]), ha="center", va="center", fontsize=fontsize - 0.7, color="#2d3748")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold" if bold_first else "normal", color="#1a202c")


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#4a5568") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=color, lw=1.2),
    )


def figA_ml_pipeline_workflow() -> None:
    """Figure A: End-to-end leakage-safe ML workflow with pre-split stages above partition branches."""
    fig, ax = plt.subplots(figsize=(9.2, 4.35))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Top pre-split shared stages (strictly BEFORE partition branching)
    ax.add_patch(FancyBboxPatch((0.08, 0.75), 0.84, 0.20, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#f7fafc", edgecolor="#a0aec0", lw=0.9))
    ax.text(0.10, 0.925, "PRE-SPLIT DATA LAYER (Full Canonical Timeline | Dec 28, 2015 – Jan 2, 2016)", fontsize=7.0, fontweight="bold", color="#4a5568")
    _draw_box(ax, 0.11, 0.77, 0.35, 0.13, "1. Dataset Reconstruction\nSWaT 2015 Blocks A+D | 449,919 rows, 51 features", "#ffffff", "#4a5568", fontsize=7.1)
    _draw_box(ax, 0.54, 0.77, 0.35, 0.13, "2. Chronological Split S1\nQuiet-gap buffers (>=55m) -> 3 ordered partitions", "#ffffff", "#4a5568", fontsize=7.1)
    _draw_arrow(ax, 0.46, 0.835, 0.54, 0.835, color="#4a5568")

    # Three distinct partition swimlanes side-by-side
    ax.add_patch(FancyBboxPatch((0.01, 0.26), 0.31, 0.41, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#ebf8ff", edgecolor="#90cdf4", lw=0.9))
    ax.text(0.165, 0.642, "DEVELOPMENT (Dec 28–30)\n223,200 rows | 5-Fold Group CV", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#2b6cb0")

    ax.add_patch(FancyBboxPatch((0.345, 0.26), 0.31, 0.41, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#fffbeb", edgecolor="#f6ad55", lw=0.9))
    ax.text(0.50, 0.642, "ATTACK VALIDATION (Dec 31)\n86,319 rows | No Tuning", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#b45309")

    ax.add_patch(FancyBboxPatch((0.68, 0.26), 0.31, 0.41, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#f0fff4", edgecolor="#68d391", lw=0.9))
    ax.text(0.835, 0.642, "SEALED FINAL TEST (Jan 1–2)\n140,400 rows | Freeze-Guarded", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#276749")

    # Boxes inside each partition lane
    _draw_box(ax, 0.03, 0.46, 0.27, 0.13, "3. Fold-Local Prep & CV\nFull (43) vs. Refined (35)\nModel training and evaluation\n(580 nominal fits)", "#ffffff", "#2b6cb0", fontsize=6.4)
    _draw_box(ax, 0.03, 0.285, 0.27, 0.13, "4. Calibration & Freeze\nPooled OOF tau_deploy\n10 SHA-256 frozen models", "#ffffff", "#2b6cb0", fontsize=6.8)
    _draw_arrow(ax, 0.165, 0.46, 0.165, 0.415, color="#2b6cb0")

    _draw_box(ax, 0.365, 0.46, 0.27, 0.13, "5a. Clean Validation\nFull & EP_22-excluded\n(frozen dev models)", "#ffffff", "#d97706", fontsize=6.8)
    _draw_box(ax, 0.365, 0.285, 0.27, 0.13, "5b. Adversarial Pilot\n400 attempts; OOB audit\n-> source_enclosing_box", "#ffffff", "#d97706", fontsize=6.8)
    _draw_arrow(ax, 0.50, 0.46, 0.50, 0.415, color="#b45309")

    _draw_box(ax, 0.70, 0.46, 0.27, 0.13, "6. One-Shot Clean Eval\n10 frozen models & tau\nRow + episode metrics", "#ffffff", "#2f855a", fontsize=6.8)
    _draw_box(ax, 0.70, 0.285, 0.27, 0.13, "7. Frozen Adv. Eval\n4 ART attacks x 2 threat\n2,120 attempts (2k q cap)", "#ffffff", "#2f855a", fontsize=6.8)
    _draw_arrow(ax, 0.835, 0.46, 0.835, 0.415, color="#276749")

    # Orthogonal branching arrows from Box 2 (Split S1) down to all 3 partitions
    ax.plot([0.715, 0.715], [0.77, 0.71], color="#4a5568", lw=1.2)
    ax.plot([0.165, 0.835], [0.71, 0.71], color="#4a5568", lw=1.2)
    _draw_arrow(ax, 0.165, 0.71, 0.165, 0.675, color="#2b6cb0")
    _draw_arrow(ax, 0.50, 0.71, 0.50, 0.675, color="#b45309")
    _draw_arrow(ax, 0.835, 0.71, 0.835, 0.675, color="#276749")

    # Frozen models flow: Dev -> Attack Val and Dev -> Final Test (clean horizontal connectors)
    _draw_arrow(ax, 0.30, 0.35, 0.365, 0.525, color="#2b6cb0")
    _draw_arrow(ax, 0.635, 0.35, 0.70, 0.35, color="#b45309")

    # Bottom synthesis box
    _draw_box(ax, 0.14, 0.03, 0.72, 0.16, "8. Comparative Synthesis & Scientific Conclusions\nClean Recall & Episode Detection vs. Conditional ASR, Initialization Failures & Physical Feasibility Limits", "#edf2f7", "#4a5568", fontsize=7.2)
    _draw_arrow(ax, 0.165, 0.26, 0.32, 0.19, color="#2b6cb0")
    _draw_arrow(ax, 0.50, 0.26, 0.50, 0.19, color="#b45309")
    _draw_arrow(ax, 0.835, 0.26, 0.68, 0.19, color="#276749")

    ax.set_title("Overall Leakage-Safe Machine Learning & Adversarial Evaluation Pipeline", fontsize=9.6, fontweight="bold", pad=4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figA_ml_pipeline_workflow.pdf", bbox_inches="tight")
    plt.close(fig)


def figB_adversarial_workflow() -> None:
    """Figure B: Intuitive black-box adversarial evaluation workflow."""
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Row 1: Victim + Source Selection + Threat Models
    _draw_box(ax, 0.02, 0.63, 0.21, 0.26, "1. Frozen Victim IDS\nPreprocessor + Classifier\nRule: p_attack >= tau_deploy", "#ebf8ff", "#2b6cb0")
    _draw_box(ax, 0.27, 0.63, 0.21, 0.26, "2. Pure-TP Source Pool\nDetected attacks only\nEpisode-balanced (<=30)", "#ebf8ff", "#2b6cb0")
    _draw_box(ax, 0.52, 0.63, 0.21, 0.26, "3. Threat Models\nPrimary: sensors only\nSecondary: all features", "#fffbeb", "#d97706")
    _draw_box(ax, 0.77, 0.63, 0.21, 0.26, "4. Source-Enclosing Box\n[min(dev, x0), max(dev, x0)]\nZero delta == exact x0", "#fffbeb", "#d97706")

    _draw_arrow(ax, 0.23, 0.76, 0.27, 0.76)
    _draw_arrow(ax, 0.48, 0.76, 0.52, 0.76)
    _draw_arrow(ax, 0.73, 0.76, 0.77, 0.76)

    # Row 2: Attack Loop -> Evasion Verification -> Audit Outputs
    _draw_box(ax, 0.02, 0.14, 0.23, 0.31, "5. Four ART 1.20.1 Attacks\nScore-based: ZOO\nDecision-based: HSJ,\nBoundary, Sign-OPT", "#fff5f5", "#c53030")
    _draw_box(ax, 0.29, 0.14, 0.23, 0.31, "6. Query-Limited Oracle\nHard cap: 2,000 queries\nActuators fixed in primary\nTracks best valid evasion", "#fff5f5", "#c53030", fontsize=7.0)
    _draw_box(ax, 0.56, 0.14, 0.19, 0.31, "7. Exact Verification\nLiteral frozen prep.\nCheck p_adv < tau\n& constraint validity", "#f0fff4", "#2f855a")
    _draw_box(ax, 0.79, 0.14, 0.19, 0.31, "8. Audited Metrics\nQuery & ART-ret ASR\nInit-fail & budget exh.\n1st query & found L2", "#edf2f7", "#4a5568")

    # Clean orthogonal gutter connector from Row 1 (Box 4 bottom) to Row 2 (Box 5 top)
    ax.plot([0.875, 0.875, 0.135, 0.135], [0.615, 0.54, 0.54, 0.475], color="#4a5568", lw=1.2)
    _draw_arrow(ax, 0.135, 0.485, 0.135, 0.465, color="#4a5568")
    _draw_arrow(ax, 0.25, 0.295, 0.29, 0.295, color="#c53030")
    _draw_arrow(ax, 0.52, 0.295, 0.56, 0.295, color="#2f855a")
    _draw_arrow(ax, 0.75, 0.295, 0.79, 0.295, color="#4a5568")

    # Feedback loop arrow between Attacks (5) and Query-Limited Oracle (6)
    ax.annotate(
        "",
        xy=(0.25, 0.21),
        xytext=(0.29, 0.21),
        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color="#c53030", lw=1.0, ls="--"),
    )
    ax.text(0.27, 0.10, "iterative queries (<=2,000)", ha="center", va="top", fontsize=6.6, color="#c53030", style="italic")

    ax.set_title("Black-Box Adversarial Evasion Evaluation Workflow (Per Frozen Victim Configuration)", fontsize=9.6, fontweight="bold", pad=4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figB_adversarial_workflow.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figA_ml_pipeline_workflow()
    figB_adversarial_workflow()
    fig1_dataset_chronological_splits()
    fig2_clean_performance_overview()
    fig3_learning_curves()
    fig4_full_vs_refined_comparison()
    fig5_adversarial_asr_heatmaps()
    fig6_attack_outcome_breakdown()
    fig7_queries_and_perturbations()
    pdfs = sorted(FIG_DIR.glob("*.pdf"))
    print(f"Generated {len(pdfs)} vector PDF figures in {FIG_DIR}:")
    for p in pdfs:
        print(f"  {p.name} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
