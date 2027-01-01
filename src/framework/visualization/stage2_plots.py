"""Stage 2 thesis-ready visualizations (saving both high-res PNGs and backing CSVs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from framework.attacks.evasion import AttackRunResult


def _plot_roc_and_pr_curves(
    dataset_name: str,
    clean_predictions: dict[tuple[str, str], dict[str, np.ndarray]],
    output_dir: Path,
) -> list[Path]:
    saved: list[Path] = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)
    roc_rows: list[dict[str, Any]] = []
    pr_rows: list[dict[str, Any]] = []

    colors = {"dt": "#1f77b4", "rf": "#2ca02c", "xgb": "#d62728"}
    styles = {"processed": "--", "refined": "-"}

    for (m_name, rep_name), pred in sorted(clean_predictions.items()):
        yt = pred["y_true"]
        ys = pred["y_score"]
        if len(np.unique(yt)) < 2 or not np.isfinite(ys).all():
            continue
        fpr, tpr, _ = roc_curve(yt, ys)
        prec, rec, _ = precision_recall_curve(yt, ys)
        r_auc = roc_auc_score(yt, ys)
        p_auc = average_precision_score(yt, ys)
        lbl = f"{m_name.upper()} ({rep_name[:4]})"

        axes[0].plot(
            fpr,
            tpr,
            linestyle=styles.get(rep_name, "-"),
            color=colors.get(m_name, "#333333"),
            linewidth=1.8,
            label=f"{lbl} AUC={r_auc:.3f}",
        )
        axes[1].plot(
            rec,
            prec,
            linestyle=styles.get(rep_name, "-"),
            color=colors.get(m_name, "#333333"),
            linewidth=1.8,
            label=f"{lbl} AP={p_auc:.3f}",
        )

        # Downsample curve points to at most 200 rows for compact backing CSV
        idx_r = np.linspace(0, len(fpr) - 1, min(200, len(fpr)), dtype=int)
        for i in idx_r:
            roc_rows.append({"model": m_name, "representation": rep_name, "fpr": float(fpr[i]), "tpr": float(tpr[i]), "roc_auc": float(r_auc)})
        idx_p = np.linspace(0, len(rec) - 1, min(200, len(rec)), dtype=int)
        for i in idx_p:
            pr_rows.append({"model": m_name, "representation": rep_name, "recall": float(rec[i]), "precision": float(prec[i]), "pr_auc": float(p_auc)})

    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.5)
    axes[0].set_title(f"{dataset_name} — ROC Curves (Clean Test)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].set_title(f"{dataset_name} — Precision-Recall Curves (Clean Test)")
    axes[1].set_xlabel("Recall (Attack)")
    axes[1].set_ylabel("Precision (Attack)")
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    png_path = output_dir / f"{dataset_name}_roc_pr_curves.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    saved.append(png_path)

    if roc_rows:
        p_csv = output_dir / f"{dataset_name}_roc_curves.csv"
        pd.DataFrame(roc_rows).to_csv(p_csv, index=False)
        saved.append(p_csv)
    if pr_rows:
        p_csv = output_dir / f"{dataset_name}_pr_curves.csv"
        pd.DataFrame(pr_rows).to_csv(p_csv, index=False)
        saved.append(p_csv)
    return saved


def _plot_confusion_matrices(
    dataset_name: str,
    clean_predictions: dict[tuple[str, str], dict[str, np.ndarray]],
    output_dir: Path,
) -> list[Path]:
    saved: list[Path] = []
    # Plot Refined clean confusion matrices (counts + normalized) side by side for DT, RF, XGB
    ref_keys = sorted([(m, r) for (m, r) in clean_predictions if r == "refined"])
    if not ref_keys:
        return saved

    fig, axes = plt.subplots(1, len(ref_keys), figsize=(4.5 * len(ref_keys), 4.2), dpi=200)
    if len(ref_keys) == 1:
        axes = [axes]

    cm_rows: list[dict[str, Any]] = []
    for ax, (m_name, rep_name) in zip(axes, ref_keys):
        pred = clean_predictions[(m_name, rep_name)]
        cm = confusion_matrix(pred["y_true"], pred["y_pred"], labels=[0, 1])
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm / row_sums

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Attack"])
        ax.set_yticklabels(["Normal", "Attack"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{m_name.upper()} (Refined Clean)")

        for i in range(2):
            for j in range(2):
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({100*cm_norm[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                )
        cm_rows.append(
            {
                "model": m_name,
                "representation": rep_name,
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            }
        )

    fig.suptitle(f"{dataset_name} — Clean Test Confusion Matrices (Counts & Row %)", fontsize=12)
    plt.tight_layout()
    png_path = output_dir / f"{dataset_name}_confusion_matrices_clean.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    saved.append(png_path)

    csv_path = output_dir / f"{dataset_name}_confusion_matrices_clean.csv"
    pd.DataFrame(cm_rows).to_csv(csv_path, index=False)
    saved.append(csv_path)
    return saved


def _plot_score_histograms(
    dataset_name: str,
    clean_predictions: dict[tuple[str, str], dict[str, np.ndarray]],
    output_dir: Path,
) -> list[Path]:
    saved: list[Path] = []
    ref_keys = sorted([(m, r) for (m, r) in clean_predictions if r == "refined"])
    if not ref_keys:
        return saved

    fig, axes = plt.subplots(1, len(ref_keys), figsize=(4.6 * len(ref_keys), 3.8), dpi=200)
    if len(ref_keys) == 1:
        axes = [axes]

    hist_rows: list[dict[str, Any]] = []
    bins = np.linspace(0.0, 1.0, 21)
    for ax, (m_name, rep_name) in zip(axes, ref_keys):
        yt = clean_predictions[(m_name, rep_name)]["y_true"]
        ys = clean_predictions[(m_name, rep_name)]["y_score"]
        s0 = ys[yt == 0]
        s1 = ys[yt == 1]
        c0, _ = np.histogram(s0, bins=bins, density=True)
        c1, _ = np.histogram(s1, bins=bins, density=True)
        centers = 0.5 * (bins[:-1] + bins[1:])
        ax.hist(s0, bins=bins, alpha=0.55, density=True, label="Normal (0)", color="#1f77b4")
        ax.hist(s1, bins=bins, alpha=0.55, density=True, label="Attack (1)", color="#d62728")
        ax.set_title(f"{m_name.upper()} Score Dist. (Refined)")
        ax.set_xlabel("P(Attack)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        for b_c, d0, d1 in zip(centers, c0, c1):
            hist_rows.append({"model": m_name, "bin_center": float(b_c), "normal_density": float(d0), "attack_density": float(d1)})

    fig.suptitle(f"{dataset_name} — Predicted Probability Distributions by True Class", fontsize=12)
    plt.tight_layout()
    png_path = output_dir / f"{dataset_name}_score_histograms.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    saved.append(png_path)

    csv_path = output_dir / f"{dataset_name}_score_histograms.csv"
    pd.DataFrame(hist_rows).to_csv(csv_path, index=False)
    saved.append(csv_path)
    return saved


def _plot_clean_processed_vs_refined(
    dataset_name: str,
    df_clean: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    saved: list[Path] = []
    if df_clean.empty:
        return saved

    models = df_clean["model"].unique().tolist()
    x = np.arange(len(models))
    width = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=200)
    specs = [
        ("attack_f1", "Attack F1-Score", (0.0, 1.05)),
        ("mcc", "Matthews Corr. Coeff. (MCC)", (-0.05, 1.05)),
        ("train_time_s", "Training Time (s)", None),
    ]
    for ax, (col, ylabel, ylim) in zip(axes, specs):
        p_vals = [float(df_clean[(df_clean["model"] == m) & (df_clean["representation"] == "processed")][col].iloc[0]) for m in models]
        r_vals = [float(df_clean[(df_clean["model"] == m) & (df_clean["representation"] == "refined")][col].iloc[0]) for m in models]
        b1 = ax.bar(x - width / 2, p_vals, width, label="Processed", color="#4c72b0")
        b2 = ax.bar(x + width / 2, r_vals, width, label="Refined", color="#dd8452")
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in models])
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                fmt = f"{h:.3f}" if col != "train_time_s" else f"{h:.2f}s"
                ax.annotate(fmt, (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")

    fig.suptitle(f"{dataset_name} — Clean Baseline: Processed vs. Refined", fontsize=12)
    plt.tight_layout()
    png_path = output_dir / f"{dataset_name}_clean_processed_vs_refined.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    saved.append(png_path)
    return saved


def _plot_adversarial_comparisons(
    dataset_name: str,
    df_adv: pd.DataFrame,
    attack_results: dict[tuple[str, str, str], AttackRunResult],
    output_dir: Path,
) -> list[Path]:
    saved: list[Path] = []
    if df_adv.empty:
        return saved

    attacks = df_adv["attack"].unique().tolist()
    models = df_adv["model"].unique().tolist()
    width = 0.36

    # 1. ASR and Attack Time (Processed vs Refined) per attack across models
    fig, axes = plt.subplots(2, len(attacks), figsize=(4.2 * len(attacks), 7.8), dpi=200)
    if len(attacks) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    x = np.arange(len(models))
    for col_i, atk in enumerate(attacks):
        sub = df_adv[df_adv["attack"] == atk]
        for row_i, (metric_col, title_lbl, ylim) in enumerate(
            [("asr", "ASR (Detected Attacks)", (0.0, 1.12)), ("total_attack_time_s", "Total Attack Time (s)", None)]
        ):
            ax = axes[row_i, col_i]
            p_vals = [float(sub[(sub["model"] == m) & (sub["representation"] == "processed")][metric_col].iloc[0]) if not sub[(sub["model"] == m) & (sub["representation"] == "processed")].empty else 0.0 for m in models]
            r_vals = [float(sub[(sub["model"] == m) & (sub["representation"] == "refined")][metric_col].iloc[0]) if not sub[(sub["model"] == m) & (sub["representation"] == "refined")].empty else 0.0 for m in models]
            b1 = ax.bar(x - width / 2, p_vals, width, label="Processed", color="#4c72b0")
            b2 = ax.bar(x + width / 2, r_vals, width, label="Refined", color="#c44e52")
            ax.set_xticks(x)
            ax.set_xticklabels([m.upper() for m in models])
            if col_i == 0:
                ax.set_ylabel(title_lbl)
            if row_i == 0:
                ax.set_title(atk.upper())
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.grid(axis="y", alpha=0.3)
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=8)
            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    fmt = f"{h:.2f}" if metric_col == "asr" else f"{h:.1f}s"
                    ax.annotate(fmt, (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")

    fig.suptitle(f"{dataset_name} — Black-Box Adversarial ASR & Execution Time (Processed vs. Refined)", fontsize=12)
    plt.tight_layout()
    png_path = output_dir / f"{dataset_name}_adversarial_asr_time.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    saved.append(png_path)

    # 2. Perturbation norm (L0, L2, Linf) & per-sample attack-time histograms over evaded samples
    norm_rows: list[dict[str, Any]] = []
    for (m_name, rep_name, atk_name), res in attack_results.items():
        if res.norms_evaded["count"] == 0:
            continue
        ev_times = res.per_sample_times_s[res.evaded_mask]
        for l0, l2, linf, dt in zip(
            res.norms_evaded["l0_per_sample"],
            res.norms_evaded["l2_per_sample"],
            res.norms_evaded["linf_per_sample"],
            ev_times,
        ):
            norm_rows.append(
                {
                    "model": m_name,
                    "representation": rep_name,
                    "attack": atk_name,
                    "l0": float(l0),
                    "l2": float(l2),
                    "linf": float(linf),
                    "sample_attack_time_s": float(dt),
                }
            )

    if norm_rows:
        df_norms = pd.DataFrame(norm_rows)
        csv_norms = output_dir / f"{dataset_name}_evaded_perturbations_and_times.csv"
        df_norms.to_csv(csv_norms, index=False)
        saved.append(csv_norms)

        fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), dpi=200)
        for ax, (col, xlabel) in zip(
            axes,
            [
                ("l0", "L0 (# Modified Features)"),
                ("l2", "L2 Perturbation Norm"),
                ("linf", "L_inf Perturbation Norm"),
                ("sample_attack_time_s", "Per-Sample Attack Time (s)"),
            ],
        ):
            for atk in sorted(df_norms["attack"].unique()):
                vals = df_norms[df_norms["attack"] == atk][col].to_numpy()
                ax.hist(vals, bins=15, alpha=0.5, label=atk.upper())
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Count")
            ax.legend(fontsize=7.5)
            ax.grid(alpha=0.25)
        fig.suptitle(f"{dataset_name} — Perturbation Magnitudes & Per-Sample Attack Times (Evaded Samples)", fontsize=11.5)
        plt.tight_layout()
        png_norms = output_dir / f"{dataset_name}_perturbation_time_histograms.png"
        fig.savefig(png_norms, dpi=200)
        plt.close(fig)
        saved.append(png_norms)

    return saved


def generate_stage2_figures(
    dataset_name: str,
    df_clean: pd.DataFrame,
    df_adv: pd.DataFrame,
    clean_predictions: dict[tuple[str, str], dict[str, np.ndarray]],
    attack_results: dict[tuple[str, str, str], AttackRunResult],
    output_dir: Path,
) -> list[Path]:
    """Generate all Stage 2 figures and their backing CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    saved.extend(_plot_roc_and_pr_curves(dataset_name, clean_predictions, output_dir))
    saved.extend(_plot_confusion_matrices(dataset_name, clean_predictions, output_dir))
    saved.extend(_plot_score_histograms(dataset_name, clean_predictions, output_dir))
    saved.extend(_plot_clean_processed_vs_refined(dataset_name, df_clean, output_dir))
    saved.extend(_plot_adversarial_comparisons(dataset_name, df_adv, attack_results, output_dir))
    return saved
