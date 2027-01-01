"""Stage 1 thesis-ready visualization helpers (correlation heatmaps + backing CSVs)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from framework.features import FeatureEngineeringResult


def save_correlation_heatmaps(
    fe_result: FeatureEngineeringResult,
    output_dir: Path,
    top_k: int = 20,
) -> dict[str, Path]:
    """Save Processed vs Refined Pearson correlation heatmaps (PNG + backing CSV)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    ds = fe_result.dataset_name

    for label, view in (("processed", fe_result.processed), ("refined", fe_result.refined)):
        df_tr = pd.DataFrame(view.X_train, columns=view.feature_columns)
        variances = df_tr.var(axis=0).sort_values(ascending=False)
        selected = variances.head(min(top_k, len(variances))).index.tolist()
        corr = df_tr[selected].corr(method="pearson").fillna(0.0)

        csv_path = output_dir / f"{ds}_corr_{label}.csv"
        corr.to_csv(csv_path)
        saved[f"{label}_csv"] = csv_path

        n = len(selected)
        fig, ax = plt.subplots(figsize=(max(8, n * 0.52), max(7, n * 0.46)), dpi=200)
        mat = corr.to_numpy(dtype=np.float64)
        im = ax.imshow(mat, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="equal")
        cbar = fig.colorbar(im, ax=ax, shrink=0.82)
        cbar.set_label("Pearson r", fontsize=10)

        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(selected, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(selected, fontsize=8)

        if n <= 20:
            for i in range(n):
                for j in range(n):
                    val = mat[i, j]
                    txt_color = "white" if abs(val) > 0.65 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=6.5)

        ax.set_title(
            f"{ds} — {label.capitalize()} Train Pearson Correlation "
            f"(Top {n}/{len(view.feature_columns)} by Variance)",
            fontsize=11,
            pad=12,
        )
        plt.tight_layout()
        png_path = output_dir / f"{ds}_corr_{label}.png"
        fig.savefig(png_path, dpi=200)
        plt.close(fig)
        saved[f"{label}_png"] = png_path

    return saved
