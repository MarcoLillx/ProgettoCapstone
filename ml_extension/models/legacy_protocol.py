"""Secondary Legacy-Comparable Benchmark Track (`legacy_random_split`).

Strictly separated from the primary leakage-safe `chronological_grouped_v2` protocol.
Enforces Policy A (`final_test` rows excluded) and reproduces previous report stratified split
comparability (~30,000 normal, attack rows retained after exclusion, ~15:1 imbalance) across dummy baselines and classical models.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from ml_extension.models.classifiers import get_classifier
from ml_extension.models.loader import _get_allowed_features
from ml_extension.models.metrics import compute_comprehensive_metrics
from ml_extension.models.preprocessing import FoldLocalPreprocessor

logger = logging.getLogger(__name__)


def run_legacy_comparable_benchmark(
    data_cfg: dict,
    model_cfg: dict,
    output_dir: Path,
    mode: str = "canonical_downsampled_legacy",
) -> Path:
    """Execute the secondary legacy-comparable random-split benchmark track.

    Outputs directly inside `output_dir / "legacy_random_split"` without touching primary artifacts.
    """
    legacy_dir = output_dir / "legacy_random_split"
    cm_dir = legacy_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    logger.info("── Executing Secondary Legacy-Comparable Benchmark (%s) ──", mode)

    project_root = output_dir.parent.parent.parent
    canonical_parquet_path = project_root / data_cfg["output"]["canonical_dir"] / "ciss_raw_canonical.parquet"
    split_csv_path = project_root / data_cfg["output"]["splits_dir"] / "chronological_grouped_v2" / "canonical_split.csv"

    baseline_rows = []
    full_metrics_rows = []

    # ── Mode A: legacy_original_csv ──
    if mode == "legacy_original_csv":
        proc_path = project_root / "dataset" / "ciss_processed.csv"
        ref_path = project_root / "dataset" / "ciss_refined.csv"

        if not proc_path.exists() and not ref_path.exists():
            logger.warning("ciss_processed.csv and ciss_refined.csv not found; falling back to canonical_downsampled_legacy")
            mode = "canonical_downsampled_legacy"
        else:
            logger.info("Executing Mode A: separate runs for ciss_processed.csv and ciss_refined.csv")
            csv_runs = []
            if proc_path.exists():
                csv_runs.append(("full_physical", proc_path))
            if ref_path.exists():
                csv_runs.append(("refined_physical", ref_path))

            classifiers_to_run = ["LogReg", "DT", "RF", "XGB"]
            dummies = [
                ("DummyAlwaysNormal", DummyClassifier(strategy="constant", constant=0)),
                ("DummyAlwaysAttack", DummyClassifier(strategy="constant", constant=1)),
                ("StratifiedDummy", DummyClassifier(strategy="stratified", random_state=42)),
            ]

            for fc_name, csv_p in csv_runs:
                logger.info("Loading legacy CSV: %s (%s)", csv_p, fc_name)
                df_csv = pd.read_csv(csv_p)
                assert "binary_label" in df_csv.columns, f"binary_label missing in {csv_p}"
                
                # Exclude non-feature columns
                non_feats = {"binary_label", "sample_id", "timestamp_raw", "P1SA1", "Plant"}
                non_feats.update([f"PLC{i}" for i in range(1, 7)])
                feature_cols = [c for c in df_csv.columns if c not in non_feats and pd.api.types.is_numeric_dtype(df_csv[c])]

                y_csv = df_csv["binary_label"].to_numpy(dtype=int)
                idx_tr, idx_te, y_tr, y_te = train_test_split(
                    np.arange(len(df_csv)), y_csv, test_size=0.20, stratify=y_csv, random_state=42
                )
                idx_tr, idx_va, y_tr, y_va = train_test_split(
                    idx_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=42
                ) # 60/20/20 overall

                X_tr = df_csv.loc[idx_tr, feature_cols].copy()
                X_va = df_csv.loc[idx_va, feature_cols].copy()
                X_te = df_csv.loc[idx_te, feature_cols].copy()

                prep = FoldLocalPreprocessor(
                    feature_config=fc_name,
                    correlation_threshold=model_cfg["preprocessing"]["correlation_threshold"],
                    correlation_method=model_cfg["preprocessing"]["correlation_method"],
                    missing_sentinels=model_cfg["preprocessing"]["missing_sentinels"],
                    raise_on_unexpected_non_numeric=model_cfg["preprocessing"]["raise_on_unexpected_non_numeric"],
                )
                prep.fit(X_tr)
                X_tr_t = prep.transform(X_tr)
                X_va_t = prep.transform(X_va)
                X_te_t = prep.transform(X_te)

                # Evaluate Dummies
                for d_name, d_clf in dummies:
                    d_clf.fit(X_tr_t, y_tr)
                    preds_te = d_clf.predict(X_te_t)
                    probs_te = d_clf.predict_proba(X_te_t)[:, 1] if hasattr(d_clf, "predict_proba") else preds_te.astype(float)
                    m = compute_comprehensive_metrics(y_te, preds_te, probs_te)
                    baseline_rows.append({
                        "Model": d_name,
                        "Feature Config": fc_name,
                        "Weighted F1": m["weighted_f1"],
                        "Overall Accuracy": m["accuracy"],
                        "Attack Recall": m["attack_recall"],
                        "Attack F1": m["attack_f1"],
                        "Macro F1": m["macro_f1"],
                        "Balanced Accuracy": m["balanced_accuracy"],
                    })
                    m_row = {k: v for k, v in m.items() if k != "confusion_matrix"}
                    m_row["model"] = d_name
                    m_row["feature_config"] = fc_name
                    m_row["confusion_matrix"] = json.dumps(m["confusion_matrix"])
                    full_metrics_rows.append(m_row)

                # Evaluate Classifiers
                for c_name in classifiers_to_run:
                    clf_kwargs = model_cfg.get("classifiers", {}).get(c_name, {})
                    spw = None
                    if c_name == "XGB":
                        n_neg_t = (y_tr == 0).sum()
                        n_pos_t = (y_tr == 1).sum()
                        spw = float(n_neg_t / n_pos_t) if n_pos_t > 0 else 1.0

                    model = get_classifier(c_name, seed=42, scale_pos_weight=spw, model_cfg_params=clf_kwargs)
                    model.fit(X_tr_t, y_tr)
                    probs_va = model.predict_proba(X_va_t)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_va_t).astype(float)
                    probs_te = model.predict_proba(X_te_t)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_te_t).astype(float)

                    # Threshold calibration on validation set
                    unique_v = np.unique(probs_va)
                    best_f1_v = -1.0
                    tau_opt = 0.5
                    for tau in unique_v:
                        p_v = (probs_va >= tau).astype(int)
                        f_v = float(f1_score(y_va, p_v, pos_label=1, zero_division=0))
                        if f_v > best_f1_v:
                            best_f1_v = f_v
                            tau_opt = float(tau)

                    preds_te = (probs_te >= tau_opt).astype(int)
                    m = compute_comprehensive_metrics(y_te, preds_te, probs_te)
                    baseline_rows.append({
                        "Model": c_name,
                        "Feature Config": fc_name,
                        "Weighted F1": m["weighted_f1"],
                        "Overall Accuracy": m["accuracy"],
                        "Attack Recall": m["attack_recall"],
                        "Attack F1": m["attack_f1"],
                        "Macro F1": m["macro_f1"],
                        "Balanced Accuracy": m["balanced_accuracy"],
                    })
                    m_row = {k: v for k, v in m.items() if k != "confusion_matrix"}
                    m_row["model"] = c_name
                    m_row["feature_config"] = fc_name
                    m_row["optimal_tau_val"] = tau_opt
                    m_row["confusion_matrix"] = json.dumps(m["confusion_matrix"])
                    full_metrics_rows.append(m_row)
                    with open(cm_dir / f"cm_{c_name}_{fc_name}.json", "w", encoding="utf-8") as f:
                        json.dump(m["confusion_matrix"], f, indent=2)

    # ── Mode B: canonical_downsampled_legacy ──
    if mode == "canonical_downsampled_legacy":
        logger.info("Loading canonical dataset with downsampling (Mode B: canonical_downsampled_legacy)")
        df_canonical = pd.read_parquet(canonical_parquet_path)
        n_total_before = len(df_canonical)
        n_attack_before = int((df_canonical["binary_label"] == 1).sum())

        if split_csv_path.exists():
            df_split = pd.read_csv(split_csv_path, usecols=["sample_id", "partition"])
            df = df_canonical.merge(df_split, on="sample_id", how="inner")
            # Policy A: strictly exclude final_test rows
            n_final_test_excl = int((df["partition"] == "final_test").sum())
            df = df[(df["model_eligible"] == True) & (df["partition"] != "final_test")].copy()
        else:
            ts = pd.to_datetime(df_canonical["timestamp_raw"])
            n_final_test_excl = int((ts >= "2020-08-05 00:00:00").sum())
            df = df_canonical[(df_canonical["model_eligible"] == True) & (ts < "2020-08-05 00:00:00")].copy()

        n_attack_after = int((df["binary_label"] == 1).sum())
        n_normal_after = int((df["binary_label"] == 0).sum())

        logger.info("Dataset composition before/after final_test exclusion: Total=%d (Attack=%d) -> Excluded=%d -> Remaining=%d (Attack=%d, Normal=%d)",
                    n_total_before, n_attack_before, n_final_test_excl, len(df), n_attack_after, n_normal_after)

        # Downsample normal rows to exactly 30,000 while retaining all attack rows after exclusion
        df_pos = df[df["binary_label"] == 1]
        df_neg = df[df["binary_label"] == 0]
        n_neg_target = min(30000, len(df_neg))
        df_neg_down = df_neg.sample(n=n_neg_target, random_state=42)
        df_bench = pd.concat([df_pos, df_neg_down], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

        final_attack_ratio = float(len(df_pos) / len(df_bench)) if len(df_bench) > 0 else 0.0

        # Save exact composition table [Item 5]
        comp_df = pd.DataFrame([{
            "n_total_before_exclusion": n_total_before,
            "n_attack_before_exclusion": n_attack_before,
            "n_final_test_excluded": n_final_test_excl,
            "n_attack_after_exclusion": n_attack_after,
            "n_normal_after_exclusion": n_normal_after,
            "n_normal_downsampled": n_neg_target,
            "final_attack_ratio": final_attack_ratio,
        }])
        comp_df.to_csv(legacy_dir / "legacy_dataset_composition.csv", index=False)
        logger.info("Saved legacy dataset composition to: %s", legacy_dir / "legacy_dataset_composition.csv")

        # Get exact feature lists using loader schema logic [Item 3]
        allowed_schema_features = _get_allowed_features(data_cfg, model_cfg, df_bench.columns.tolist())
        full_phys_cols = sorted(list(set(allowed_schema_features)))

        refined_excl = set(model_cfg.get("feature_configs_definition", {}).get("refined_physical", {}).get("exclude_features", []))
        refined_phys_cols = sorted([c for c in full_phys_cols if c not in refined_excl])

        feature_map = {
            "full_physical": full_phys_cols,
            "refined_physical": refined_phys_cols,
        }

        y = df_bench["binary_label"].to_numpy(dtype=int)
        # Stratified 60/20/20 split
        idx_train, idx_temp, y_train_full, y_temp = train_test_split(
            np.arange(len(df_bench)), y, test_size=0.40, stratify=y, random_state=42
        )
        idx_val, idx_test, y_val_full, y_test_full = train_test_split(
            idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
        )

        logger.info("Stratified 60/20/20 split: Train=%d (Attack=%d), Val=%d (Attack=%d), Test=%d (Attack=%d)",
                    len(idx_train), (y_train_full == 1).sum(),
                    len(idx_val), (y_val_full == 1).sum(),
                    len(idx_test), (y_test_full == 1).sum())

        # 1. Dummy Baselines across full_physical
        dummies = [
            ("DummyAlwaysNormal", DummyClassifier(strategy="constant", constant=0)),
            ("DummyAlwaysAttack", DummyClassifier(strategy="constant", constant=1)),
            ("StratifiedDummy", DummyClassifier(strategy="stratified", random_state=42)),
        ]

        for d_name, d_clf in dummies:
            X_tr = df_bench.loc[idx_train, feature_map["full_physical"]]
            X_te = df_bench.loc[idx_test, feature_map["full_physical"]]
            d_clf.fit(X_tr, y_train_full)
            preds_te = d_clf.predict(X_te)
            probs_te = d_clf.predict_proba(X_te)[:, 1] if hasattr(d_clf, "predict_proba") else preds_te.astype(float)

            m = compute_comprehensive_metrics(y_test_full, preds_te, probs_te)
            baseline_rows.append({
                "Model": d_name,
                "Feature Config": "full_physical",
                "Weighted F1": m["weighted_f1"],
                "Overall Accuracy": m["accuracy"],
                "Attack Recall": m["attack_recall"],
                "Attack F1": m["attack_f1"],
                "Macro F1": m["macro_f1"],
                "Balanced Accuracy": m["balanced_accuracy"],
            })
            m_row = {k: v for k, v in m.items() if k != "confusion_matrix"}
            m_row["model"] = d_name
            m_row["feature_config"] = "full_physical"
            m_row["confusion_matrix"] = json.dumps(m["confusion_matrix"])
            full_metrics_rows.append(m_row)

            with open(cm_dir / f"cm_{d_name}_full_physical.json", "w", encoding="utf-8") as f:
                json.dump(m["confusion_matrix"], f, indent=2)

        # 2. Classical Models across feature configs
        classifiers_to_run = ["LogReg", "DT", "RF", "XGB"]
        for fc_name, cols in feature_map.items():
            X_train_raw = df_bench.loc[idx_train, cols].copy()
            X_val_raw = df_bench.loc[idx_val, cols].copy()
            X_test_raw = df_bench.loc[idx_test, cols].copy()

            # [Item 2] Use exact FoldLocalPreprocessor constructor signature
            prep = FoldLocalPreprocessor(
                feature_config=fc_name,
                correlation_threshold=model_cfg["preprocessing"]["correlation_threshold"],
                correlation_method=model_cfg["preprocessing"]["correlation_method"],
                missing_sentinels=model_cfg["preprocessing"]["missing_sentinels"],
                raise_on_unexpected_non_numeric=model_cfg["preprocessing"]["raise_on_unexpected_non_numeric"],
            )
            prep.fit(X_train_raw)
            X_train = prep.transform(X_train_raw)
            X_val = prep.transform(X_val_raw)
            X_test = prep.transform(X_test_raw)

            for c_name in classifiers_to_run:
                clf_kwargs = model_cfg.get("classifiers", {}).get(c_name, {})
                spw = None
                if c_name == "XGB":
                    n_neg_t = (y_train_full == 0).sum()
                    n_pos_t = (y_train_full == 1).sum()
                    spw = float(n_neg_t / n_pos_t) if n_pos_t > 0 else 1.0

                model = get_classifier(c_name, seed=42, scale_pos_weight=spw, model_cfg_params=clf_kwargs)
                model.fit(X_train, y_train_full)
                probs_val = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_val).astype(float)
                probs_test = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_test).astype(float)

                # Calibrate threshold on validation set (max attack F1)
                unique_v = np.unique(probs_val)
                best_f1_v = -1.0
                tau_opt = 0.5
                for tau in unique_v:
                    p_v = (probs_val >= tau).astype(int)
                    f_v = float(f1_score(y_val_full, p_v, pos_label=1, zero_division=0))
                    if f_v > best_f1_v:
                        best_f1_v = f_v
                        tau_opt = float(tau)

                preds_test = (probs_test >= tau_opt).astype(int)
                m = compute_comprehensive_metrics(y_test_full, preds_test, probs_test)

                baseline_rows.append({
                    "Model": c_name,
                    "Feature Config": fc_name,
                    "Weighted F1": m["weighted_f1"],
                    "Overall Accuracy": m["accuracy"],
                    "Attack Recall": m["attack_recall"],
                    "Attack F1": m["attack_f1"],
                    "Macro F1": m["macro_f1"],
                    "Balanced Accuracy": m["balanced_accuracy"],
                })
                m_row = {k: v for k, v in m.items() if k != "confusion_matrix"}
                m_row["model"] = c_name
                m_row["feature_config"] = fc_name
                m_row["optimal_tau_val"] = tau_opt
                m_row["confusion_matrix"] = json.dumps(m["confusion_matrix"])
                full_metrics_rows.append(m_row)

                with open(cm_dir / f"cm_{c_name}_{fc_name}.json", "w", encoding="utf-8") as f:
                    json.dump(m["confusion_matrix"], f, indent=2)

    df_base = pd.DataFrame(baseline_rows)
    df_base.to_csv(legacy_dir / "legacy_comparable_baseline_table.csv", index=False)
    logger.info("Saved legacy baseline table to: %s", legacy_dir / "legacy_comparable_baseline_table.csv")

    df_full = pd.DataFrame(full_metrics_rows)
    df_full.to_csv(legacy_dir / "full_metrics.csv", index=False)
    logger.info("Saved legacy full metrics to: %s", legacy_dir / "full_metrics.csv")

    return legacy_dir
