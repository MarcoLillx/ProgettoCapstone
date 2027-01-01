"""Stage 2 end-to-end experiment runner: clean baselines + ART black-box attacks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from framework.adapters import DatasetBundle, get_adapter
from framework.attacks.evasion import (
    ALL_ATTACKS,
    AttackRunResult,
    run_evasion_attack,
    select_paired_eligible_attacks,
)
from framework.attacks.metrics import compute_paired_success_timing
from framework.features import FeatureEngineeringEngine, PreparedView
from framework.models import (
    PRIMARY_MODELS,
    REFERENCE_MODELS,
    compute_binary_metrics,
    compute_subgroup_breakdown,
    fit_timed,
    predict_with_scores,
)
from framework.utils import (
    collect_hardware_metadata,
    load_config,
    resolve_path,
    set_global_seed,
)
from framework.visualization.stage2_plots import generate_stage2_figures


def _run_sv_only_ablation(
    cfg: dict[str, Any],
    bundle: DatasetBundle,
    seed: int,
) -> list[dict[str, Any]]:
    """Same-testbed Zaragoza SV-only ablation on SANDI IEC 61850 (zero Granada/Zaragoza shift)."""
    if "protocol_family" not in bundle.df.columns:
        return []
    sv_df = bundle.df[bundle.df["protocol_family"] == "sv"].reset_index(drop=True)
    if len(sv_df) == 0 or sv_df["Label"].nunique() < 2:
        return []

    sv_bundle = DatasetBundle(
        dataset_name=f"{bundle.dataset_name}_sv_only",
        domain=bundle.domain,
        df=sv_df,
        feature_columns=bundle.feature_columns,
        target_column=bundle.target_column,
        metadata_columns=bundle.metadata_columns,
    )
    fe_sv = FeatureEngineeringEngine(cfg).prepare(sv_bundle)
    rows: list[dict[str, Any]] = []
    for rep_name, view in (("processed", fe_sv.processed), ("refined", fe_sv.refined)):
        for m_name in PRIMARY_MODELS:
            clf, tr_time, _ = fit_timed(m_name, view.X_train, view.y_train, seed=seed, n_jobs=-1, n_repeats=1)
            yp, ys, te_time = predict_with_scores(clf, view.X_test)
            m = compute_binary_metrics(view.y_test, yp, ys)
            rows.append(
                {
                    "dataset": f"{bundle.dataset_name}_sv_only_same_testbed",
                    "representation": rep_name,
                    "n_features": len(view.feature_columns),
                    "model": m_name,
                    "train_time_s": tr_time,
                    "test_time_s": te_time,
                    **m,
                }
            )
    return rows


def _run_iec104_full_reference(
    cfg: dict[str, Any],
    adapter: Any,
    seed: int,
) -> list[dict[str, Any]]:
    """Run clean reference table on the full 319,971-row IEC 104 Parquet (Table 2 cross-check)."""
    full_path = getattr(adapter, "full_parquet_path", None)
    if full_path is None or not Path(full_path).exists():
        return []
    full_bundle = adapter.load_parquet(path=Path(full_path))
    fe_full = FeatureEngineeringEngine(cfg).prepare(full_bundle)
    view = fe_full.refined
    rows: list[dict[str, Any]] = []
    for m_name in REFERENCE_MODELS:
        clf, tr_time, _ = fit_timed(m_name, view.X_train, view.y_train, seed=seed, n_jobs=-1, n_repeats=1)
        yp, ys, te_time = predict_with_scores(clf, view.X_test)
        m = compute_binary_metrics(view.y_test, yp, ys)
        rows.append(
            {
                "dataset": f"{full_bundle.dataset_name}_full_320k",
                "representation": "refined",
                "n_features": len(view.feature_columns),
                "model": m_name,
                "train_time_s": tr_time,
                "test_time_s": te_time,
                **m,
            }
        )
    return rows


def run_stage2_experiment(
    config_path: str,
    n_attack_samples: int = 50,
    max_iter: int = 50,
    attacks: tuple[str, ...] = ALL_ATTACKS,
    models: tuple[str, ...] = PRIMARY_MODELS,
    train_repeats: int = 3,
    use_benign_init: bool = False,
    run_reference_table: bool = True,
    output_root: str = "results_sandi2024",
) -> dict[str, Any]:
    """Execute full Stage 2 baseline training + black-box evasion attacks for one dataset config."""
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    adapter = get_adapter(cfg)
    bundle = adapter.load_parquet()
    engine = FeatureEngineeringEngine(cfg)
    fe_res = engine.prepare(bundle)

    ds_name = bundle.dataset_name
    root = resolve_path(output_root)
    metrics_dir = root / "metrics" / "stage2"
    models_dir = root / "models" / ds_name
    adv_dir = root / "adv_examples" / ds_name
    fig_dir = root / "figures" / "stage2" / ds_name
    for d in (metrics_dir, models_dir, adv_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(
        f"\n================ [STAGE 2] {ds_name} "
        f"(Processed={len(fe_res.processed.feature_columns)}, "
        f"Refined={len(fe_res.refined.feature_columns)}) ================",
        flush=True,
    )

    # 1. Alternating timed training of primary models on Processed & Refined (itasec.pdf Sec 3.4)
    fitted_models: dict[tuple[str, str], Any] = {}
    clean_rows: list[dict[str, Any]] = []
    subgroup_rows: list[dict[str, Any]] = []
    clean_predictions: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    views: dict[str, PreparedView] = {
        "processed": fe_res.processed,
        "refined": fe_res.refined,
    }
    group_cols = [c for c in ("attack_subtype", "protocol_family", "has_fault", "site") if c in bundle.metadata_columns]

    for m_name in models:
        # Alternate Processed/Refined order across repetitions to avoid thermal/cache order bias
        train_times: dict[str, list[float]] = {"processed": [], "refined": []}
        for rep in range(max(1, train_repeats)):
            order = ("processed", "refined") if rep % 2 == 0 else ("refined", "processed")
            for rep_name in order:
                v = views[rep_name]
                clf, t_fit, _ = fit_timed(m_name, v.X_train, v.y_train, seed=seed, n_jobs=-1, n_repeats=1)
                train_times[rep_name].append(t_fit)
                fitted_models[(m_name, rep_name)] = clf

        for rep_name in ("processed", "refined"):
            v = views[rep_name]
            clf = fitted_models[(m_name, rep_name)]
            joblib.dump(clf, models_dir / f"{m_name}_{rep_name}.joblib")

            yp, ys, t_test = predict_with_scores(clf, v.X_test)
            m = compute_binary_metrics(v.y_test, yp, ys)
            t_train_mean = float(np.mean(train_times[rep_name]))

            clean_predictions[(m_name, rep_name)] = {
                "y_true": v.y_test,
                "y_pred": yp,
                "y_score": ys if ys is not None else np.zeros_like(v.y_test, dtype=np.float64),
            }

            clean_rows.append(
                {
                    "dataset": ds_name,
                    "representation": rep_name,
                    "n_features": len(v.feature_columns),
                    "model": m_name,
                    "train_time_s": t_train_mean,
                    "train_time_std_s": float(np.std(train_times[rep_name])),
                    "test_time_s": t_test,
                    **m,
                }
            )
            print(
                f"  [CLEAN] {m_name.upper():3s} ({rep_name:9s}, d={len(v.feature_columns):2d}) | "
                f"AtkF1={m['attack_f1']:.4f} | WF1={m['weighted_f1']:.4f} | "
                f"MCC={m['mcc']:.4f} | ROC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | "
                f"Train={t_train_mean:.3f}s",
                flush=True,
            )

            for sg in compute_subgroup_breakdown(v.y_test, yp, ys, v.meta_test, group_cols):
                subgroup_rows.append(
                    {"dataset": ds_name, "representation": rep_name, "model": m_name, **sg}
                )

    # 2. Optional clean reference baseline table (Dummy, LDA, ET, DT, RF, XGB) + ablations
    ref_rows: list[dict[str, Any]] = []
    if run_reference_table:
        for rep_name in ("processed", "refined"):
            v = views[rep_name]
            for m_name in REFERENCE_MODELS:
                if (m_name, rep_name) in fitted_models:
                    # Reuse already computed primary row
                    match = [r for r in clean_rows if r["model"] == m_name and r["representation"] == rep_name][0]
                    ref_rows.append(match)
                    continue
                clf, t_fit, _ = fit_timed(m_name, v.X_train, v.y_train, seed=seed, n_jobs=-1, n_repeats=1)
                yp, ys, t_test = predict_with_scores(clf, v.X_test)
                m = compute_binary_metrics(v.y_test, yp, ys)
                ref_rows.append(
                    {
                        "dataset": ds_name,
                        "representation": rep_name,
                        "n_features": len(v.feature_columns),
                        "model": m_name,
                        "train_time_s": t_fit,
                        "train_time_std_s": 0.0,
                        "test_time_s": t_test,
                        **m,
                    }
                )
        # Dataset-specific scientific reference checks
        if ds_name == "sandi_iec61850":
            ref_rows.extend(_run_sv_only_ablation(cfg, bundle, seed=seed))
        elif ds_name == "sandi_iec104":
            ref_rows.extend(_run_iec104_full_reference(cfg, adapter, seed=seed))

    # 3. Black-Box Adversarial Attacks (paired eligible attack samples D_{c,a})
    adv_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    attack_results_store: dict[tuple[str, str, str], AttackRunResult] = {}

    for m_name in models:
        m_proc = fitted_models[(m_name, "processed")]
        m_ref = fitted_models[(m_name, "refined")]

        eligible_idx = select_paired_eligible_attacks(
            model_processed=m_proc,
            X_ap_processed=fe_res.processed.X_attack_pool,
            model_refined=m_ref,
            X_ap_refined=fe_res.refined.X_attack_pool,
            y_ap=fe_res.processed.y_attack_pool,
            n_samples=n_attack_samples,
            seed=seed,
        )
        print(
            f"\n  [ATTACK POOL] {m_name.upper()}: selected {len(eligible_idx)} paired initially-detected attack samples.",
            flush=True,
        )
        if len(eligible_idx) == 0:
            continue

        # Optional benign pool for boundary init if explicitly requested
        benign_proc = (
            fe_res.processed.X_attack_pool[fe_res.processed.y_attack_pool == 0]
            if use_benign_init
            else None
        )
        benign_ref = (
            fe_res.refined.X_attack_pool[fe_res.refined.y_attack_pool == 0]
            if use_benign_init
            else None
        )

        for atk_name in attacks:
            res_by_rep: dict[str, AttackRunResult] = {}
            for rep_name, model_obj, v, b_pool in (
                ("processed", m_proc, fe_res.processed, benign_proc),
                ("refined", m_ref, fe_res.refined, benign_ref),
            ):
                X_eval = v.X_attack_pool[eligible_idx]
                y_eval = v.y_attack_pool[eligible_idx]
                res = run_evasion_attack(
                    attack_name=atk_name,
                    model=model_obj,
                    model_name=m_name,
                    representation=rep_name,
                    X_eval=X_eval,
                    y_eval=y_eval,
                    seed=seed,
                    max_iter=max_iter,
                    x_adv_init_pool=b_pool,
                )
                res_by_rep[rep_name] = res
                attack_results_store[(m_name, rep_name, atk_name)] = res

                # Save adversarial artifact (.npz) for downstream Stages 4, 5, 6
                np.savez_compressed(
                    adv_dir / f"{m_name}_{rep_name}_{atk_name}.npz",
                    eligible_pool_idx=eligible_idx,
                    X_clean=res.X_clean,
                    X_adv=res.X_adv,
                    y_true=res.y_true,
                    y_pred_clean=res.y_pred_clean,
                    y_pred_adv=res.y_pred_adv,
                    detected_mask=res.detected_mask,
                    evaded_mask=res.evaded_mask,
                    per_sample_times_s=res.per_sample_times_s,
                )

                adv_rows.append(
                    {
                        "dataset": ds_name,
                        "model": m_name,
                        "representation": rep_name,
                        "n_features": len(v.feature_columns),
                        "attack": atk_name,
                        "n_samples": res.n_samples,
                        "n_initially_detected": res.n_initially_detected,
                        "n_evaded": res.n_evaded,
                        "asr": res.asr,
                        "attack_f1_clean": res.delta_f1["attack_f1_clean"],
                        "attack_f1_adv": res.delta_f1["attack_f1_adv"],
                        "delta_attack_f1": res.delta_f1["delta_attack_f1"],
                        "weighted_f1_clean": res.delta_f1["weighted_f1_clean"],
                        "weighted_f1_adv": res.delta_f1["weighted_f1_adv"],
                        "delta_weighted_f1": res.delta_f1["delta_weighted_f1"],
                        "total_attack_time_s": res.total_time_s,
                        "evaded_time_sum_s": res.evaded_time_sum_s,
                        "evaded_time_mean_s": res.evaded_time_mean_s,
                        "mean_l0_evaded": res.norms_evaded["mean_l0"],
                        "mean_l2_evaded": res.norms_evaded["mean_l2"],
                        "mean_linf_evaded": res.norms_evaded["mean_linf"],
                        "mean_cosine_evaded": res.norms_evaded["mean_cosine_sim"],
                    }
                )
                print(
                    f"    [ADV] {m_name.upper():3s} | {rep_name:9s} | {atk_name:11s} | "
                    f"ASR={res.asr:.3f} ({res.n_evaded:2d}/{res.n_initially_detected:2d}) | "
                    f"dAtkF1={res.delta_f1['delta_attack_f1']:.3f} | "
                    f"TotalT={res.total_time_s:.2f}s | MeanL2={res.norms_evaded['mean_l2']:.4f}",
                    flush=True,
                )

            # Paired Processed vs Refined comparison strictly over S^succ_{c,a} (itasec.pdf Eq. 14)
            rp = res_by_rep["processed"]
            rr = res_by_rep["refined"]
            paired_t = compute_paired_success_timing(
                rp.evaded_mask, rp.per_sample_times_s, rr.evaded_mask, rr.per_sample_times_s
            )
            c_proc = [r for r in clean_rows if r["model"] == m_name and r["representation"] == "processed"][0]
            c_ref = [r for r in clean_rows if r["model"] == m_name and r["representation"] == "refined"][0]
            t_train_delta_pct = (
                100.0 * (c_proc["train_time_s"] - c_ref["train_time_s"]) / c_proc["train_time_s"]
                if c_proc["train_time_s"] > 0
                else float("nan")
            )
            paired_rows.append(
                {
                    "dataset": ds_name,
                    "model": m_name,
                    "attack": atk_name,
                    "d_processed": len(fe_res.processed.feature_columns),
                    "d_refined": len(fe_res.refined.feature_columns),
                    "train_time_processed_s": c_proc["train_time_s"],
                    "train_time_refined_s": c_ref["train_time_s"],
                    "train_time_reduction_pct": t_train_delta_pct,
                    "asr_processed": rp.asr,
                    "asr_refined": rr.asr,
                    "delta_asr_ref_minus_proc": rr.asr - rp.asr,
                    "delta_attack_f1_processed": rp.delta_f1["delta_attack_f1"],
                    "delta_attack_f1_refined": rr.delta_f1["delta_attack_f1"],
                    "total_time_processed_s": rp.total_time_s,
                    "total_time_refined_s": rr.total_time_s,
                    "total_time_reduction_pct": (
                        100.0 * (rp.total_time_s - rr.total_time_s) / rp.total_time_s
                        if rp.total_time_s > 0
                        else float("nan")
                    ),
                    **paired_t,
                }
            )

    # 4. Save all CSVs + run metadata JSON
    df_clean = pd.DataFrame(clean_rows)
    df_ref = pd.DataFrame(ref_rows)
    df_sub = pd.DataFrame(subgroup_rows)
    df_adv = pd.DataFrame(adv_rows)
    df_paired = pd.DataFrame(paired_rows)

    df_clean.to_csv(metrics_dir / f"{ds_name}_clean_baselines.csv", index=False)
    if not df_ref.empty:
        df_ref.to_csv(metrics_dir / f"{ds_name}_reference_table.csv", index=False)
    if not df_sub.empty:
        df_sub.to_csv(metrics_dir / f"{ds_name}_subgroups.csv", index=False)
    df_adv.to_csv(metrics_dir / f"{ds_name}_adversarial_results.csv", index=False)
    df_paired.to_csv(metrics_dir / f"{ds_name}_paired_comparison.csv", index=False)

    run_meta = {
        "dataset_name": ds_name,
        "config_path": config_path,
        "seed": seed,
        "parquet_sha256": bundle.manifest.get("parquet_sha256"),
        "split_hash": fe_res.splits.split_hash,
        "n_attack_samples": n_attack_samples,
        "max_iter": max_iter,
        "attacks": list(attacks),
        "models": list(models),
        "use_benign_init": use_benign_init,
        "hardware": collect_hardware_metadata(),
    }
    with (metrics_dir / f"{ds_name}_run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(run_meta, fh, indent=2)

    # 5. Generate Stage 2 thesis-ready figures + backing CSVs
    saved_figs = generate_stage2_figures(
        dataset_name=ds_name,
        df_clean=df_clean,
        df_adv=df_adv,
        clean_predictions=clean_predictions,
        attack_results=attack_results_store,
        output_dir=fig_dir,
    )
    print(f"  [PLOTS] Saved {len(saved_figs)} Stage 2 figure/CSV files under {fig_dir}", flush=True)

    return {
        "clean": df_clean,
        "reference": df_ref,
        "subgroups": df_sub,
        "adversarial": df_adv,
        "paired": df_paired,
        "figures": saved_figs,
    }
