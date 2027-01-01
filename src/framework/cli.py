"""Reproducible CLI entrypoint for the Cross-Layer OT IDS Framework."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from framework.adapters import get_adapter
from framework.attacks.evasion import ALL_ATTACKS
from framework.attacks.runner import run_stage2_experiment
from framework.features import FeatureEngineeringEngine
from framework.models import PRIMARY_MODELS
from framework.utils import load_config, resolve_path, set_global_seed
from framework.visualization.stage1_plots import save_correlation_heatmaps


def cmd_ingest(config_paths: list[str], force: bool = False) -> None:
    """Run Stage 1 ingestion + train-only Processed -> Refined feature summary."""
    for cfg_path in config_paths:
        cfg = load_config(cfg_path)
        set_global_seed(int(cfg.get("seed", 42)))
        adapter = get_adapter(cfg)

        print(f"\n=== [STAGE 1] Ingesting {cfg['dataset_name']} ({cfg_path}) ===")
        bundle = adapter.ingest(force=force)

        engine = FeatureEngineeringEngine(cfg)
        fe_res = engine.prepare(bundle)
        sweep = engine.threshold_sweep(bundle, splits=fe_res.splits)

        summary: dict[str, Any] = {
            "dataset_name": bundle.dataset_name,
            "parquet_path": str(bundle.parquet_path),
            "parquet_size_mb": bundle.manifest.get("parquet_size_mb"),
            "parquet_sha256": bundle.manifest.get("parquet_sha256"),
            "split_hash": fe_res.splits.split_hash,
            "n_rows_total": len(bundle.df),
            "split_sizes": {
                "train": int(len(fe_res.splits.train_idx)),
                "attack_pool": int(len(fe_res.splits.attack_pool_idx)),
                "test": int(len(fe_res.splits.test_idx)),
            },
            "class_distribution": bundle.manifest.get("class_distribution"),
            "n_features_processed": len(fe_res.processed.feature_columns),
            "n_constant_dropped": len(fe_res.constant_dropped),
            "n_correlated_dropped": len(fe_res.correlated_dropped),
            "n_features_refined": len(fe_res.refined.feature_columns),
            "constant_dropped": fe_res.constant_dropped,
            "correlated_dropped": fe_res.correlated_dropped,
            "refined_features": fe_res.refined.feature_columns,
            "threshold_sweep": sweep,
        }

        summary_path = Path(adapter.output_dir) / f"{bundle.dataset_name}_fe_summary.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        print(
            f"  Parquet: {bundle.parquet_path} ({summary['parquet_size_mb']} MB, "
            f"SHA-256={summary['parquet_sha256'][:12]}...)"
        )
        print(
            f"  Rows: {summary['n_rows_total']:,} | Split (60/20/20): "
            f"{summary['split_sizes']['train']:,} / {summary['split_sizes']['attack_pool']:,} / "
            f"{summary['split_sizes']['test']:,} | SplitHash={summary['split_hash'][:12]}..."
        )
        print(
            f"  Features: Processed={summary['n_features_processed']} -> "
            f"Refined={summary['n_features_refined']} "
            f"(const_drop={summary['n_constant_dropped']}, corr>|{fe_res.correlation_threshold}|_drop={summary['n_correlated_dropped']})"
        )
        print(f"  Saved FE summary to {summary_path}")


def cmd_plot_eda(config_paths: list[str], output_dir: str) -> None:
    """Generate Stage 1 Processed vs Refined correlation heatmaps (+ backing CSVs)."""
    out_path = resolve_path(output_dir)
    for cfg_path in config_paths:
        cfg = load_config(cfg_path)
        set_global_seed(int(cfg.get("seed", 42)))
        bundle = get_adapter(cfg).load_parquet()
        fe_res = FeatureEngineeringEngine(cfg).prepare(bundle)
        saved = save_correlation_heatmaps(fe_res, out_path)
        print(f"[EDA] {cfg['dataset_name']} -> {[p.name for p in saved.values()]}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="framework.cli",
        description="Cross-Layer (Physical + Network) Adversarial-Resilient IDS Framework",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Stage 1: Ingest datasets to float32 Parquet and run FE audit")
    p_ingest.add_argument(
        "--config",
        nargs="+",
        required=True,
        help="One or more dataset YAML config paths (e.g. configs/sandi_iec104.yaml)",
    )
    p_ingest.add_argument("--force", action="store_true", help="Re-ingest even if Parquet already exists")

    p_eda = sub.add_parser("plot-eda", help="Stage 1: Generate Processed vs Refined correlation heatmaps")
    p_eda.add_argument("--config", nargs="+", required=True)
    p_eda.add_argument("--output-dir", default="results_sandi2024/figures/stage1_eda")

    p_s2 = sub.add_parser("stage2", help="Stage 2: Train baselines and run ART black-box evasion attacks")
    p_s2.add_argument("--config", nargs="+", required=True)
    p_s2.add_argument("--n-samples", type=int, default=50, help="Eligible detected attack samples per model")
    p_s2.add_argument("--max-iter", type=int, default=50, help="Max attack optimization iterations")
    p_s2.add_argument("--attacks", nargs="+", default=list(ALL_ATTACKS), choices=list(ALL_ATTACKS))
    p_s2.add_argument("--models", nargs="+", default=list(PRIMARY_MODELS), choices=list(PRIMARY_MODELS))
    p_s2.add_argument("--train-repeats", type=int, default=3, help="Alternating fit repeats for timing")
    p_s2.add_argument("--use-benign-init", action="store_true", help="Initialize Boundary/HSJ from Attack Pool benign samples")
    p_s2.add_argument("--skip-reference-table", action="store_true")
    p_s2.add_argument("--output-root", default="results_sandi2024")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest":
        cmd_ingest(args.config, force=args.force)
    elif args.command == "plot-eda":
        cmd_plot_eda(args.config, output_dir=args.output_dir)
    elif args.command == "stage2":
        for cfg_p in args.config:
            run_stage2_experiment(
                config_path=cfg_p,
                n_attack_samples=args.n_samples,
                max_iter=args.max_iter,
                attacks=tuple(args.attacks),
                models=tuple(args.models),
                train_repeats=args.train_repeats,
                use_benign_init=args.use_benign_init,
                run_reference_table=not args.skip_reference_table,
                output_root=args.output_root,
            )


if __name__ == "__main__":
    main()
