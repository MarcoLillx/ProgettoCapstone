"""Simple command-line interface for running the ML extension experiments.

Delegates directly to the existing experiment scripts without duplicating logic.
Safety defaults:
- Prints the resolved script, configuration, and output path unless `--execute` is passed.
- Refuses to overwrite existing non-empty output directories (supply `--output-dir` for
  new reproductions so frozen artifacts remain untouched).
- Validates that required configs and prerequisite artifacts exist before execution.
- Preserves all existing `final_test` freeze guards.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"ERROR: Required {label} not found: {path}")


def _resolve_output_dir(cfg_path: Path | None, output_dir_arg: str | None) -> Path | None:
    if output_dir_arg:
        p = Path(output_dir_arg)
        return p if p.is_absolute() else (PROJECT_ROOT / p)
    if cfg_path and cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        out_cfg = cfg.get("output", {})
        if isinstance(out_cfg, dict):
            for key in ("base_dir", "output_dir", "run_dir"):
                if out_cfg.get(key):
                    return PROJECT_ROOT / str(out_cfg[key])
    return None


def _guard_output_dir(out_dir: Path | None) -> None:
    if out_dir is not None and out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(
            f"ERROR: Output directory already exists and is non-empty: {out_dir}\n"
            "Refusing to overwrite frozen/existing results. Pass a fresh `--output-dir <path>` to reproduce."
        )


def _build_plan(args: argparse.Namespace) -> dict[str, object]:
    if args.command == "prepare":
        if args.dataset == "swat":
            script = PROJECT_ROOT / "ml_extension" / "data" / "swat2015_pipeline.py"
            cfg = PROJECT_ROOT / "configs" / "data_swat2015.yaml"
            prereqs = [PROJECT_ROOT / "dataset" / "Kaggle" / "merged_swat.csv"]
            cmd = [sys.executable, "-u", str(script), "--config", str(cfg)]
        else:
            script = PROJECT_ROOT / "ml_extension" / "data" / "pipeline.py"
            cfg = PROJECT_ROOT / "configs" / "data.yaml"
            prereqs = [PROJECT_ROOT / "configs" / "data.yaml"]
            cmd = [sys.executable, "-u", str(script), "--config", str(cfg)]
        return {
            "description": f"Prepare canonical {args.dataset.upper()} dataset and split manifests",
            "script": script,
            "config": cfg,
            "prereqs": prereqs,
            "cmd": cmd,
            "supports_output_dir": False,
        }

    if args.command == "train":
        if args.dataset == "swat":
            if args.stage == "classical":
                script = PROJECT_ROOT / "ml_extension" / "models" / "swat_classical_benchmark.py"
                cfg = PROJECT_ROOT / "configs" / "swat_classical_benchmark.yaml"
                prereqs = [PROJECT_ROOT / "dataset" / "swat2015" / "canonical" / "swat2015_attack_v0_canonical.parquet"]
                cmd = [sys.executable, "-u", str(script), "--config", str(cfg)]
                supports_out = False
            elif args.stage == "transformer":
                script = PROJECT_ROOT / "ml_extension" / "models" / "swat_transformer_refinement.py"
                cfg = PROJECT_ROOT / "configs" / "swat_transformer_refinement.yaml"
                prereqs = [
                    PROJECT_ROOT / "dataset" / "swat2015" / "canonical" / "swat2015_attack_v0_canonical.parquet",
                    PROJECT_ROOT / "outputs" / "milestone_3_2" / "classical_benchmark" / "leaderboard.csv",
                ]
                cmd = [sys.executable, "-u", str(script), "--config", str(cfg)]
                supports_out = False
            else:
                raise SystemExit("ERROR: For --dataset swat, --stage must be 'classical' or 'transformer'.")
        else:
            if args.stage == "benchmark":
                script = PROJECT_ROOT / "ml_extension" / "models" / "ciss_benchmark.py"
                cfg = PROJECT_ROOT / "configs" / "ciss_benchmark.yaml"
                prereqs = [PROJECT_ROOT / "dataset" / "canonical" / "ciss_raw_canonical.parquet"]
                cmd = [sys.executable, "-u", str(script), "--config", str(cfg)]
                supports_out = True
            elif args.stage == "temporal":
                script = PROJECT_ROOT / "ml_extension" / "models" / "ciss_temporal_experiments.py"
                cfg = PROJECT_ROOT / "configs" / "ciss_benchmark.yaml"
                prereqs = [PROJECT_ROOT / "dataset" / "canonical" / "ciss_raw_canonical.parquet"]
                cmd = [sys.executable, "-u", str(script)]
                supports_out = False
            elif args.stage == "imbalance":
                script = PROJECT_ROOT / "ml_extension" / "models" / "ciss_imbalance_experiments.py"
                cfg = PROJECT_ROOT / "configs" / "ciss_benchmark.yaml"
                prereqs = [PROJECT_ROOT / "dataset" / "canonical" / "ciss_raw_canonical.parquet"]
                cmd = [sys.executable, "-u", str(script)]
                supports_out = False
            else:
                raise SystemExit("ERROR: For --dataset ciss, --stage must be 'benchmark', 'temporal', or 'imbalance'.")

        return {
            "description": f"Train/benchmark {args.dataset.upper()} models (stage={args.stage})",
            "script": script,
            "config": cfg,
            "prereqs": prereqs,
            "cmd": cmd,
            "supports_output_dir": supports_out,
        }

    if args.command == "evaluate":
        script = PROJECT_ROOT / "ml_extension" / "models" / "swat_final_evaluation.py"
        cfg = PROJECT_ROOT / "configs" / "swat_final_evaluation.yaml"
        prereqs = [
            PROJECT_ROOT / "dataset" / "swat2015" / "canonical" / "swat2015_attack_v0_canonical.parquet",
            PROJECT_ROOT / "outputs" / "milestone_3_2" / "transformer_and_refinement" / "consolidated_leaderboard_10_candidates.csv",
        ]
        cmd = [sys.executable, "-u", str(script), "--config", str(cfg)]
        return {
            "description": "Freeze methodology and run one-shot SWaT 2015 clean final_test evaluation",
            "script": script,
            "config": cfg,
            "prereqs": prereqs,
            "cmd": cmd,
            "supports_output_dir": False,
        }

    if args.command == "attacks":
        if args.mode == "pilot":
            script = PROJECT_ROOT / "ml_extension" / "adversarial" / "adversarial_pilot.py"
            cfg = PROJECT_ROOT / "configs" / "adversarial_pilot_corrected.yaml"
            desc = "Run controlled black-box adversarial pilot on SWaT 2015 attack_validation"
        else:
            script = PROJECT_ROOT / "ml_extension" / "adversarial" / "adversarial_evaluation.py"
            cfg = PROJECT_ROOT / "configs" / "adversarial_evaluation.yaml"
            desc = "Run frozen full black-box adversarial evaluation on SWaT 2015 final_test"
        prereqs = [
            PROJECT_ROOT / "dataset" / "swat2015" / "canonical" / "swat2015_attack_v0_canonical.parquet",
            PROJECT_ROOT / "outputs" / "milestone_3_3" / "methodology_freeze_manifest.json",
        ]
        cmd = [sys.executable, "-u", str(script), "--config", str(cfg)]
        return {
            "description": desc,
            "script": script,
            "config": cfg,
            "prereqs": prereqs,
            "cmd": cmd,
            "supports_output_dir": True,
        }

    raise SystemExit(f"ERROR: Unknown command: {args.command}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ml_extension.run",
        description="Lightweight experiment runner for the ICS IDS ML extension.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Build canonical dataset and leakage-safe splits.")
    p_prep.add_argument("--dataset", choices=["swat", "ciss"], default="swat", help="Target dataset (default: swat).")
    p_prep.add_argument("--execute", action="store_true", help="Actually execute (default prints resolved plan only).")

    p_train = sub.add_parser("train", help="Run model training and validation benchmarking.")
    p_train.add_argument("--dataset", choices=["swat", "ciss"], default="swat", help="Target dataset (default: swat).")
    p_train.add_argument(
        "--stage",
        default="classical",
        help="Stage: swat -> {classical, transformer}; ciss -> {benchmark, temporal, imbalance}.",
    )
    p_train.add_argument("--output-dir", default=None, help="Fresh output directory (where supported by target script).")
    p_train.add_argument("--execute", action="store_true", help="Actually execute (default prints resolved plan only).")

    p_eval = sub.add_parser("evaluate", help="Run frozen clean evaluation on SWaT 2015 final_test.")
    p_eval.add_argument("--execute", action="store_true", help="Actually execute (default prints resolved plan only).")

    p_atk = sub.add_parser("attacks", help="Run black-box adversarial robustness evaluation (ART 1.20.1).")
    p_atk.add_argument(
        "--mode",
        choices=["pilot", "final"],
        default="pilot",
        help="pilot = attack_validation (400 attempts); final = frozen final_test (2,120 attempts).",
    )
    p_atk.add_argument("--output-dir", default=None, help="Fresh output directory so frozen results are never overwritten.")
    p_atk.add_argument("--execute", action="store_true", help="Actually execute (default prints resolved plan only).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = _build_plan(args)

    script: Path = plan["script"]  # type: ignore[assignment]
    cfg: Path = plan["config"]  # type: ignore[assignment]
    prereqs: list[Path] = plan["prereqs"]  # type: ignore[assignment]
    cmd: list[str] = list(plan["cmd"])  # type: ignore[arg-type]
    supports_out: bool = bool(plan["supports_output_dir"])

    _require_file(script, "experiment script")
    _require_file(cfg, "configuration file")

    out_dir_arg = getattr(args, "output_dir", None)
    if out_dir_arg:
        if not supports_out:
            raise SystemExit(
                f"ERROR: Target script {script.name} does not accept --output-dir; "
                f"edit a copy of {cfg.name} to set a new output path."
            )
        out_dir = _resolve_output_dir(cfg, out_dir_arg)
        assert out_dir is not None
        cmd.extend(["--output-dir", str(out_dir)])
    else:
        out_dir = _resolve_output_dir(cfg, None)

    print(f"Task         : {plan['description']}")
    print(f"Script       : {script.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"Config       : {cfg.relative_to(PROJECT_ROOT).as_posix()}")
    if out_dir is not None:
        print(f"Output dir   : {out_dir.relative_to(PROJECT_ROOT).as_posix() if out_dir.is_relative_to(PROJECT_ROOT) else out_dir}")
    print(f"Command      : {' '.join(cmd)}")

    if not args.execute:
        print("\nDry-run only (no computation started). Re-run with `--execute` to run.")
        return 0

    for req in prereqs:
        _require_file(req, "prerequisite dataset/artifact")
    _guard_output_dir(out_dir)

    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
