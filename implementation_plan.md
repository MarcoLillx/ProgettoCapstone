# Milestone 2 Extension Implementation Plan — Diagnostic Layer & Legacy-Comparable Benchmark (Approved & Corrected)

This plan details the focused extension to Milestone 2: introducing a rich diagnostic reporting layer and a clearly separated secondary benchmark (`legacy_random_split`) without altering or weakening the primary leakage-safe `chronological_grouped_v2` baseline protocol or its leaderboard ranking.

---

## Approved Mandatory Corrections

1. **Legacy-Comparable Track Matching Previous Report (`canonical_downsampled_legacy` & `legacy_original_csv`)**:
   To truly match the previous report (~30,000 normal rows and ~2,000 attack rows, ~15:1 imbalance, stratified random split reporting weighted F1 and accuracy), two modes are supported:
   - **Mode B (`canonical_downsampled_legacy` - default cleaner comparable variant)**: Uses the canonical dataset (`ciss_raw_canonical.parquet` with `model_eligible == True`), downsamples normal rows randomly (`seed=42`) to exactly `30,000` while retaining all `1,979` attack rows (~15.1:1 imbalance), then applies a stratified `60% train / 20% validation / 20% test` split.
   - **Mode A (`legacy_original_csv` - direct reproduction option)**: Can load `ciss_processed.csv` / `ciss_refined.csv` directly when exact legacy CSV matching is requested.

2. **Non-Destructive Run Directory Layout**:
   Existing artifacts in `outputs/milestone_2/run_20260711_230135` (`leaderboard.csv`, `full_physical/`, `refined_physical/`, `run_config.json`, `dataset_verification_hashes.json`) are preserved 100% untouched. All extension outputs are added into clean non-conflicting subfolders inside the existing run folder (or a new run folder):
   - `diagnostics/` (for `diagnostic_summary.csv`, `threshold_sensitivity.csv`, `curves/`, `score_distributions/`, `sanity_check_report.json`)
   - `legacy_random_split/` (for `legacy_comparable_baseline_table.csv`, `full_metrics.csv`, `confusion_matrices/`)
   - `adversarial_schema/` (for `adversarial_metrics_schema.csv`)

3. **Dummy Baselines Included in Legacy Track**:
   In the legacy-comparable benchmark, `DummyAlwaysNormal`, `DummyAlwaysAttack`, and `StratifiedDummy` (`scikit-learn` `DummyClassifier`) are included alongside `LogReg`, `DT`, `RF`, and `XGB`. Their accuracy, weighted F1, macro F1, attack recall, attack F1, and balanced accuracy are reported explicitly to demonstrate why weighted F1 and accuracy can be misleading under severe class imbalance.

4. **Strict `final_test` Policy for Legacy Track (Policy A)**:
   The primary `chronological_grouped_v2` final test remains strictly sealed. For `legacy_random_split`, **Policy A** is strictly enforced by default: all rows belonging to the chronological `final_test` partition (`August 5–6`) are excluded before downsampling and splitting, guaranteeing zero leakage across the entire project.

5. **Behavior Classification Strict Precedence**:
   In `diagnostics.py`, behavior classification follows strict override precedence:
   1. `alarm-all` / `near alarm-all`: if `predicted_positive_rate > 0.90` or `fpr > 0.90`
   2. `miss-all` / `near miss-all`: if `predicted_positive_rate < 0.01` or `attack_recall < 0.05`
   3. `weakly_discriminative`: if `abs(pr_auc - attack_base_rate) < 0.02` (or `pr_auc < 1.5 * attack_base_rate`) or `abs(roc_auc - 0.50) < 0.05`
   4. `meaningfully_discriminative`: otherwise.
   (*Note: If a model triggers both `alarm-all`/`miss-all` and `weakly_discriminative`, `alarm-all` or `miss-all` strictly overrides `weakly_discriminative`.*)

6. **Sanity Check Sample Alignment Against Canonical Labels**:
   Check 2 in the sanity verification suite reloads canonical labels from `ciss_raw_canonical.parquet` (or `canonical_split.csv`) directly by `sample_id` and asserts that every single prediction row exactly matches the true `binary_label` from the canonical source.

7. **Adversarial Schema Only**:
   Only `adversarial_schema/adversarial_metrics_schema.csv` is created. No adversarial attacks (ZOO, Boundary, HopSkipJump, Sign-OPT, adversarial training, transferability, XAI) are executed.

---

## Proposed Technical Implementation

### 1. `ml_extension/models/diagnostics.py`
- Implements `generate_diagnostic_report(run_dir: Path, data_cfg: dict, model_cfg: dict)`:
  - Scans `run_dir` for candidate directories (`full_physical/*`, `refined_physical/*`).
  - For each candidate, loads development OOF (`development/oof_predictions.parquet`) and attack validation (`attack_validation/predictions.parquet`) predictions.
  - Reloads canonical `binary_label` by `sample_id` from `ciss_raw_canonical.parquet` to verify 100% label alignment.
  - Computes all 15 metrics across development OOF and attack validation:
    `attack_base_rate`, `predicted_positive_rate`, `accuracy`, `weighted_f1`, `macro_f1`, `attack_precision`, `attack_recall`, `attack_f1`, `balanced_accuracy`, `fpr`, `fnr`, `pr_auc`, `roc_auc`, `confusion_matrix`, `behavior_classification`.
  - Saves `diagnostics/diagnostic_summary.csv`.
  - Generates curve and distribution data and plots under `diagnostics/curves/` and `diagnostics/score_distributions/`:
    - PR curves (`pr_curve_dev.csv`, `pr_curve_dev.png`, `pr_curve_val.csv`, `pr_curve_val.png`)
    - ROC curves (`roc_curve_dev.csv`, `roc_curve_dev.png`, `roc_curve_val.csv`, `roc_curve_val.png`)
    - Score distributions (`score_dist_dev.csv`, `score_dist_dev.png`, `score_dist_val.csv`, `score_dist_val.png`)
  - Computes threshold sensitivity on development OOF (`max_attack_f1`, `max_weighted_f1`, `max_balanced_accuracy`, `max_fpr_0.01`, `max_fpr_0.05`, `max_fpr_0.10`), evaluates on attack validation, and outputs `diagnostics/threshold_sensitivity.csv`.
  - Executes all 7 sanity checks and outputs `diagnostics/sanity_check_report.json`.
  - Creates `adversarial_schema/adversarial_metrics_schema.csv`.

### 2. `ml_extension/models/legacy_protocol.py`
- Implements `run_legacy_comparable_benchmark(data_cfg: dict, model_cfg: dict, output_dir: Path, mode: str = "canonical_downsampled_legacy")`:
  - Enforces Policy A (`final_test` rows excluded).
  - Downsamples normal rows (`seed=42`) to `30,000` while retaining all `1,979` attack rows (~31,979 total).
  - Performs stratified `60/20/20` split (`19,187` train, `6,396` validation, `6,396` test).
  - Evaluates `DummyAlwaysNormal`, `DummyAlwaysAttack`, `StratifiedDummy`, `LogReg`, `DT`, `RF`, and `XGB` across `full_physical` and `refined_physical`.
  - Calibrates threshold on the `20% validation` set and evaluates on the `20% test` set.
  - Outputs `legacy_random_split/legacy_comparable_baseline_table.csv`, `legacy_random_split/full_metrics.csv`, and `legacy_random_split/confusion_matrices/`.

### 3. Pipeline & Persistence Updates
- Updates `persistence.py` to ensure all new runs create `diagnostics/` and `adversarial_schema/` cleanly without moving or altering primary candidate subdirectories.
- Updates `pipeline.py` CLI to support:
  - `--run-diagnostics PATH`: Run diagnostics suite on an existing run directory (`outputs/milestone_2/run_20260711_230135`).
  - `--protocol legacy_random_split`: Run the legacy-comparable benchmark track.

---

## Verification Plan

1. Run automated test verification suite: `pytest tests/ -v`
2. Run diagnostic reporter on existing run: `python -m ml_extension.models.pipeline --run-diagnostics outputs/milestone_2/run_20260711_230135`
3. Run legacy-comparable benchmark: `python -m ml_extension.models.pipeline --protocol legacy_random_split --output-dir outputs/milestone_2/run_20260711_230135`
