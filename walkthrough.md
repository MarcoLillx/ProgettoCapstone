# Walkthrough: Milestone 2 Baseline Execution, Diagnostics & Legacy Track Extension

## Overview

We have successfully completed and verified all phases of **Milestone 2**, including the full baseline modeling run (`chronological_grouped_v2`), the non-destructive **Diagnostics & Verification Track** (`Check 1–7`), and the **Legacy-Comparable Benchmark Track** (`canonical_downsampled_legacy`).

All tasks were executed under strict methodological guarantees:
1. **Zero `final_test` Leakage**: All `final_test` rows defined by `chronological_grouped_v2 / canonical_split.csv` remain completely sealed and inaccessible across all primary, diagnostic, and legacy evaluation tracks.
2. **Strict Protocol Separation**: Diagnostic metrics and legacy benchmarks are cleanly isolated inside `diagnostics/` and `legacy_random_split/` within the target run directory (`outputs/milestone_2/run_20260711_230135`).
3. **Automated Verification**: Our comprehensive test suite (`pytest tests/ -v`) passed **60/60 tests (100% pass rate in ~5m20s)**, including 7 new failure-injection tests verifying strict rejection of invalid OOFs, label mismatches, final test leakage, fold continuity group overlaps (`Check 4`), forbidden metadata columns (`Check 6`), and `tau_deploy` threshold discrepancies (`Check 7`).

---

## 1. Primary Milestone 2 Baseline Run (`chronological_grouped_v2`)

Command executed:
```bash
python -m ml_extension.models.pipeline
```
- **Output Run Directory**: `outputs/milestone_2/run_20260711_230135`
- **Verification Hashes**: `dataset_verification_hashes.json` matches canonical data source digests (`SHA256: 3cde1b86...` for `ciss_raw_canonical.parquet`).
- **Official Candidate Scope**: For the course project, the official default baseline consists strictly of **8 classical candidates** (`LogReg`, `DT`, `RF`, `XGB` across `full_physical` and `refined_physical` feature configs). Deep learning (`Transformer`) is designated as an optional, advanced scaffold extension and is excluded from the main classical-baseline rankings and conclusions.

### Official Classical Baseline Leaderboard (`leaderboard.csv`)
*Generated directly from `outputs/milestone_2/run_20260711_230135/leaderboard.csv`. Ranked strictly descending by `cross_fitted_attack_f1` (Phase 1).*

| Rank | Feature Config | Classifier | Cross-Fitted Attack F1 (`Phase 1`) | Pooled OOF Calibrated F1 | Calibrated `tau_deploy` | Attack Validation F1 (`Phase 2`) | Attack Validation PR-AUC | Retained Feature Count |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `full_physical` | `XGB` | **0.014588** | 0.013948 | `0.000515` | `0.024019` | 0.010500 | `52` features |
| **2** | `refined_physical` | `XGB` | **0.014586** | 0.020319 | `0.557883` | `0.012666` | 0.010495 | `41` features |
| **3** | `refined_physical` | `RF` | **0.013694** | 0.019619 | `0.090000` | `0.002210` | 0.011343 | `41` features |
| **4** | `full_physical` | `RF` | **0.012189** | 0.014047 | `0.010000` | `0.024245` | 0.012267 | `52` features |
| **5** | `full_physical` | `DT` | **0.011069** | 0.015896 | `0.668186` | `0.015291` | 0.011329 | `52` features |
| **6** | `refined_physical` | `LogReg` | **0.009360** | 0.016716 | `0.705025` | `0.010036` | 0.010152 | `41` features |
| **7** | `refined_physical` | `DT` | **0.007442** | 0.017130 | `0.527193` | `0.028092` | 0.012516 | `41` features |
| **8** | `full_physical` | `LogReg` | **0.005882** | 0.016459 | `0.701361` | `0.010695` | 0.010376 | `52` features |

### Feature Count & Schema Reconciliation
Our initial schema defines 58 total candidate physical features (`FIT*`, `LIT*`, `MV*`, `P*`, `AIT*`, `DPIT*`). During leak-free fold-local preprocessing (`FoldLocalPreprocessor`):
1. **`full_physical` (`52` retained features)**: Exactly 6 constant physical sensor columns (`AIT401`, `P102`, `P404`, `P502`, `P602`, `P603`) with zero variance across development folds are dropped (`58 - 6 = 52`).
2. **`refined_physical` (`41` retained features)**: In addition to the 6 constant columns, exactly 11 highly collinear features (`|spearman rho| > 0.95`: `FIT501`, `MV303`, `MV502`, `MV504`, `P201`, etc.) are dropped to reduce multicollinearity (`52 - 11 = 41`).

---

## 2. Diagnostics & Dynamic Sanity Check Verification

Command executed:
```bash
python -m ml_extension.models.pipeline --run-diagnostics outputs/milestone_2/run_20260711_230135
```
All outputs generated inside `outputs/milestone_2/run_20260711_230135/diagnostics/`.

### Sanity Check Report (`sanity_check_report.json`)
The verification engine (`verify_sanity_checks`) dynamically inspected every prediction file, threshold JSON, and fold directory across all candidates, verifying **`"all_passed": true`**:

- **Check 1 (`one_oof_prediction_per_dev_sample`) — PASSED**: All OOF prediction parquets exactly match the 116,205 development model-eligible samples with no duplicates or missing IDs.
- **Check 2 (`canonical_label_and_prediction_alignment`) — PASSED**: `0` label mismatches when predictions were cross-referenced against reloaded `ciss_raw_canonical.parquet`.
- **Check 3 (`zero_final_test_leakage`) — PASSED**: `0` sample IDs from the sealed `final_test` partition according to `canonical_split.csv` found anywhere inside `oof_predictions.parquet`, fold models, or validation sets.
- **Check 4 (`zero_continuity_group_overlap`) — PASSED**: `0` sample ID or `continuity_group` overlaps between `train_sample_ids.json` and `val_sample_ids.json` across all outer folds.
- **Check 5 (`every_fold_has_attack_rows`) — PASSED**: `0` train/val folds containing zero attack instances (`canonical_label == 1`).
- **Check 6 (`retained_features_contain_no_metadata_or_leakage`) — PASSED**: `0` fold models retaining forbidden columns (`P1SA1`, `Plant`, `timestamp_raw`, `PLC1-6`, audit metadata, or direct/indirect leakage columns loaded from `data.yaml` & `feature_schema.csv`).
- **Check 7 (`attack_validation_not_used_for_selection_or_ranking`) — PASSED**: `leaderboard.csv` verified strictly sorted descending by `cross_fitted_attack_f1`, and every `tau_deploy` exactly equaled its corresponding `development/deployment_threshold.json` floating-point value (`abs(tau_lb - tau_dev) < 1e-6`).

---

## 3. Secondary Legacy-Comparable Benchmark Track (`canonical_downsampled_legacy`)

Command executed:
```bash
python -m ml_extension.models.pipeline --protocol legacy_random_split --legacy-mode canonical_downsampled_legacy --output-dir outputs/milestone_2/run_20260711_230135
```

### Dataset Composition (`legacy_dataset_composition.csv`)
Under **Policy A (`final_test` partition strictly excluded before downsampling)**:
- Total canonical rows before exclusion: `223,625` (`1,979` attacks).
- Excluded `final_test` rows (sealed partition): `69,652`.
- Retained rows before downsampling: `151,745` (`1,248` attacks, `150,497` normal).
- Retained after downsampling: `31,248` (`30,000` normal + `1,248` attacks; **exact attack ratio = 3.9939%**).

### Legacy Comparability Baseline Table (`legacy_comparable_baseline_table.csv`)
*Generated directly from `outputs/milestone_2/run_20260711_230135/legacy_random_split/legacy_comparable_baseline_table.csv`. Evaluated under stratified `60/20/20` split (`Train=18,748`, `Val=6,250`, `Test=6,250`).*

| Model | Feature Config | Weighted F1 | Overall Accuracy | Attack Recall | Attack F1 | Macro F1 | Balanced Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyAlwaysNormal` | `full_physical` | **0.940408** | **96.00%** | 0.00% | 0.000000 | 0.489796 | 0.500000 |
| `DummyAlwaysAttack` | `full_physical` | 0.003077 | 4.00% | 100.00% | 0.076923 | 0.038462 | 0.500000 |
| `StratifiedDummy` | `full_physical` | 0.923112 | 92.22% | 5.20% | 0.050781 | 0.505120 | 0.505250 |
| `LogReg` | `full_physical` | 0.891242 | 86.19% | 13.20% | 0.071044 | 0.498231 | 0.512167 |
| `DT` | `full_physical` | 0.856118 | 80.03% | 26.80% | 0.096961 | 0.492355 | 0.545250 |
| `RF` | `full_physical` | 0.705690 | 58.61% | 61.60% | **0.106390** | 0.418526 | 0.600417 |
| `XGB` | `full_physical` | 0.878527 | 83.84% | 20.40% | 0.091727 | 0.501518 | 0.534417 |
| `LogReg` | `refined_physical` | **0.900401** | **87.87%** | 10.80% | 0.066502 | 0.500825 | 0.509417 |
| `DT` | `refined_physical` | 0.845927 | 78.37% | 29.20% | 0.097463 | 0.487288 | 0.548083 |
| `RF` | `refined_physical` | 0.636314 | 50.53% | **70.40%** | 0.102207 | 0.380388 | **0.600500** |
| `XGB` | `refined_physical` | 0.810614 | 72.86% | 37.20% | 0.098831 | 0.469551 | 0.557750 |

---

## 4. Result Interpretation & Conclusion

The primary chronological protocol (`chronological_grouped_v2`) is the rigorous deployment-oriented evaluation and shows weak generalization under temporal/session shift (`Phase 2 F1: 0.010–0.024`). The legacy random-split track (`canonical_downsampled_legacy`) is only for comparability with previous work and demonstrates exactly why accuracy and weighted F1 are misleading under class imbalance, since `DummyAlwaysNormal` obtains high weighted F1 (`0.9404`) and overall accuracy (`96.00%`) while detecting zero attacks (`0%` Attack Recall).

---

## 5. Automated Test Suite Status

Executed `python -m pytest tests/ -v` on branch `ml_work`:
```
================= 60 passed, 2 warnings in 320.14s (0:05:20) ==================
```
All 60 tests passing, covering pipeline isolation, leak-free preprocessing, deterministic splitting, strict threshold tie-breaking, schema verification, and all 7 dynamic sanity checks.
