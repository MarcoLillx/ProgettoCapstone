# Reproducing the ML Extension Experiments

## 1. Scope of the ML Extension
This extension implements a leakage-safe, chronological-grouped machine learning pipeline for Intrusion Detection Systems (IDS) in Industrial Control Systems (ICS). It compares five classifier architectures — Logistic Regression (`LogReg`), Decision Tree (`DT`), Random Forest (`RF`), XGBoost (`XGB`), and a Feature-Token Transformer (`FeatureTokenTransformer`) — across two physical feature representations (`full_physical` and `refined_physical`), followed by black-box evasion robustness evaluation using four Adversarial Robustness Toolbox (ART) attacks (`ZOO`, `HopSkipJump`, `Boundary`, and `Sign-OPT`) on the SWaT 2015 benchmark (plus exploratory CISS 2020-OL benchmarks).

---

## 2. Environment & Verified Dependencies
All completed experiments were executed in a local Python virtual environment (`.venv`) on Windows with an NVIDIA RTX 5060 Laptop GPU (CUDA 12.8). Verified package versions:

- `Python 3.14.6`
- `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `pyarrow==26.0.1`, `openpyxl==3.1.5`
- `scikit-learn==1.10.0`, `xgboost==3.4.1`, `torch==2.11.0+cu128` (CPU fallback supported for classical models; CUDA recommended for Transformer training)
- `adversarial-robustness-toolbox==1.20.1` (**pinned**: `Sign-OPT` compatibility relies on ART 1.20.1)
- `joblib==1.6.0`, `pyyaml==6.0.5`, `matplotlib==3.11.2`, `pytest==9.2.0`

> **Dependency note:** `requirements.txt` contains historical unpinned dependencies from the original repository and is not a full lockfile. Exact reproducibility of numerical outputs requires matching the verified versions above (especially `scikit-learn`, `xgboost`, `torch`, and `adversarial-robustness-toolbox==1.20.1`).

---

## 3. Required Datasets (Not Tracked in Git)
Raw and canonical datasets are ignored by Git (`.gitignore`) due to file size limits and **iTrust (SUTD) non-redistribution terms** (the datasets cannot be redistributed publicly or privately).

To reproduce from raw data, request access directly from **iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design** ([SWaT & CISS dataset information](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat)) and place the files at the local paths below:

| Dataset | Required Local Path | Role |
| :--- | :--- | :--- |
| **SWaT 2015 (primary)** | `dataset/Kaggle/merged_swat.csv` (SHA-256 verified in `configs/data_swat2015.yaml`) | Reconstructed into `dataset/swat2015/canonical/swat2015_attack_v0_canonical.parquet` (Blocks A+D, `449,919` rows, `51` physical features, `35` episodes, Split S1) |
| **CISS 2020-OL (exploratory)** | 13 raw `.xlsx` files under `dataset/CISS 2020/CISS 2020/` (hashes in `configs/data.yaml`) | Reconstructed into `dataset/canonical/ciss_raw_canonical.parquet` |

> **Dataset Credit:** Explicit credit is given to *iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design* for the SWaT and CISS 2020-OL datasets. Full reproduction from scratch is only possible if these original dataset files are obtained from iTrust and placed at the paths above.

---

## 4. Three Levels of Reproducibility

### A. Reproducing the Full Workflow from Original Data
Use the lightweight CLI `ml_extension/run.py` from the `ProgettoCapstone/` directory. By default, commands perform a **dry-run** showing the resolved script, config, and output path; pass `--execute` to run. Existing frozen output directories are **never overwritten** — supply a fresh `--output-dir` where supported or copy the config with a new output path.

1. **Prepare canonical dataset & chronological splits:**
   ```bash
   python -m ml_extension.run prepare --dataset swat --execute
   ```
   - *Requires:* `dataset/Kaggle/merged_swat.csv`
   - *Outputs:* `dataset/swat2015/canonical/`, `dataset/swat2015/manifests/`, `dataset/swat2015/splits/`

2. **Train & benchmark classical models (`full_physical`, 4 classifiers):**
   ```bash
   python -m ml_extension.run train --dataset swat --stage classical --execute
   ```
   - *Requires:* canonical SWaT 2015 parquet and Split S1 manifest
   - *Outputs:* `outputs/milestone_3_2/classical_benchmark/`

3. **Train & benchmark Transformer + `refined_physical` (6 new candidates, reuses 4 classical models):**
   ```bash
   python -m ml_extension.run train --dataset swat --stage transformer --execute
   ```
   - *Requires:* canonical SWaT 2015 parquet + completed classical benchmark artifacts
   - *Outputs:* `outputs/milestone_3_2/transformer_and_refinement/`

4. **Freeze methodology & run one-shot clean `final_test` evaluation:**
   ```bash
   python -m ml_extension.run evaluate --execute
   ```
   - *Requires:* all 10 trained models/preprocessors from Steps 2–3
   - *Outputs:* `outputs/milestone_3_3/` (including `methodology_freeze_manifest.json`)

5. **Run black-box adversarial evaluation (`ART 1.20.1`):**
   - Controlled `attack_validation` pilot (`400` attempts):
     ```bash
     python -m ml_extension.run attacks --mode pilot --output-dir outputs/repro_adv_pilot --execute
     ```
   - Frozen full `final_test` campaign (`2,120` attempts):
     ```bash
     python -m ml_extension.run attacks --mode final --output-dir outputs/repro_adv_final --execute
     ```
   - *Requires:* canonical SWaT 2015 parquet + `outputs/milestone_3_3/methodology_freeze_manifest.json` + all 10 frozen model/preprocessor files (`*.joblib`, `*.pt`)

*(Exploratory CISS 2020-OL workflows are also accessible via `prepare --dataset ciss` and `train --dataset ciss --stage {benchmark,temporal,imbalance}`.)*

### B. Re-Evaluating Already Trained Frozen Models (No Retraining)
If the 10 frozen models and preprocessors from `outputs/milestone_3_2/` plus `outputs/milestone_3_3/methodology_freeze_manifest.json` and the canonical SWaT 2015 parquet are present locally, Steps 4 and 5 above can be executed directly without retraining.

### C. Regenerating Paper Tables & Figures from Saved Results (No Models or Raw Data Required)
All paper tables and figures can be regenerated directly from the compact saved CSV/JSON summaries without rerunning training or attacks:
- **Clean CV & validation:** `outputs/milestone_3_2/transformer_and_refinement/consolidated_leaderboard_10_candidates.csv`, `attack_validation_detailed_summary.csv`, `learning_curves/learning_curves_summary.csv`
- **Clean `final_test`:** `outputs/milestone_3_3/final_test_consolidated_results.csv`, `dev_vs_val_vs_final_test_comparison.csv`, `final_test_per_episode_results.csv`
- **Adversarial `final_test`:** `outputs/milestone_4/final_test_evaluation/final_test_summary_by_model_attack_threat.csv`, `final_test_per_attempt_results.csv`, `final_test_within_model_comparison.csv`, `final_test_full_vs_refined_comparison.csv`

---

## 5. Recorded Computational Requirements
Observed wall-clock runtimes on the verified environment (RTX 5060 Laptop GPU, single-process inference for black-box queries):

| Stage | Workload | Recorded Wall-Clock Time |
| :--- | :--- | :--- |
| SWaT 2015 classical benchmark (`full_physical`) | `229` nominal fits | `~6–8 min` |
| SWaT 2015 Transformer + `refined_physical` | `351` nominal fits (CUDA) | `~25–35 min` |
| Clean `final_test` evaluation (10 frozen models) | `10` single-pass inferences (`140,400` rows) | `< 1 min` |
| Adversarial pilot (`attack_validation`) | `400` attempts (`419,705` oracle queries) | `4.9 min` (`295.7 s`) |
| Adversarial full evaluation (`final_test`) | `2,120` attempts (`2,160,294` oracle queries) | `35.2 min` (`2,110.8 s`) |

---

## 6. Running Automated Verification Tests
Run the regression and protocol-integrity test suite from `ProgettoCapstone/`:

```bash
# Core SWaT 2015 clean-evaluation & adversarial robustness tests (fast, ~10 s)
pytest tests/test_swat_final_evaluation.py tests/test_adversarial_evaluation.py -v

# Full test suite (requires local canonical datasets for integration tests)
pytest tests/ -v
```

---

## 7. Where to Inspect and Verify the Obtained Results
Each experimental stage writes a human-readable Markdown report alongside machine-readable CSV/JSON tables and SHA-256 integrity manifests:

| Stage | Output Directory | Key Files to Check |
| :--- | :--- | :--- |
| **1. SWaT 2015 Reconstruction** | `outputs/milestone_3_2/canonical_reconstruction/` | `pre_training_verification_report.json` (hashes, row/episode counts), `development_cross_group_duplicates.csv` |
| **2. Clean CV & Validation (10 models)** | `outputs/milestone_3_2/transformer_and_refinement/` | `benchmark_summary_report.md` (narrative summary), `consolidated_leaderboard_10_candidates.csv` (5-fold CV & `attack_validation`), `learning_curves/learning_curves_summary.csv`, `diagnostics/sanity_check_report.json` |
| **3. Clean `final_test` Evaluation** | `outputs/milestone_3_3/` | `final_clean_evaluation_report.md`, `methodology_freeze_manifest.json` (frozen models, thresholds, SHA-256), `final_test_consolidated_results.csv`, `dev_vs_val_vs_final_test_comparison.csv`, `final_test_per_episode_results.csv` |
| **4. Adversarial Pilot (`attack_validation`)** | `outputs/milestone_4/pilot_attack_validation_v2_corrected/` | `pilot_report_corrected.md`, `pilot_summary_by_model_attack_threat.csv`, `pilot_workload_and_projection.json` |
| **5. Adversarial `final_test` Campaign** | `outputs/milestone_4/final_test_evaluation/` | `final_test_adversarial_report.md`, `final_test_summary_by_model_attack_threat.csv` (ASR, Wilson CIs, queries, `L2`), `final_test_within_model_comparison.csv`, `final_test_full_vs_refined_comparison.csv`, `final_test_per_attempt_results.csv`, `final_test_execution_and_verification.json` |
| **6. Paper & Figures** | `reports/ml_project_paper/` | `main.tex`, `references.bib`, `figures/*.pdf`, regenerated via `python reports/ml_project_paper/scripts/generate_figures.py` |

*(Note: `outputs/` is ignored by `.gitignore` by default. If reproducing from scratch, verify that `artifact_checksums_sha256.json` in each output folder reports zero mismatches and that `final_test_execution_and_verification.json` shows `zero_norm_nonzero_phys_count: 0` and `all_immutable_preserved: true`.)*

### Summary of Key Reference Results (`final_test`, 140,400 rows, 3.78% attack prevalence)

#### Clean Evaluation (`outputs/milestone_3_3/final_test_consolidated_results.csv`)
| Dev Rank | Config | Classifier | $\tau_{\text{deploy}}$ | Accuracy | Attack F1 | AP | Recall | Episodes Detected |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `full_physical` | `LogReg` | 0.858 | 0.964 | 0.128 | 0.188 | 0.069 | 3/10 |
| 2 | `refined_physical` | `LogReg` | 0.868 | 0.964 | 0.110 | 0.173 | 0.059 | 2/10 |
| 3 | `refined_physical` | `FeatureTokenTransformer` | 0.952 | 0.966 | 0.209 | 0.235 | 0.120 | 3/10 |
| 4 | `full_physical` | `FeatureTokenTransformer` | 0.989 | 0.968 | **0.289** | 0.229 | **0.173** | **4/10** |
| 5 | `full_physical` | `RF` | 0.205 | 0.964 | 0.187 | **0.319** | 0.110 | **4/10** |
| 6 | `refined_physical` | `RF` | 0.223 | 0.964 | 0.188 | 0.271 | 0.111 | 3/10 |
| 7 | `full_physical` | `XGB` | 0.123 | 0.962 | 0.005 | 0.182 | 0.003 | 1/10 |
| 8 | `refined_physical` | `XGB` | 0.094 | 0.962 | 0.004 | 0.224 | 0.002 | 1/10 |
| 9 | `full_physical` | `DT` | 0.594 | 0.965 | 0.202 | 0.137 | 0.117 | 2/10 |
| 10 | `refined_physical` | `DT` | 0.594 | 0.965 | 0.202 | 0.137 | 0.117 | 2/10 |

#### Black-Box Adversarial Evaluation — Primary `sensor_only_bounded` (`outputs/milestone_4/final_test_evaluation/`)
*(2,120 total attempts across both threat models, 2,000-query cap, 0 errors; query-observed conditional ASR shown below, with initialization failures `IF` noted for decision-based attacks.)*

| Config | Classifier | Eligible TP (`n`) | ZOO ASR | HopSkipJump ASR (`IF`) | Boundary ASR (`IF`) | Sign-OPT ASR (`IF`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `full_physical` | `LogReg` | 368 (`30`) | 0.83 | 0.93 (`2`) | 0.97 (`1`) | 1.00 (`0`) |
| `refined_physical` | `LogReg` | 314 (`30`) | 0.80 | 0.93 (`2`) | 0.97 (`1`) | 1.00 (`0`) |
| `refined_physical` | `FeatureTokenTransformer` | 635 (`30`) | 0.67 | 0.57 (`13`) | 0.53 (`14`) | 0.87 (`4`) |
| `full_physical` | `FeatureTokenTransformer` | 919 (`30`) | 0.77 | 0.20 (`24`) | 0.17 (`25`) | 0.67 (`10`) |
| `full_physical` | `RF` | 581 (`30`) | 0.60 | 0.00 (`30`) | 0.00 (`30`) | 0.40 (`18`) |
| `refined_physical` | `RF` | 587 (`30`) | 0.57 | 0.00 (`30`) | 0.00 (`30`) | 0.17 (`25`) |
| `full_physical` | `XGB` | 14 (`14`) | 1.00 | 1.00 (`0`) | 1.00 (`0`) | 1.00 (`0`) |
| `refined_physical` | `XGB` | 11 (`11`) | 1.00 | 1.00 (`0`) | 1.00 (`0`) | 1.00 (`0`) |
| `full_physical` | `DT` | 623 (`30`) | 0.00 | 1.00 (`0`) | 1.00 (`0`) | 1.00 (`0`) |
| `refined_physical` | `DT` | 623 (`30`) | 0.00 | 1.00 (`0`) | 1.00 (`0`) | 1.00 (`0`) |
