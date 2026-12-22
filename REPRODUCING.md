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
Raw and canonical datasets are ignored by Git (`.gitignore`) due to file size limits. Pre-packaged dataset archives are provided in the GitHub Release [`v1.0-datasets`](https://github.com/MarcoLillx/ProgettoCapstone/releases/tag/v1.0-datasets):

- **`swat2015_datasets.zip`** → extract into `ProgettoCapstone/` to populate `dataset/Kaggle/merged_swat.csv` and `dataset/swat2015/` (canonical Parquet, feature schema, manifests, and Split S1).
- **`ciss2020_datasets.zip`** → extract into `ProgettoCapstone/` to populate `dataset/CISS 2020/`, `dataset/ciss_processed.csv`, `dataset/ciss_refined.csv`, `dataset/scaler.pkl`, `dataset/canonical/`, `dataset/manifests/`, and `dataset/splits/`.

| Dataset | Required Local Path | Role |
| :--- | :--- | :--- |
| **SWaT 2015 (primary)** | `dataset/Kaggle/merged_swat.csv` (SHA-256 verified in `configs/data_swat2015.yaml`) | Reconstructed into `dataset/swat2015/canonical/swat2015_attack_v0_canonical.parquet` (Blocks A+D, `449,919` rows, `51` physical features, `35` episodes, Split S1) |
| **CISS 2020-OL (exploratory)** | 13 raw `.xlsx` files under `dataset/CISS 2020/CISS 2020/` (hashes in `configs/data.yaml`) | Reconstructed into `dataset/canonical/ciss_raw_canonical.parquet` |

> Full reproduction from scratch requires placing these original dataset files at the paths above (either from the `v1.0-datasets` Release or from the original dataset sources). If you extract `swat2015_datasets.zip`, `dataset/swat2015/` is also ready for immediate training/evaluation without rerunning `prepare`.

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
