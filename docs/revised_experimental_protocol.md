# Milestone 1 — Revised Experimental Protocol & Methodological Roadmap

## 1. Executive Summary & Core Principles
The `CISS 2020` dataset provides a rare, physical-process-level benchmark for Industrial Control System (ICS) and SCADA intrusion detection. However, evaluating anomaly detectors on raw physical time series requires rigorous methodological discipline to avoid synthetic overestimation of performance.

This **Revised Experimental Protocol** bridges the foundational data engineering established in **Milestone 1** with the model training, calibration, and adversarial evaluation phases (`Milestone 2` through `Milestone 5`). The protocol enforces strict boundary separation, physical units preservation, multi-level evaluation metrics, and realistic threat models for adversarial perturbation in cyber-physical environments.

---

## 2. Experimental Phases Overview

```mermaid
graph TD
    M1[Milestone 1: Data Layer & Canonicalization] --> M2[Milestone 2: Baseline Model Development & Calibration]
    M2 --> M3[Milestone 3: Hyperparameter Tuning via Grouped CV]
    M3 --> M4[Milestone 4: White-Box & Grey-Box Adversarial Evaluation]
    M4 --> M5[Milestone 5: Robustness Mitigation & Physics-Informed Defense]
```

### Phase 1: Data Layer & Canonicalization (`Milestone 1` — **Completed & Verified**)
- **Objective**: Establish a single-source-of-truth canonical dataset (`ciss_raw_canonical.parquet`, $223,625$ observations) and candidate leakage-safe partition assignments (`development`, `attack_validation`, `final_test`).
- **Core Rules**:
  - $100\%$ raw rows preserved without downsampling or arbitrary sample truncation ($223,625$ total rows, $1,979$ attack observations, $3,360$ all-physical-missing rows).
  - No preprocessing or feature scaling applied prior to split isolation.
  - Exact provenance tracking via 16-character SHA-256 derived `sample_id`s.
  - Strict candidate strategy isolation inside individual subdirectories (`dataset/splits/<strategy>/`) without global root overriding files.

#### Candidate Partition Strategies Comparison Table
To prevent premature freeze before baseline evaluation, three candidate grouping strategies have been generated across all $8$ chronological continuity groups (`CG_2020-07-27` to `CG_2020-08-06`), with `chronological_grouped_v2` serving as the primary deployment-oriented split and `diversity_balanced_grouped_v2` retained as a sensitivity split:

| Split Strategy Candidate | Partition | Continuity Groups Assigned | Total Observations | Attack Rows ($n$) | Attack Scenarios | Attack Campaigns | Distinct Attack IDs |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`chronological_grouped_v2`**<br>*(Primary Deployment Split)* | `development`<br>`attack_validation`<br>`final_test` *(Sealed)* | `CG_2020-07-27`..`CG_2020-08-03`<br>`CG_2020-08-04`<br>`CG_2020-08-05`, `CG_2020-08-06` | $118,200$<br>$35,773$<br>$69,652$ | $868$<br>$448$<br>$663$ | $41$<br>$7$<br>$15$ | $42$<br>$7$<br>$15$ | $41$<br>$7$<br>$13$ |
| **`diversity_balanced_grouped_v2`**<br>*(Sensitivity Split)* | `development`<br>`attack_validation`<br>`final_test` *(Sealed)* | `CG_2020-07-27`, `CG_2020-07-28`, `CG_2020-08-05`<br>`CG_2020-07-29`, `CG_2020-07-30`, `CG_2020-08-03`<br>`CG_2020-08-04`, `CG_2020-08-06` | $88,910$<br>$63,337$<br>$71,378$ | $658$<br>$649$<br>$672$ | $15$<br>$31$<br>$17$ | $16$<br>$31$<br>$17$ | $15$<br>$31$<br>$15$ |
| **`hybrid_grouped_v1`**<br>*(Renamed Early vs. Late Hybrid)* | `development`<br>`attack_validation`<br>`final_test` *(Sealed)* | `CG_2020-07-27`, `CG_2020-07-28`, `CG_2020-07-29`, `CG_2020-08-05`<br>`CG_2020-07-30`, `CG_2020-08-03`<br>`CG_2020-08-04`, `CG_2020-08-06` | $103,225$<br>$49,022$<br>$71,378$ | $805$<br>$502$<br>$672$ | $17$<br>$29$<br>$17$ | $18$<br>$29$<br>$17$ | $17$<br>$29$<br>$15$ |

### Phase 2: Baseline Model Development & Calibration (`Milestone 2`)
- **Objective**: Train canonical baseline anomaly detectors strictly within the `development` partition.
- **Model Categories (Restored Exact Future Scope)**:
  1. **Linear / Interpretable Baselines**: Logistic Regression (`LogReg`), Decision Tree (`DT`).
  2. **Ensemble & Tree Baselines**: Random Forest (`RF`), Gradient Boosted Decision Trees (`XGB` / XGBoost).
  3. **Deep Learning Sequence Models**: Feature-token Transformer Anomaly Detector (`Transformer`).
- **Leakage Prevention & Sealed Test Partition**: All feature scalers (`StandardScaler`, `MinMaxScaler`) and imputation transformers MUST be fit strictly on the `development` partition training folds and applied out-of-sample to validation/test partitions. The `final_test` partition remains **strictly sealed** (untouched) during all baseline training and hyperparameter tuning (`Milestones 2 & 3`).

### Phase 3: Hyperparameter Tuning via Grouped CV (`Milestone 3`)
- **Objective**: Optimize model hyperparameters across the exact continuity groups (`candidate_cv_folds.csv`) without overfitting to temporal boundaries or specific attack trajectories.
- **Statistical Significance Testing**: All candidate model comparisons across cross-validation folds must be evaluated using the **Paired Corrected Resampled t-Test** (`Nadeau & Bengio`, `Bouckaert & Frank`) to account for training set overlap across continuity folds and prevent inflated false-positive significance claims.

### Phase 4: White-Box & Black-Box Adversarial Evaluation (`Milestone 4`)
- **Objective**: Quantify the vulnerability of calibrated anomaly detectors (`LogReg`, `DT`, `RF`, `XGB`, `Transformer`) to targeted cyber-physical evasion attacks.
- **Adversarial Attack Scope (Restored Exact Black-Box Suite)**:
  - **Four Black-Box Attacks**: Specifically decision-based / black-box evasion attacks: `ZOO` (Zero-Order Optimization), `HSJ` (HopSkipJump), `Boundary Attack`, and `Sign-OPT`.
  - **Gradient-Based / White-Box Attacks**: Evaluated on differentiable architectures (`LogReg`, `Transformer`).
- **Physical Actuator & Mutability Constraints**:
  - Adversarial perturbations are restricted exclusively to columns classified as `spoofable` (`physical_continuous` sensors such as water levels `LIT*`, flow rates `FIT*`, or pressures `PIT*`).
  - Columns classified as `immutable` (`audit_metadata`, `direct_leakage`) or `controllable` (`discrete_actuator` status commands such as `MV*` or `P*`) cannot be altered by mathematical gradient-based attack generators without violating physical plant consistency.
- **Sealed Final Test Protection**: All adversarial tuning, perturbation bounding, and sensitivity validation occur strictly on `attack_validation`. The `final_test` partition remains **strictly sealed** until the single final reporting evaluation.

### Phase 5: Robustness Mitigation (`Milestone 5`)
- **Objective**: Develop and evaluate physics-informed defenses and adversarial training enhancements across all 5 primary architectures.
- **Defensive Strategies**:
  1. **Adversarial Training**: Augmenting `development` training folds with bounded black-box and white-box perturbations (`ZOO`, `HSJ`).
  2. **Physics-Informed Regularization**: Incorporating mass-balance and flow continuity residuals directly into decision boundaries or loss functions.

---

## 3. Evaluation & Reporting Framework
To capture true operational performance in highly imbalanced industrial settings ($<1\%$ attack prevalence in operational SCADA streams), every evaluated model must report metrics across all three partitions (`development`, `attack_validation`, `final_test`), maintaining strict hierarchy:

### 3.1 Point-Level (Row-Level) Metrics Hierarchy
1. **Attack-Class $\text{F1-Score}$ ($\text{Primary Metric}$)**: Harmonized point-level recall and precision computed specifically on positive attack rows (`binary_label == 1`) at the optimal calibrated classification threshold.
2. **Area Under Precision-Recall Curve ($\text{PR-AUC}$ / $\text{Average Precision}$, $\text{Secondary Metric}$)**: Evaluates classification performance across the complete decision threshold spectrum without false-positive masking.
3. **Receiver Operating Characteristic Area ($\text{ROC-AUC}$)**: Auxiliary comparison metric against legacy baselines.
4. **Fixed False Alarm Rate Thresholds ($\text{FPR} \in \{0.1\%, 1.0\%, 5.0\%\}$)**: Operational detection rate ($\text{True Positive Rate}$ / $\text{Recall}$) evaluated under strict operational constraints where false alarms cost operational downtime.

### 3.2 Episode-Level (Event-Level) Metrics
Because attacks in physical water treatment facilities occur over contiguous time windows (`attack_positive_run_id`), point-level metrics can be dominated by long, static attack durations.
- **Episode Detection Rate ($\text{EDR}$)**: Percentage of true attack episodes where at least $M$ contiguous observations are flagged as anomalous within the episode boundary.
- **Mean Time to Detection ($\text{MTTD}$)**: Elapsed physical time ($\Delta t$ in seconds) from the onset (`start_time`) of an attack episode until the first true positive alarm is triggered by the detector.
- **Normal Block False Alarm Rate ($\text{NBFAR}$)**: Percentage of clean normal temporal blocks (`NB_XXXX`) falsely interrupted by one or more false positive alarms.

---

## 4. Verification & Audit Trail Checklist
Before declaring any future milestone (`Milestones 2-5`) complete, the research pipeline must generate and verify an updated verification manifest:
1. **Canonical Hash Verification**: Confirm that model inputs match `ciss_raw_canonical.parquet` (`canonical_content_hash: 6ba8bb49587291673b3969d4e45c663c74e83008a3559566e70f88d0a90ae899`).
2. **Split Hash Verification**: Confirm that evaluation partitions match `split_config.json` (`split_content_hash: b9ebfb1ef4a0b7b9162faab93350fd70edbca71b0b059409576eb72e2365ea31`).
3. **No Direct Leakage Features**: Verify via `feature_schema.csv` that no `direct_leakage` or `audit_metadata` column is passed to `model.fit()` or `model.predict()`.
4. **Reproducibility Manifest**: Record model hyperparameters, random seeds, git commit hashes, and training duration timestamps in a structured YAML log inside `dataset/manifests/`.
