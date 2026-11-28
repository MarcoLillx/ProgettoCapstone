# Master Task Tracker: CISS IDS Evaluation Pipeline

## Phase 1: Completed Historical Checklists (Milestone 1 & 1.1–1.2)

### 1. Configuration & Centralized Aliases
- [x] Update `configs/data.yaml` with alias lists (`Attack Stat`, `Attack Tar`, `Attack Typ`, `Attack Int`, `Attack Mod`, `Attack Out`, `Target Sel`, `Entry Poin`, `Attack Sub`, `Point ASD`), `timestamp.column_aliases`, `continuity.boundary_window_seconds: 600`, strict settings, and exact raw data path without symlinks.
- [x] Create `ml_extension/utils/aliases.py` to centralize alias resolution across schema, labeling, and loading while preserving original column names.

### 2. Core Data Layer Modules
- [x] Refactor `ml_extension/data/raw_loader.py` (idempotent loading, stable IDs, `original_column_count`, schema validation).
- [x] Refactor `ml_extension/data/schema.py` (centralized aliases, mutability classification: `controllable`, `spoofable`, `immutable`, `unknown`).
- [x] Refactor `ml_extension/data/labels.py` (per-file validation, disagreement reporting, explicit resolution tracking fields).
- [x] Refactor `ml_extension/data/episodes.py` (attack episodes, normal blocks, campaign thresholds: 30, 60, 300, 3600 seconds).
- [x] Refactor `ml_extension/data/duplicates.py` (exact pre-audit checks across 5 distinct categories, `duplicate_groups.csv` & `duplicate_occurrences.csv`).
- [x] Refactor `ml_extension/data/splitting.py` (600s boundary window, multi-objective optimization, exact row duplicate safety across partitions, k=5/k=3 CV feasibility).

### 3. Pipeline Orchestrator & Legacy Reconciliation
- [x] Create `ml_extension/data/pipeline.py` (idempotent orchestrator) to run `raw_loader` -> `schema` -> `labels` -> `episodes` -> `duplicates` -> `splitting` in sequence.
- [x] Create `ml_extension/data/legacy_comparison.py` (reconciling raw vs legacy label discrepancy and dataset dimensions).

### 4. Data Layer Verification & Freezing
- [x] Run comprehensive synthetic and real-data test suite (`pytest tests/ -v`) — 100% pass rate across data layer tests.
- [x] Execute `python -m ml_extension.data.pipeline` to generate all canonical data (`ciss_raw_canonical.parquet`), splits (`chronological_grouped_v2`), and manifests.
- [x] Write complete repository and data audit reports (`docs/repository_audit.md`, `docs/data_audit.md`, `docs/data_splitting.md`, `docs/revised_experimental_protocol.md`).
- [x] Generate `selected_split_manifest.json` with cryptographic content hashes (`compute_canonical_content_hash`, `compute_split_content_hash`) and seal `final_test`.

---

## Phase 2: Active Milestone 2 Checklist (Baseline Modeling, Calibration & Extensions)

### 1. Preparation & Pre-execution Verification
- [x] Verify Milestone 2 implementation scaffold (`ml_extension/models/`) against `data.yaml` & `model.yaml`.
- [x] Run automated test suite (`python -m pytest tests/ -v`) to confirm baseline health.

### 2. Primary Milestone 2 Baseline Run (`chronological_grouped_v2`)
- [x] Execute `python -m ml_extension.models.pipeline`.
- [x] Verify run directory output (`outputs/milestone_2/run_20260711_230135`).
- [x] Verify `dataset_verification_hashes.json` against canonical source parquets.
- [x] Verify `leaderboard.csv` ranked strictly descending by `cross_fitted_attack_f1` for all 8 official classical candidates (`LogReg`, `DT`, `RF`, `XGB` across `full_physical` / `refined_physical`).
- [x] Confirm no `final_test` sample IDs appear in any artifact or fold definition.
- [x] Confirm `attack_validation` did not influence candidate definition, preprocessing rules, thresholds, or ranking.

### 3. Strengthened Diagnostic Evaluation Track (Non-destructive)
- [x] Implement & verify `ml_extension/models/diagnostics.py` with 7 strengthened sanity checks:
  - Check 1: Exactly one OOF prediction per development sample.
  - Check 2: Canonical label vs `y_true` prediction alignment.
  - Check 3: Zero `final_test` leakage across all predictions and fold IDs.
  - Check 4: Zero `sample_id` and zero `continuity_group` overlap between `train` and `validation` folds.
  - Check 5: Every train/val fold contains attack instances.
  - Check 6: Retained features contain zero forbidden columns (`P1SA1`, `Plant`, `timestamp_raw`, `PLC1-6`, `Attack Id`, `Intent`, and columns loaded from `data.yaml` / `feature_schema.csv`).
  - Check 7: Leaderboard monotonicity and exact `tau_deploy` threshold matching with loud error on missing artifacts.
- [x] Make `run_diagnostics_pipeline` raise a fatal `RuntimeError` if `report["all_passed"] is False`.
- [x] Execute `python -m ml_extension.models.pipeline --run-diagnostics outputs/milestone_2/run_20260711_230135`.
- [x] Verify `diagnostic_summary.csv`, `threshold_sensitivity.csv`, curves (`PR`, `ROC`, `Score Distributions`), and `sanity_check_report.json` (`all_passed: true`).

### 4. Secondary Legacy-Comparable Benchmark Track (`canonical_downsampled_legacy`)
- [x] Implement & verify `ml_extension/models/legacy_protocol.py` (Mode B: `canonical_downsampled_legacy`).
- [x] Execute `python -m ml_extension.models.pipeline --protocol legacy_random_split --legacy-mode canonical_downsampled_legacy --output-dir outputs/milestone_2/run_20260711_230135`.
- [x] Verify `legacy_dataset_composition.csv` (Total=223,625 -> Excluded `final_test`=69,652 -> Retained Normal downsampled to 30,000 + 1,248 Attacks; 3.9939% attack ratio).
- [x] Verify `legacy_comparable_baseline_table.csv` & `full_metrics.csv` (`outputs/milestone_2/run_20260711_230135/legacy_random_split/`) across Dummy baselines and classical models under `60/20/20` stratified split.

### 5. Final Verification & Deliverable Sign-off
- [x] Create empty `adversarial_schema/adversarial_metrics_schema.csv` template.
- [x] Run full automated test suite (`python -m pytest tests/ -v`) — **60/60 tests passed (100%)**.
- [x] Reconcile `walkthrough.md` table directly from `leaderboard.csv` artifacts, remove hardcoded `final_test` dates, clarify feature count reduction (`58 -> 52 -> 41`), and add exact result interpretation.
