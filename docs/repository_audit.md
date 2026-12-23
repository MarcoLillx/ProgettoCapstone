# Milestone 1 — Repository Audit Report

## 1. Executive Summary
This repository audit evaluates the initial codebase and environment state for the CISS 2020 Adversarial IDS research protocol. The legacy environment suffered from severe structural brittleness, missing dependencies (`scaler.pkl`, uncommitted `Target*.xlsx` files, trained models), inconsistent label evaluation, and premature global preprocessing that induced data leakage across cross-validation boundaries.

The new **`ml_extension`** package establishes a reproducible, leakage-safe, and fully idempotent data layer that directly ingests raw Excel observations without symlink indirection, preserves 100% of all 223,625 raw observations without downsampling, and enforces strict boundary and mutability semantics.

---

## 2. Repository Architecture & Layout
```
ProgettoCapstone/
├── configs/
│   └── data.yaml                  # Centralized data layer configuration & aliases
├── dataset/
│   ├── CISS 2020/CISS 2020/       # Authoritative raw Excel files (13 CISS2020_OL sessions)
│   ├── canonical/                 # Idempotent canonical Parquet dataset
│   ├── manifests/                 # Audit manifests, schema validation, & duplicate reports
│   ├── splits/                    # Leakage-safe partition splits & candidate CV folds
│   └── legacy/                    # Legacy processed/refined comparison artifacts
├── docs/
│   ├── repository_audit.md        # [This File] Repository structure & legacy analysis
│   ├── data_audit.md              # Raw dataset inspection & 1,978 vs 1,979 reconciliation
│   ├── data_splitting.md          # Multi-objective continuity grouping & split optimization
│   └── revised_experimental_protocol.md  # Complete 6-milestone research protocol
├── ml_extension/                  # Modern, modular data layer implementation
│   ├── data/
│   │   ├── raw_loader.py          # Direct Excel ingestion & per-file schema validation
│   │   ├── schema.py              # String mutability classification & leakage detection
│   │   ├── labels.py              # Per-session independent label validation
│   │   ├── episodes.py            # Attack episode & normal temporal block extraction
│   │   ├── duplicates.py          # 5-category duplicate fingerprinting & analysis
│   │   ├── splitting.py           # 600s boundary window & multi-objective splitting
│   │   ├── pipeline.py            # Idempotent single-pass orchestrator
│   │   └── legacy_comparison.py   # Provenance & label reconciliation engine
│   └── utils/
│       ├── aliases.py             # Centralized alias resolution preserving raw names
│       ├── hashing.py             # Deterministic sample_id & split hashes
│       ├── logging_utils.py       # Structured logging setup
│       └── reproducibility.py     # Git commit tracking & UTC timestamps
├── src/
│   ├── data/                      # Legacy data elaboration scripts (deprecated)
│   └── models/                    # Legacy model scripts (deprecated)
└── tests/                         # Full automated pytest test suite (20 tests, 100% pass)
```

---

## 3. Legacy Scripts Analysis & Known Vulnerabilities

### A. `src/data/pre_elaboration_ciss.py` (Legacy Preprocessing Pipeline)
- **Hardcoded & Brittle Paths**: Looked for `Target*.xlsx` and `CISS2020_OL*.xlsx` directly inside `dataset/CISS 2020/` (`glob.glob(os.path.join(RAW_DATA_DIR, "Target*.xlsx"))`), whereas the authoritative files reside in `dataset/CISS 2020/CISS 2020/`.
- **Arbitrary Downsampling**: Explicitly dropped Target rows and downsampled `30,000` normal rows (`df_normal_downsampled = resample(df_normal, n_samples=30000, replace=False, random_state=42)`), permanently discarding over `191,000` genuine industrial observations.
- **Global Data Leakage via `MinMaxScaler`**: Applied `MinMaxScaler().fit_transform(...)` globally across the entire dataset prior to splitting (`scaler = MinMaxScaler(); df_scaled = pd.DataFrame(scaler.fit_transform(features), columns=features.columns)`). This leaked test partition distribution extremes into training normalization parameters.
- **Inconsistent Case-Sensitive Attack Column Resolution**: Looked for `possible_cols = ['Attack ID', 'Attack Name', 'Attack Stat']`. When a file contained `'Attack Id'` (lowercase 'd'), legacy fell through to `'Attack Name'`, yielding exactly `1,979` positive attack rows. By contrast, independent per-session evaluation of `'Attack Id'` yields `1,978` attacks and exactly `1` row-level disagreement where `'Attack Name'` indicates attack (`Flooding`) while `'Attack Id'` is normal (`None`).

### B. Missing Legacy Artifacts & Dependencies
- **`dataset/scaler.pkl`**: Referenced by legacy evaluation scripts (`joblib.load(SCALER_FILE)`) but absent from git tracking due to `.gitignore` truncation or local deletion.
- **`Target*.xlsx` Files**: Legacy scripts attempted to ingest Target files (`Target*.xlsx`) to supplement normal observations. These files are absent from the raw directory; all `223,625` observations originate from the `13` authoritative `CISS2020_OL*.xlsx` sessions.
- **Trained Model Artifacts**: No `.pkl`, `.h5`, or `.pt` model binaries exist in the repository, confirming that all legacy results (`results/`) represent historical snapshots requiring independent reconstruction.

---

## 4. Modern Data Layer Refactoring & Idempotency
To address these architectural limitations without mutating legacy code, the `ml_extension` module enforces the following strict invariants:
1. **Zero Pre-Split Preprocessing**: All physical sensor measurements (`FIT*`, `LIT*`, `AIT*`, etc.) and actuator states (`MV*`, `P*`, `UV*`) are ingested directly as raw engineering units without scaling, imputation, or feature selection.
2. **Deterministic & Idempotent Execution**: `ml_extension.data.pipeline` runs the entire ingestion, labeling, episode extraction, duplicate analysis, and splitting sequence in memory, saving the final canonical Parquet (`ciss_raw_canonical.parquet`) exactly once. Rerunning with identical configurations reproduces exact SHA-256 canonical and split hashes (`generate_split_hash`).
3. **Strict Audit Provenance**: Every row receives a stable, deterministic `sample_id` derived from `sha256(source_file_hash + original_row_index + timestamp_raw)`.
4. **Automated Verification**: The complete test suite (`tests/`) validates mutability strings (`controllable`, `spoofable`, `immutable`, `unknown`), per-session label validation, 5-category duplicate detection, 600s boundary analysis, multi-objective score evaluation, and candidate grouped-fold CV assignments.
