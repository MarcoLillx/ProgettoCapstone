# Milestone 1 — Data Splitting & Leakage-Safe Partitioning Report

## 1. Executive Summary & Design Rationale
In industrial control system (ICS) and physical process intrusion detection datasets such as CISS 2020, standard randomized row-level train/test splits ($\text{SCV}$ or $k$-fold) introduce severe data leakage. Because physical process dynamics exhibit strong temporal continuity, high sampling rates (1 Hz), and slow actuator thermal/hydraulic constants, adjacent observations share nearly identical state profiles. If an attack episode is randomly partitioned across training and evaluation splits, machine learning models memorize the specific attack trajectory rather than learning generalized anomalous behavior.

Furthermore, empirical inspection of the 13 `CISS2020_OL` sessions revealed that several sessions share continuous temporal boundaries (e.g., morning and afternoon sessions recorded sequentially on the same day) or exhibit duplicate observation vectors right at the session boundaries.

To enforce strict, leakage-safe evaluation semantics, Milestone 1 implements a multi-level grouping and optimization protocol:
1. **Session Boundary Analysis**: Evaluates temporal adjacency, timestamp overlap, and boundary vector equality across all 13 sessions after exact chronological ordering.
2. **Continuity Grouping**: Aggregates contiguous or overlapping sessions into indivisible **Continuity Groups (`CG_01` through `CG_08`)**.
3. **Candidate Strategy Generation & Optimization**: Evaluates and outputs candidate strategies including **Candidate A (`diversity_balanced_grouped_v2`)** and **Candidate B (`chronological_grouped_v1`)**.
4. **Grouped Cross-Validation Fold Construction**: Constructs candidate $k$-fold splits ($k \in \{3, 5\}$) entirely at the continuity-group level within the `development` partition, enforcing feasibility without creating empty folds.

---

## 2. Session Boundary Analysis & Continuity Groups
The 13 `CISS2020_OL` Excel sessions were analyzed chronologically with a 600-second boundary comparison window. Sessions with negative gaps (timestamp overlaps), gaps within the safety threshold ($\le 10\text{ s}$), or identical physical boundary vectors were merged into Continuity Groups:

| Continuity Group (`CG`) | Assigned Sessions (`source_session`) | Boundary Continuity Justification | Total Rows | Attack Rows | Attack Episodes | Distinct Attack IDs | Distinct Attack Names |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`CG_01`** | `Aug3AM`, `Aug3PM` | AM/PM contiguous boundary (`gap=1.0s`) | $33,595$ | $261$ | $261$ | $5$ | $6$ |
| **`CG_02`** | `Aug4AM`, `Aug4PM` | AM ends exactly as PM begins (`gap=1.0s`) | $33,594$ | $320$ | $319$ | $6$ | $6$ |
| **`CG_03`** | `Aug5AM`, `Aug5PM` | AM/PM contiguous boundary (`gap=1.0s`) | $33,596$ | $302$ | $302$ | $4$ | $5$ |
| **`CG_04`** | `Aug6AM`, `Aug6PM` | Overlapping timestamp ranges (`overlap=322.0s`) | $33,598$ | $412$ | $408$ | $5$ | $6$ |
| **`CG_05`** | `July27AM`, `July27PM` | AM/PM contiguous boundary (`gap=1.0s`) | $33,596$ | $190$ | $190$ | $4$ | $4$ |
| **`CG_06`** | `July28AM` | Independent single morning session | $16,799$ | $130$ | $130$ | $2$ | $4$ |
| **`CG_07`** | `July29PM` | Independent single afternoon session | $16,798$ | $223$ | $221$ | $2$ | $5$ |
| **`CG_08`** | `July30PM` | Independent single afternoon session | $22,049$ | $141$ | $141$ | $4$ | $4$ |

---

## 3. Multi-Objective Split Optimization (`diversity_balanced_grouped_v2`)
Candidate A (`diversity_balanced_grouped_v2`) evaluates all candidate continuity group assignments ($3^8 = 6,561$ combinations) against a strict multi-objective score ranking diversity across physical attack types, IDs, and episodes while penalizing target fraction deviation (`45% / 25% / 30%` midpoints):

### 3.1 Optimal Partition Assignment & Statistics
| Partition (`partition`) | Assigned Continuity Groups | Target Range / Midpoint | Actual Fraction | Total Rows | Attack Rows | Normal Rows | Attack Episodes | Distinct Attack IDs (`n_attack_ids`) | Distinct Attack Names (`n_attack_names`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`attack_validation`** | `CG_01`, `CG_07`, `CG_08` | $20\% - 30\%$ ($25\%$) | **$28.32\%$** | $63,337$ | $649$ | $62,688$ | $652$ | $34$ | $34$ |
| **`development`** | `CG_03`, `CG_05`, `CG_06` | $40\% - 50\%$ ($45\%$) | **$39.76\%$** | $88,910$ | $658$ | $88,252$ | $654$ | $18$ | $20$ |
| **`final_test`** | `CG_02`, `CG_04` | $25\% - 35\%$ ($30\%$) | **$31.92\%$** | $71,378$ | $672$ | $70,706$ | $674$ | $17$ | $9$ |
| **TOTAL** | `CG_01` — `CG_08` | $100\%$ | **$100.0\%$** | **$223,625$** | **$1,979$** | **$221,646$** | **$1,972$** | **N/A** | **N/A** |

---

## 4. Candidate Grouped Cross-Validation Folds
Within Candidate A (`diversity_balanced_grouped_v2`), the `development` partition contains 3 Continuity Groups (`CG_03`, `CG_05`, `CG_06`).
Strict feasibility verification ensures $k$-fold cross validation does not exceed the number of development groups ($k \le 3$), eliminating empty folds:

| Candidate CV Folds ($k$) | Continuity Group | Assigned Fold (`assigned_fold`) | Rows in Group | Attacks in Group | Episodes in Group |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$k=3$ (`3-Fold Grouped CV`)** | `CG_03` (`Aug5AM/PM`) | Fold 1 | $34,047$ | $439$ | $433$ |
| | `CG_05` (`July27AM/PM`) | Fold 2 | $33,608$ | $98$ | $99$ |
| | `CG_06` (`July28AM`) | Fold 3 | $21,255$ | $121$ | $122$ |

---

## 5. Audit Tracking & Split Verifiability
Every observation row in `ciss_raw_canonical.parquet` includes explicit partition and split metadata fields:
- `continuity_group`: (`CG_01` through `CG_08`)
- `partition`: (`development`, `attack_validation`, or `final_test`)
- `split_version`: `v1.0.0`
- `split_seed`: `42`
- `split_strategy`: `diversity_balanced_grouped_v2`
- `split_hash`: `b9ebfb1ef4a0b7b9162faab93350fd70edbca71b0b059409576eb72e2365ea31`
- `canonical_content_hash`: `4b26ea3e711885b0ac6d97b5f034c2b74c56334c264b572d4f2dadf70a6ca7cd`

### Verification Command
To independently verify the exact multi-objective split assignment and partition counts:
```powershell
.\.venv\Scripts\python.exe -c "import pandas as pd; df=pd.read_parquet('dataset/canonical/ciss_raw_canonical.parquet'); print(df.groupby(['partition', 'continuity_group'])['binary_label'].agg(['count', 'sum']))"
```
