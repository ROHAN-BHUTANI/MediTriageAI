# MediTriageAI — Test Split Row Count Reconciliation Report

> **Mode**: READ-ONLY FORENSIC RECONCILIATION  
> **Status**: **`[RESOLVED]`**  
> **Repository**: `MediTriageAI`  
> **Branch**: `training-pipeline`  
> **HEAD Commit**: `4e34a317a2c46b90470d963b8a21d6a3d930958f`  

---

## 1. Executive Summary & Resolution Verdict `[RESOLVED]`

The 1,161-row discrepancy between the raw test split (`1,021,508` rows) and the evaluation prediction artifacts (`1,020,347` rows) is **EXACTLY RESOLVED** by schema validation logic in `src/schema.py`.

During evaluation, `load_split_rows(dataset_path, "test")` invokes `validate_and_translate_schema(df)`. The schema translation layer evaluates supervision integrity and drops rows that lack valid labels for **BOTH** specialist routing (`department`) and severity triage (`triage_level`).

- **Raw Test Split Rows**: `1,021,508`
- **Rows Dropped by Schema Validation** (Missing both `department` & `triage_level` supervision): `1,161`
- **Evaluated Test Rows in Predictions Artifact**: `1,020,347`
- **Unresolved Gap**: **`0` rows (100% Mathematically Reconciled)**

---

## 2. Mathematical Reconciliation Table

| Quantity | Row Count | Evidence / Source | Status |
| :--- | :---: | :--- | :---: |
| **Raw Parquet Dataset Total** | `10,230,264` | `meditriage/data/processed/dataset.parquet` | `[VERIFIED]` |
| **Raw Test Split Rows** | `1,021,508` | `dataset.parquet` (`split == "test"`) | `[VERIFIED]` |
| **Schema Validation Dropped Test Rows** | `1,161` | `src/schema.py` (`valid_text & valid_label_mask`) | `[VERIFIED]` |
| — *Missing both `department` & `triage_level` labels* | `1,161` | `medical_meadow_medqa` (1,045), `kaggle_medical_triage` (116) | `[VERIFIED]` |
| **Evaluated Test Rows** | `1,020,347` | `scripts/evaluate.py` dataloader | `[VERIFIED]` |
| **`predictions.csv` Row Count** | `1,020,347` | `results/emergent_path_triage/predictions.csv` | `[VERIFIED]` |
| **`predictions.parquet` Row Count** | `1,020,347` | `results/emergent_path_triage/predictions.parquet` | `[VERIFIED]` |
| **`metrics.json` `n_test_rows`** | `1,020,347` | `results/emergent_path_triage/metrics.json` | `[VERIFIED]` |
| **Unresolved Accounting Gap** | **`0`** | $1,021,508 - 1,020,347 - 1,161 = 0$ | `[VERIFIED]` |

$$\text{raw\_test\_split } (1,021,508) = \text{prediction\_rows } (1,020,347) + \text{dropped\_unsupervised\_rows } (1,161)$$

---

## 3. Code Path & Filtering Mechanism Audit

- **Trigger File**: `src/schema.py` ([validate_and_translate_schema](file:///c:/Users/bhuta/Desktop/MediTriageAI_Data_Engine/src/schema.py#L14-L135))
- **Execution Flow**:
  1. `scripts/evaluate.py` or `scripts/run_experiment.py` calls `load_split_rows(dataset_path, "test")`.
  2. `load_split_rows` reads `dataset.parquet` and immediately calls `validate_and_translate_schema(df)`.
  3. `validate_and_translate_schema` evaluates valid specialist department labels (`SPECIALIST_CLASSES`) and valid severity triage labels (`SEVERITY_LABELS`).
  4. Rows with valid text but lacking supervision for both tasks (`valid_label_mask = valid_dept | valid_triage`) are filtered via line 119:
     ```python
     df = df[valid_text & valid_label_mask].copy()
     ```
  5. A warning is emitted:
     ```text
     UserWarning: Schema validation dropped 1161 rows lacking raw_text or missing both specialist and severity supervision.
     ```
  6. The filtered dataframe containing `1,020,347` valid rows is returned to `MediTriageDataset` and evaluated by the PyTorch `DataLoader`.

---

## 4. Source & Provenance Concentration Analysis

The missing `1,161` rows are concentrated in two specific datasets that include unlabeled context samples:
- `medical_meadow_medqa`: `1,045` rows missing both specialist and severity labels
- `kaggle_medical_triage`: `116` rows missing both specialist and severity labels
- Total: **`1,161` rows**

These rows are not dropped randomly; they are deterministic unlabeled records where neither specialist routing nor severity triage ground-truth supervision is present.

---

## 5. Verification of Read-Only Discipline

- **Model Weights**: Unaltered (`best_model.pt` SHA256: `03f27169...`, `checkpoint_latest.pt` SHA256: `7ce3dc8e...`).
- **Production Artifacts**: Unaltered (`predictions.csv`, `predictions.parquet`, `metrics.json`).
- **Dataset**: Unaltered (`dataset.parquet`).
- **Git Tree**: Clean.
