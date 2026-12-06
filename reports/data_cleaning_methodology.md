# Methodology — Data Loading, Wrangling & Cleaning

## 1. Data Loading & Inspection
All 7 OULAD CSV files (`courses.csv`, `assessments.csv`, `vle.csv`, `studentInfo.csv`, `studentRegistration.csv`, `studentAssessment.csv`, `studentVle.csv`) were loaded and audited for structure, data types, missing values, duplicate rows, and memory usage.

- **Memory Optimization:** Explicit data types (`int32`, `int16`, and `category`) were applied when loading `studentVle.csv` (**10,655,280 rows**), reducing its memory footprint to **162.59 MB**.
- **Phase 0 Diagnostics:** Visualized missing value percentages across raw tables, duplicate vs. unique row counts in `studentVle`, memory usage per table, and boxplots for `sum_click` (log scale) and `date_registration`.

---

## 2. Data Wrangling & Cleaning
The following steps were applied to clean the 7 tables:

- **Fixed Data Types:**
  - Set `code_module`, `code_presentation`, and `activity_type` to `category`, and used compact integer types (`int32`, `int16`, `int8`) for IDs, dates, clicks, and flags.
- **Removed Duplicate Records:**
  - Removed **787,170 exact duplicate rows** from `studentVle`.
  - Removed exact duplicates from `assessments` and selected columns of `vle` (`id_site`, `code_module`, `code_presentation`, `activity_type`).
- **Handled Missing Values:**
  - `studentInfo.imd_band` (1,111 missing): imputed with `'Unknown'`.
  - `studentRegistration.date_unregistration` (22,566 missing): preserved via a new binary column `is_unregistered` (`1` = withdrawn, `0` = did not withdraw).
  - `studentRegistration.date_registration`: dropped rows with missing registration dates.
  - `studentAssessment.score` (173 missing): dropped rows with missing scores.
- **Removed Invalid Records:**
  - Filtered out records with `sum_click <= 0` in `studentVle`.
- **Outliers:**
  - Outliers in `sum_click` and `date_registration` were identified in Phase 0 boxplots and **retained** as valid student behavior (no rows deleted or clipped).

---

## 3. Relational Merging & Export
The cleaned tables were merged into three analytical datasets and exported to `Data/Processed/`:

- **`df_students.csv`**: Merged `studentInfo`, `studentRegistration`, and `courses` on `(code_module, code_presentation, id_student)` and `(code_module, code_presentation)`, with assertion checks confirming zero duplicate composite keys.
- **`df_assessments.csv`**: Merged `studentAssessment` and `assessments` on `id_assessment`.
- **`df_vle_daily.csv`**: Merged `studentVle` with `vle_clean` on `(code_module, code_presentation, id_site)` and aggregated `sum_click` by `(code_module, code_presentation, id_student, date, activity_type)`.