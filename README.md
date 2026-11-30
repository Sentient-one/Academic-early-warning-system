# Academic Performance Early-Warning System & Study-Habit Correlator

A Python-based academic analytics project that cleans student performance records, examines the relationship between study habits and academic outcomes, identifies students below a configurable pass mark, and presents findings through static and interactive visual reports.

The project is organized as a modular Python application with separate ingestion, analysis, and visualization components, alongside a development notebook, unit tests, and a command-line pipeline runner (`run_pipeline.py`).

---

## Team Members & Contributions

| Role | Name & Program | Key Contributions |
| :--- | :--- | :--- |
| **Team Lead (Member 1)** | **Anand V** *(MTech AI)* | Dataset exploration & initial cleaning (`notebooks/development_cycle.ipynb`); **Q3** (`AcademicEarlyWarningSystem` class in `src/ingestion.py`); **Q4–Q6** (`create_study_habit_features`, `analyze_at_risk_students`, `perform_multiple_linear_regression`, and `compare_standardized_influence` in `src/analyzer.py`); end-to-end pipeline orchestration (`run_pipeline.py`). |
| **Member 2** | **Suhail Khan** *(MSc AI)* | **Q1** (`validate_record`, `read_and_audit_csv`) and **Q2** (`export_clean_student_data`, duplicate detection, `clean_student_analytics.csv`, `student_analytics_audit.log`) in `src/ingestion.py`; **Q8** (`analyze_attendance_study_pivot` in `src/analyzer.py`); unit tests (`tests/test_ingestion_q1.py`, `tests/test_ingestion_q2.py`, `tests/test_analyzer_q8.py`); Q1, Q2, and Q8 development evidence in `notebooks/development_cycle.ipynb`. |
| **Member 3** | **Aswini Dileep** *(MTech AI)* | **Q9** (`analyze_student_improvement` in `src/analyzer.py`); **Q10–Q12** (`plot_actual_vs_predicted`, `plot_correlation_heatmap`, `plot_attendance_vs_study_hours`, and `create_dashboard` in `src/visualizer.py`); generated static figures (`reports/figures/`) and the interactive dashboard (`reports/interactive_dashboard.html`). |

*(Note: **Q7** is omitted with instructor approval because the dataset does not include a `tutoring_sessions` column.)*

---

## 1. Project Overview

Student performance is influenced by several academic and behavioral factors recorded in the dataset, including:

- Weekly study hours (`Study_Hours_per_Week`)
- Attendance rate (`Attendance_Rate`)
- Previous examination scores (`Past_Exam_Scores`)
- Extracurricular activities (`Extracurricular_Activities`)
- Home internet access & parental education (`Internet_Access_at_Home`, `Parental_Education_Level`)
- Final examination score (`Final_Exam_Score`) and pass/fail status (`Pass_Fail`)

The system processes student records and uses these attributes to study performance patterns and flag students whose final examination score is below a selected pass mark.

The main goals are to:

1. Validate raw student records and reject invalid or duplicate entries.
2. Produce a clean dataset and a readable audit log.
3. Engineer features and analyze relationships between student habits and results.
4. Apply statistical analysis, including multiple linear regression and standardized influence comparison.
5. Identify performance cohorts, at-risk thresholds, and possible early-warning indicators.
6. Generate static visualizations and an interactive dashboard.

## 2. Technology Stack

| Technology | Purpose |
| :--- | :--- |
| Python | Main programming language |
| CSV / standard library | Reading, validating, and writing raw records |
| NumPy | Numerical calculations, masking, and vectorized least-squares analysis |
| Pandas | DataFrames, discretization (`pd.cut`), grouping, pivot tables, and reshaping (`pd.melt`) |
| Matplotlib | Static statistical plots |
| Seaborn | Correlation heatmap and joint distribution visualizations |
| Plotly | Interactive dashboard generation |
| Jupyter Notebook | Exploratory development and verification evidence |
| `unittest` | Automated unit testing for ingestion, validation, and pivot analysis |

Install all required dependencies from `requirements.txt`.

## 3. Project Structure

```text
Academic-early-warning-system/
│
├── README.md
├── requirements.txt
├── run_pipeline.py
│
├── data/
│   ├── raw/
│   │   └── student_performance_dataset.csv
│   │
│   └── processed/
│       ├── clean_student_analytics.csv
│       ├── student_analytics_cleaned.csv
│       ├── student_features.csv
│       └── student_analytics_audit.log
│
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── analyzer.py
│   └── visualizer.py
│
├── tests/
│   ├── test_ingestion_q1.py
│   ├── test_ingestion_q2.py
│   └── test_analyzer_q8.py
│
├── notebooks/
│   └── development_cycle.ipynb
│
└── reports/
    ├── figures/
    │   ├── actual_vs_predicted_scores.png
    │   ├── correlation_heatmap.png
    │   └── attendance_vs_study_hours.png
    │
    ├── interactive_dashboard.html
    ├── risk_analysis_summary.csv
    ├── regression_results.csv
    ├── feature_influence.csv
    └── failure_rate_pivot.csv
```

Generated artifacts such as `data/processed/student_analytics_audit.log` (gitignored), `data/processed/student_features.csv`, and the summary CSVs under `reports/` are produced when `run_pipeline.py` or `python -m src.ingestion` is executed.

## 4. Data Description

### Input dataset

The ingestion module uses this default input path:

```text
data/raw/student_performance_dataset.csv
```

The raw CSV contains 708 rows (500 unique student records plus 208 exact duplicate rows) across 10 columns:

| Column | Description |
| :--- | :--- |
| `Student_ID` | Unique student identifier |
| `Gender` | Student gender category recorded in the dataset |
| `Study_Hours_per_Week` | Weekly study hours |
| `Attendance_Rate` | Attendance percentage |
| `Past_Exam_Scores` | Previous examination score |
| `Parental_Education_Level` | Recorded parental education category |
| `Internet_Access_at_Home` | Home internet access indicator |
| `Extracurricular_Activities` | Extracurricular participation field |
| `Final_Exam_Score` | Final examination score |
| `Pass_Fail` | Recorded pass/fail label |

Column names must match the expected schema because the ingestion code checks for all required headers.

### Validation rules

`src/ingestion.py` enforces the following numeric ranges:

| Field | Accepted range |
| :--- | :--- |
| `Study_Hours_per_Week` | 0–60 |
| `Attendance_Rate` | 0–100 |
| `Past_Exam_Scores` | 0–100 |
| `Final_Exam_Score` | 0–100 |

It also checks that:

- `Student_ID` is present and not empty.
- Numeric values can be converted to numbers (`ValueError` handling).
- Numeric values are finite (`NaN` and infinite values are rejected).
- Each data row has the same number of fields as the CSV header.
- Blank or malformed rows are rejected.
- Duplicate `Student_ID` entries are rejected during the clean export.

**Duplicate handling:** The first valid occurrence of a `Student_ID` is retained. Subsequent occurrences are rejected and logged, whether they are exact duplicates or conflicting records.

## 5. System Architecture and Pipeline

The application separates the workflow into three main modules coordinated by `run_pipeline.py`:

```text
Raw student CSV (data/raw/student_performance_dataset.csv)
      |
      v
src/ingestion.py
  - Read raw CSV lines with open()
  - Validate columns, types, and bounds
  - Detect and log duplicate student IDs
  - Export clean CSV and audit log
  - Provide AcademicEarlyWarningSystem class
      |
      v
src/analyzer.py
  - Feature engineering (Q4)
  - At-risk identification & thresholds (Q5)
  - Multiple linear regression & standardized influence (Q6)
  - Attendance x Study-Hours 3x3 failure-rate pivot table (Q8)
  - Wide-to-long score improvement analysis (Q9)
      |
      v
src/visualizer.py
  - Actual vs. predicted scores plot (Q10)
  - Correlation heatmap & attendance/study jointplot (Q11)
  - Interactive Plotly dashboard (Q12)
      |
      v
Processed data (data/processed/) & Reports (reports/)
```

`run_pipeline.py` acts as the standalone entry point so the full workflow executes from the terminal without opening Jupyter.

## 6. Module Details

### `src/ingestion.py` — Data ingestion, validation, and early-warning class (Q1, Q2, Q3)

- **`validate_record(record)`** — strips surrounding whitespace, checks `Student_ID`, converts numeric fields, rejects non-finite values, and enforces the `[0, 60]` / `[0, 100]` numeric bounds.
- **`read_and_audit_csv(input_path, deduplicate=False)`** — reads the CSV line by line using `open()`, verifies headers and row lengths, catches `FileNotFoundError` / `ValueError` / `csv.Error`, and returns accepted/rejected record details and counts.
- **`export_clean_student_data(input_path, output_csv_path, audit_log_path)`** — runs validation with `deduplicate=True`, exports `data/processed/clean_student_analytics.csv`, and writes a timestamped audit log (`data/processed/student_analytics_audit.log`).
- **`AcademicEarlyWarningSystem`** — OOP interface (`load_from_csv()`, `predict_student_at_risk(pass_mark=50.0)`, `summary_report()`) for flagging students below a configurable pass mark.

### `src/analyzer.py` — Academic analysis (Q4, Q5, Q6, Q8, Q9)

- **`create_study_habit_features(data)`** (Q4) — computes `Study_Attendance_Product`, scales features via min-max normalization, and verifies vectorized NumPy calculations with `np.allclose`.
- **`analyze_at_risk_students(data, pass_mark=60.0)`** (Q5) — identifies at-risk vs. passing students, computes summary statistics, discovers feature thresholds where failure rates exceed 50%, and compares risk sets.
- **`perform_multiple_linear_regression(data)`** (Q6) — fits the OLS model via `numpy.linalg.lstsq`:

```text
Final_Score = b0
            + b1 * Study_Hours_per_Week
            + b2 * Attendance_Rate
            + b3 * Past_Exam_Scores
```

- **`compare_standardized_influence(data)`** (Q6) — standardizes predictors and target (z-scores) to compare relative feature influence.
- **`analyze_attendance_study_pivot(data, study_low_max=20.0, study_med_max=30.0, pass_mark=None)`** (Q8) — discretizes `Attendance_Rate` (`< 75%`, `75%–85%`, `> 85%`) and `Study_Hours_per_Week` (`< 20`, `20–30`, `> 30`) via `pd.cut()`, aggregates via `.groupby().agg()`, and builds a 3×3 failure-rate pivot table with margins (`NaN` for empty groups).
- **`analyze_student_improvement(data)`** (Q9) — computes `Score_Improvement` (`Final_Exam_Score - Past_Exam_Scores`), reshapes academic attributes with `pd.melt()`, summarizes metrics, and returns the top 5 improved students.

### `src/visualizer.py` — Visualization and dashboard (Q10, Q11, Q12)

- **`plot_actual_vs_predicted(actual_scores, predicted_scores)`** (Q10) — saves `reports/figures/actual_vs_predicted_scores.png` with an ideal prediction line and failure threshold (`y = 50`).
- **`plot_correlation_heatmap(df)`** (Q11) — saves `reports/figures/correlation_heatmap.png`.
- **`plot_attendance_vs_study_hours(df)`** (Q11) — saves `reports/figures/attendance_vs_study_hours.png` grouped by `Pass_Fail`.
- **`create_dashboard(df)`** (Q12) — builds an interactive Plotly scatter dashboard with `All` / `Male` / `Female` cohort filters, a `Grade Cutoff` slider, and hover details, saved to `reports/interactive_dashboard.html`.

### `run_pipeline.py` — Main execution script

Coordinates `load_data()`, `process_features()`, `run_analysis()`, `generate_visualizations()`, and `generate_dashboard()`, exporting processed datasets, summary CSVs, static plots, and the interactive HTML dashboard.

## 7. Installation and Environment Setup

### Requirements

- Python 3.11 or later
- `pip`
- Git

### Clone the repository

```bash
git clone https://github.com/Sentient-one/Academic-early-warning-system.git
cd Academic-early-warning-system
```

### Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 8. Running the Project

Run commands from the project root directory.

### Run the complete pipeline

```bash
python run_pipeline.py
```

Workflow steps executed:

1. Read `data/raw/student_performance_dataset.csv`.
2. Validate records, remove duplicate IDs, and export `clean_student_analytics.csv` and `student_analytics_audit.log`.
3. Engineer study-habit features and save `data/processed/student_features.csv`.
4. Run Q5 risk analysis, Q6 linear regression & standardized influence, and Q8 pivot analysis, saving summary CSVs under `reports/`.
5. Generate static figures in `reports/figures/` and the interactive dashboard at `reports/interactive_dashboard.html`.

### Run data ingestion separately

```bash
python -m src.ingestion
```

### Run unit tests

```bash
python -m unittest discover -s tests -v
```

### Open the interactive dashboard

Open `reports/interactive_dashboard.html` in any modern web browser.

### Run the development notebook

```bash
jupyter notebook notebooks/development_cycle.ipynb
```

## 9. Expected Output Files

| Output | Purpose |
| :--- | :--- |
| `data/processed/clean_student_analytics.csv` | Validated, deduplicated records (500 rows) retained for analysis |
| `data/processed/student_features.csv` | Feature-engineered dataset produced by `run_pipeline.py` |
| `data/processed/student_analytics_audit.log` | Timestamped summary of accepted, invalid, and duplicate records |
| `reports/risk_analysis_summary.csv` | Exported Q5 risk metrics |
| `reports/regression_results.csv` | Exported Q6 OLS regression coefficients and $R^2$ |
| `reports/feature_influence.csv` | Exported Q6 standardized feature influence scores |
| `reports/failure_rate_pivot.csv` | Exported Q8 3×3 failure-rate pivot table with margins |
| `reports/figures/` | Static PNG plots (`actual_vs_predicted_scores.png`, `correlation_heatmap.png`, `attendance_vs_study_hours.png`) |
| `reports/interactive_dashboard.html` | Interactive dashboard generated by Plotly |

## 10. Analytical Topics Covered

| Question | Topic | Status & Implementation |
| :--- | :--- | :--- |
| Q1 | File I/O and exceptions | Implemented in `src/ingestion.py` (`validate_record`, `read_and_audit_csv`) |
| Q2 | Data curation | Implemented in `src/ingestion.py` (`export_clean_student_data`) |
| Q3 | Object-oriented programming | Implemented in `src/ingestion.py` (`AcademicEarlyWarningSystem`) |
| Q4 | NumPy arrays | Implemented in `src/analyzer.py` (`create_study_habit_features`) |
| Q5 | NumPy masking | Implemented in `src/analyzer.py` (`analyze_at_risk_students`) |
| Q6 | NumPy regression | Implemented in `src/analyzer.py` (`perform_multiple_linear_regression`, `compare_standardized_influence`) |
| Q7 | Pandas Series and grouping | Omitted with instructor approval (`tutoring_sessions` column absent) |
| Q8 | Pandas groupby and pivot tables | Implemented in `src/analyzer.py` (`analyze_attendance_study_pivot`) |
| Q9 | Pandas reshaping | Implemented in `src/analyzer.py` (`analyze_student_improvement`) |
| Q10 | Matplotlib | Implemented in `src/visualizer.py` (`plot_actual_vs_predicted`) |
| Q11 | Seaborn | Implemented in `src/visualizer.py` (`plot_correlation_heatmap`, `plot_attendance_vs_study_hours`) |
| Q12 | Plotly | Implemented in `src/visualizer.py` (`create_dashboard`) |

## 11. Troubleshooting

### `ModuleNotFoundError: No module named 'src'`

Run commands from the project root directory containing `run_pipeline.py` and `src/`, and confirm `src/__init__.py` exists.

```bash
cd Academic-early-warning-system
python run_pipeline.py
```

### `ImportError: cannot import name ...`

Verify that the referenced symbol exists in the module:

```bash
python -c "from src.ingestion import export_clean_student_data; print('Import successful')"
```

### Input CSV file not found

Confirm that the raw dataset exists at `data/raw/student_performance_dataset.csv` and run commands from the project root.

### Missing or invalid CSV columns

Ensure the CSV header contains all ten expected column names listed in Section 4 (exact spelling and underscores).

### Dependency installation errors

Confirm the active Python interpreter and install packages into that same environment:

```bash
python --version
python -m pip --version
python -m pip install -r requirements.txt
```

## 12. Development and Version Control

Team development uses separate feature branches for ingestion, analysis, and visualization work, with pull requests reviewed before merging into `main`:

```bash
git checkout -b feature/ingestion
git add src/ingestion.py
git commit -m "Implement student data validation"
git push -u origin feature/ingestion
```

Do not commit virtual environments, credentials, or runtime `.log` files (`.gitignore` excludes `*.log` and `data/processed/student_analytics_audit.log`).

## 13. Limitations and Responsible Use

- Results depend on the quality and representativeness of the supplied student dataset.
- A regression model describes associations in historical data; it does not prove causation.
- An at-risk flag is an early-warning indicator, not a definitive academic judgment.
- Staff should review underlying student records and context before taking action.
- Pass marks differ by component context (`AcademicEarlyWarningSystem.predict_student_at_risk` defaults to `50.0`, while `run_pipeline.py` and `analyze_at_risk_students` default to `60.0`, matching the dataset's `Pass_Fail` boundary).

## 14. Dataset Source

Student Performance Prediction Dataset on Kaggle:

https://www.kaggle.com/datasets/amrmaree/student-performance-prediction

## 15. Project Information

- **Project:** Academic Performance Early-Warning System & Study-Habit Correlator
- **Institution:** Digital University Kerala
- **Course:** M4010104 / M4020104 — Programming in Python
- **Instructor:** Dr. Sunil TT

---

*Update this README whenever the project structure, execution commands, dependencies, or generated outputs change.*
