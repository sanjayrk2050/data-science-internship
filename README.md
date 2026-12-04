# Retail Sales & Customer Analytics — Data Science Internship Project

An end-to-end data preprocessing, exploratory visualization, and visual storytelling project built with **Python, Pandas, NumPy, Matplotlib, and Seaborn**.

## Project Objectives

1. **Data Preprocessing & Quality Auditing**
   - Standardize inconsistent text casing, whitespace, and mixed date formats.
   - Identify and remove exact duplicate rows as well as conflicting duplicate `order_id` entries.
   - Handle missing values using domain-appropriate imputation (grouped category medians for numeric attributes, explicit `"Unknown"` / mode handling for categorical fields, and deterministic recalculation of derived totals).
   - Detect and treat impossible values and statistical outliers (IQR & Z-score diagnostics) while preserving an `is_outlier_capped` audit trail.

2. **Exploratory Visualization (`Matplotlib` & `Seaborn`)**
   - Generate publication-grade charts covering data quality before/after cleaning, outlier distributions, monthly revenue trends, category profitability, sales channel mix, and feature correlations.

3. **Storytelling Dashboard & Report**
   - Build a self-contained, interactive HTML executive dashboard (`reports/dashboard.html`) backed by cleaned metrics and embedded visuals, alongside a reproducible Jupyter notebook (`notebooks/eda_storytelling.ipynb`).

## Folder Structure

```text
internship/
├── data/
│   ├── raw/
│   │   └── retail_orders_raw.csv          # Raw messy dataset (missing values, duplicates, outliers)
│   └── processed/
│       ├── retail_orders_cleaned.csv      # Cleaned, validated dataset
│       └── cleaning_summary.json          # Automated audit log comparing raw vs. cleaned data
├── notebooks/
│   └── eda_storytelling.ipynb             # Step-by-step exploratory data analysis notebook
├── reports/
│   ├── figures/                           # Generated PNG charts (Matplotlib & Seaborn)
│   └── dashboard.html                     # Interactive visual dashboard & narrative report
├── src/
│   ├── __init__.py
│   ├── generate_raw_data.py               # Reproducible generator for the raw retail dataset
│   ├── preprocess.py                      # Cleaning pipeline (missing values, duplicates, outliers)
│   ├── visualize.py                       # Seaborn & Matplotlib visual generation
│   └── build_report.py                    # Interactive HTML dashboard & storytelling builder
├── tests/
│   └── test_preprocess.py                 # Unit tests for preprocessing guarantees
├── requirements.txt
└── run_pipeline.py                        # Single entry-point to execute the full workflow
```

## Quick Start

```bash
# 1. Activate the project virtual environment (or install requirements)
source .venv/bin/activate

# 2. Run the full pipeline (generate/check data -> clean -> plot -> build dashboard)
python3 run_pipeline.py

# 3. Run automated unit tests
python3 -m unittest discover -s tests -v
```

After running the pipeline, open `reports/dashboard.html` in any browser to explore the interactive visual report.
