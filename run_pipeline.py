"""Single entry point to run the full data science pipeline."""

from __future__ import annotations

from pathlib import Path

from src.build_report import build_html_dashboard
from src.generate_raw_data import create_raw_dataset
from src.preprocess import run_preprocessing
from src.visualize import generate_all_visuals


def main() -> None:
    root = Path(__file__).resolve().parent
    raw_path = root / "data" / "raw" / "retail_orders_raw.csv"
    cleaned_path = root / "data" / "processed" / "retail_orders_cleaned.csv"
    summary_path = root / "data" / "processed" / "cleaning_summary.json"
    figures_dir = root / "reports" / "figures"
    dashboard_path = root / "reports" / "dashboard.html"

    if not raw_path.exists():
        print("[1/4] Generating raw retail dataset...")
        create_raw_dataset(raw_path)
    else:
        print(f"[1/4] Using existing raw dataset: {raw_path.name}")

    print("[2/4] Running preprocessing (standardization, duplicates, missing values, outliers)...")
    raw_df, cleaned_df, summary = run_preprocessing(raw_path, cleaned_path, summary_path)

    print("[3/4] Generating Matplotlib & Seaborn exploratory figures...")
    fig_paths = generate_all_visuals(raw_df, cleaned_df, summary, figures_dir)

    print("[4/4] Building interactive HTML visual dashboard...")
    report_path = build_html_dashboard(cleaned_df, summary, fig_paths, dashboard_path)

    print("\n--- Pipeline Complete ---")
    print(f"Raw rows:               {summary['raw_row_count']:,}")
    print(f"Cleaned rows:           {summary['cleaned_row_count']:,}")
    print(f"Duplicates removed:     {summary['duplicates']['total_duplicates_removed']}")
    print(f"Outlier rows capped:    {summary['outliers']['total_outlier_rows_flagged']}")
    print(f"Total Revenue:          ${summary['kpis']['total_revenue']:,.2f}")
    print(f"Dashboard saved to:     {report_path}")


if __name__ == "__main__":
    main()
