"""Exploratory data visualization and storytelling figures using Matplotlib & Seaborn."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Ensure Matplotlib uses a writable config directory inside sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns


PALETTE = {
    "navy": "#1D3557",
    "teal": "#2A9D8F",
    "amber": "#E9A825",
    "coral": "#E76F51",
    "slate": "#457B9D",
    "charcoal": "#262B31",
    "muted": "#6C757D",
    "bg": "#FAFBFD",
}

CATEGORY_PALETTE = ["#1D3557", "#2A9D8F", "#457B9D", "#E9A825", "#E76F51"]


def configure_style() -> None:
    """Apply clean editorial styling across all Matplotlib and Seaborn figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#DCE1E7",
            "axes.linewidth": 0.9,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelcolor": PALETTE["charcoal"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "grid.color": "#E9EDF2",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def plot_data_quality_audit(raw_df: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> Path:
    """Plot missing values by column and overall preprocessing actions."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15.2, 5.4),
        gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.56},
    )

    missing_series = raw_df.isna().sum()
    missing_series = missing_series[missing_series > 0].sort_values(ascending=True)

    sns.barplot(
        x=missing_series.values,
        y=missing_series.index,
        ax=axes[0],
        color=PALETTE["slate"],
        edgecolor="none",
    )
    axes[0].set_title("Missing Values Detected in Raw Dataset", pad=12, loc="left")
    axes[0].set_xlabel("Missing Record Count")
    axes[0].set_ylabel("")
    for idx, val in enumerate(missing_series.values):
        axes[0].text(val + 1.5, idx, f"{int(val)} ({val / len(raw_df) * 100:.1f}%)", va="center", fontsize=9, color=PALETTE["charcoal"])
    axes[0].set_xlim(0, missing_series.max() * 1.25)

    actions = pd.DataFrame(
        {
            "Issue": [
                "Exact Duplicates Dropped",
                "Order ID Conflicts Resolved",
                "Invalid Age Values Fixed",
                "Non-Positive Qty Removed",
                "Outliers Capped (IQR)",
            ],
            "Count": [
                summary["duplicates"]["exact_duplicates_removed"],
                summary["duplicates"]["order_id_conflicts_removed"],
                summary["missing_values"]["invalid_ages_corrected"],
                summary["missing_values"]["invalid_quantity_rows_removed"],
                summary["outliers"]["total_outlier_rows_flagged"],
            ],
        }
    ).sort_values("Count", ascending=True)

    bar_colors = [PALETTE["teal"], PALETTE["slate"], PALETTE["amber"], PALETTE["coral"], PALETTE["navy"]]
    axes[1].barh(actions["Issue"], actions["Count"], color=bar_colors)
    axes[1].set_title("Preprocessing Interventions Summary", pad=12, loc="left")
    axes[1].set_xlabel("Records Handled")
    for idx, val in enumerate(actions["Count"]):
        axes[1].text(val + 0.8, idx, str(int(val)), va="center", fontsize=9.5, fontweight="bold", color=PALETTE["charcoal"])
    axes[1].set_xlim(0, max(actions["Count"].max() * 1.22, 10))

    fig.suptitle(
        f"Data Quality Audit: {summary['raw_row_count']:,} Raw Rows -> {summary['cleaned_row_count']:,} Validated Rows",
        fontsize=14.5,
        fontweight="bold",
        color=PALETTE["charcoal"],
        y=1.03,
    )
    sns.despine(fig=fig)
    path = out_dir / "01_data_quality_audit.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_outlier_diagnostics(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, out_dir: Path) -> Path:
    """Compare unit_price and shipping_cost distributions before and after IQR outlier treatment."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    raw_price = pd.to_numeric(raw_df["unit_price"], errors="coerce").dropna()
    clean_price = cleaned_df["unit_price"]

    price_compare = pd.DataFrame(
        {
            "Unit Price ($)": pd.concat([raw_price, clean_price], ignore_index=True),
            "Stage": ["Raw (With Outliers)"] * len(raw_price) + ["Cleaned (IQR Capped)"] * len(clean_price),
        }
    )
    sns.boxplot(
        data=price_compare,
        x="Stage",
        y="Unit Price ($)",
        hue="Stage",
        palette=[PALETTE["coral"], PALETTE["teal"]],
        legend=False,
        ax=axes[0],
        width=0.45,
    )
    axes[0].set_title("Unit Price Outlier Compression (Before vs. After)", pad=12, loc="left")
    axes[0].set_xlabel("")

    raw_ship = pd.to_numeric(raw_df["shipping_cost"], errors="coerce").dropna()
    clean_ship = cleaned_df["shipping_cost"]
    ship_compare = pd.DataFrame(
        {
            "Shipping Cost ($)": pd.concat([raw_ship, clean_ship], ignore_index=True),
            "Stage": ["Raw (With Spikes)"] * len(raw_ship) + ["Cleaned (IQR Capped)"] * len(clean_ship),
        }
    )
    sns.violinplot(
        data=ship_compare,
        x="Stage",
        y="Shipping Cost ($)",
        hue="Stage",
        palette=[PALETTE["amber"], PALETTE["navy"]],
        legend=False,
        ax=axes[1],
        inner="quartile",
        cut=0,
    )
    axes[1].set_title("Shipping Cost Distribution Normalization", pad=12, loc="left")
    axes[1].set_xlabel("")

    fig.suptitle("Outlier Diagnostics & Distribution Stabilization", fontsize=14.5, fontweight="bold", y=1.03)
    sns.despine(fig=fig)
    path = out_dir / "02_outlier_diagnostics.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_revenue_trends(cleaned_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot monthly revenue, order volume, and 3-month rolling trend."""
    monthly = (
        cleaned_df.groupby("order_month", as_index=False)
        .agg(revenue=("order_total", "sum"), orders=("order_id", "count"))
        .sort_values("order_month")
    )
    monthly["rolling_rev"] = monthly["revenue"].rolling(3, min_periods=1).mean()

    fig, ax1 = plt.subplots(figsize=(13.2, 5.4))

    ax1.bar(monthly["order_month"], monthly["revenue"], color=PALETTE["slate"], alpha=0.35, width=0.55, label="Monthly Revenue")
    ax1.plot(monthly["order_month"], monthly["revenue"], color=PALETTE["navy"], marker="o", linewidth=2.2, label="Revenue ($)")
    ax1.plot(monthly["order_month"], monthly["rolling_rev"], color=PALETTE["coral"], linestyle="--", linewidth=2.0, label="3-Month Rolling Avg")

    ax1.set_title("Monthly Revenue Trajectory & Q4 Seasonal Uplift (2025)", pad=14, loc="left")
    ax1.set_ylabel("Revenue ($)")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax1.tick_params(axis="x", rotation=35)

    peak_idx = int(monthly["revenue"].idxmax())
    peak_row = monthly.loc[peak_idx]
    ax1.annotate(
        f"Peak: ${peak_row['revenue']:,.0f}\n({peak_row['order_month']})",
        xy=(peak_row["order_month"], peak_row["revenue"]),
        xytext=(-35, 16),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color=PALETTE["navy"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 1.1},
    )

    ax2 = ax1.twinx()
    ax2.plot(monthly["order_month"], monthly["orders"], color=PALETTE["teal"], marker="s", linewidth=1.6, alpha=0.85, label="Order Count")
    ax2.set_ylabel("Orders Placed", color=PALETTE["teal"])
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="#FFFFFF")

    sns.despine(fig=fig, right=False)
    path = out_dir / "03_revenue_trends.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_category_and_channel(cleaned_df: pd.DataFrame, out_dir: Path) -> Path:
    """Show category revenue/profit alongside sales channel basket dynamics."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    cat_summary = (
        cleaned_df.groupby("category", as_index=False)
        .agg(revenue=("order_total", "sum"), profit=("estimated_profit", "sum"))
        .sort_values("revenue", ascending=True)
    )

    y_pos = range(len(cat_summary))
    axes[0].barh(y_pos, cat_summary["revenue"], height=0.4, color=PALETTE["navy"], label="Revenue")
    axes[0].barh([y - 0.36 for y in y_pos], cat_summary["profit"], height=0.32, color=PALETTE["teal"], label="Est. Profit")
    axes[0].set_yticks([y - 0.18 for y in y_pos])
    axes[0].set_yticklabels(cat_summary["category"])
    axes[0].xaxis.set_major_locator(mtick.MaxNLocator(5))
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x / 1000:,.0f}k" if x >= 1000 else "$0"))
    axes[0].set_title("Revenue vs. Estimated Profit by Category", pad=12, loc="left")
    axes[0].legend(loc="lower right", frameon=True)

    channel_cat = (
        cleaned_df.groupby(["sales_channel", "category"], as_index=False)["order_total"]
        .mean()
        .rename(columns={"order_total": "avg_order_value"})
    )
    sns.barplot(
        data=channel_cat,
        x="sales_channel",
        y="avg_order_value",
        hue="category",
        palette=CATEGORY_PALETTE,
        ax=axes[1],
    )
    axes[1].set_title("Average Order Value by Channel & Category", pad=12, loc="left")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Avg Order Value ($)")
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    axes[1].legend(title="Category", fontsize=8.5, title_fontsize=9, frameon=True)

    fig.suptitle("Commercial Performance Breakdown", fontsize=14.5, fontweight="bold", y=1.03)
    sns.despine(fig=fig)
    path = out_dir / "04_category_performance.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_correlations_and_segments(cleaned_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot numeric correlation matrix and customer age-group spending behavior."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    numeric_cols = [
        "customer_age",
        "quantity",
        "unit_price",
        "discount_pct",
        "shipping_cost",
        "order_total",
        "estimated_profit",
        "satisfaction_score",
    ]
    corr = cleaned_df[numeric_cols].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=axes[0],
        annot_kws={"size": 8},
    )
    axes[0].set_title("Feature Correlation Matrix (Cleaned Dataset)", pad=12, loc="left")
    axes[0].tick_params(axis="x", rotation=35)

    age_order = ["18-25", "26-35", "36-45", "46-55", "56+"]
    sns.boxplot(
        data=cleaned_df,
        x="age_group",
        y="order_total",
        order=age_order,
        hue="age_group",
        palette="crest",
        legend=False,
        ax=axes[1],
        showfliers=False,
    )
    axes[1].set_title("Order Spend Distribution Across Customer Age Groups", pad=12, loc="left")
    axes[1].set_xlabel("Age Segment")
    axes[1].set_ylabel("Order Total ($)")
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))

    fig.suptitle("Customer Segments & Variable Relationships", fontsize=14.5, fontweight="bold", y=1.03)
    sns.despine(fig=fig)
    path = out_dir / "05_customer_segments_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_all_visuals(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Generate all exploratory and storytelling figures into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    return [
        plot_data_quality_audit(raw_df, summary, out_dir),
        plot_outlier_diagnostics(raw_df, cleaned_df, out_dir),
        plot_revenue_trends(cleaned_df, out_dir),
        plot_category_and_channel(cleaned_df, out_dir),
        plot_correlations_and_segments(cleaned_df, out_dir),
    ]
