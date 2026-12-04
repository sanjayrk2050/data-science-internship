"""Data preprocessing pipeline for retail orders: cleaning, deduplication, and outlier handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


CANONICAL_CATEGORIES = {
    "electronics": "Electronics",
    "home & living": "Home & Living",
    "apparel": "Apparel",
    "beauty & care": "Beauty & Care",
    "sports & outdoors": "Sports & Outdoors",
}


def standardize_strings_and_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize whitespace, text casing, and mixed date formats."""
    cleaned = df.copy()

    for col in ["order_id", "customer_id", "region", "sales_channel", "category", "payment_method"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].where(cleaned[col].isna(), cleaned[col].astype(str).str.strip())

    cleaned["region"] = cleaned["region"].str.title()
    cleaned["sales_channel"] = cleaned["sales_channel"].str.title()
    cleaned["category"] = (
        cleaned["category"]
        .str.lower()
        .map(CANONICAL_CATEGORIES)
        .fillna(cleaned["category"].str.title())
    )

    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="mixed", dayfirst=True, errors="coerce")
    return cleaned


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop exact row duplicates and resolve duplicate order_id records."""
    start_rows = len(df)
    deduped = df.drop_duplicates(keep="first").copy()
    exact_removed = start_rows - len(deduped)

    # For conflicting order_ids, keep the row with fewer missing values and latest date
    deduped["_non_null_score"] = deduped.notna().sum(axis=1)
    deduped = deduped.sort_values(["order_date", "_non_null_score"], ascending=[True, True])
    before_id_dedup = len(deduped)
    deduped = deduped.drop_duplicates(subset=["order_id"], keep="last").drop(columns=["_non_null_score"])
    id_conflicts_removed = before_id_dedup - len(deduped)

    return deduped.sort_values("order_date").reset_index(drop=True), {
        "exact_duplicates_removed": int(exact_removed),
        "order_id_conflicts_removed": int(id_conflicts_removed),
        "total_duplicates_removed": int(exact_removed + id_conflicts_removed),
    }


def handle_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Impute or resolve missing values using column-specific domain logic."""
    cleaned = df.copy()
    missing_before = {col: int(cnt) for col, cnt in cleaned.isna().sum().items() if cnt > 0}

    # Drop rows only if critical identifiers or dates cannot be recovered
    cleaned = cleaned.dropna(subset=["order_id", "order_date", "category"]).copy()

    # Replace impossible customer ages (<16 or >95) with NaN before median imputation
    invalid_age_mask = (cleaned["customer_age"] < 16) | (cleaned["customer_age"] > 95)
    invalid_age_count = int(invalid_age_mask.sum())
    cleaned.loc[invalid_age_mask, "customer_age"] = np.nan

    # Impute numeric columns with category-level medians (falling back to global median)
    for col in ["unit_price", "discount_pct", "shipping_cost"]:
        cat_medians = cleaned.groupby("category")[col].transform("median")
        cleaned[col] = cleaned[col].fillna(cat_medians).fillna(cleaned[col].median())

    channel_age_medians = cleaned.groupby("sales_channel")["customer_age"].transform("median")
    cleaned["customer_age"] = (
        cleaned["customer_age"].fillna(channel_age_medians).fillna(cleaned["customer_age"].median()).round().astype(int)
    )

    cleaned["satisfaction_score"] = (
        cleaned["satisfaction_score"]
        .fillna(cleaned.groupby("sales_channel")["satisfaction_score"].transform("median"))
        .fillna(cleaned["satisfaction_score"].median())
        .round(1)
    )

    # Explicit label for unknown payment method avoids distorting real payment share
    cleaned["payment_method"] = cleaned["payment_method"].fillna("Unknown")

    # Remove rows with impossible non-positive quantities (corrupted order records)
    invalid_qty_mask = cleaned["quantity"].isna() | (cleaned["quantity"] <= 0)
    invalid_qty_removed = int(invalid_qty_mask.sum())
    cleaned = cleaned.loc[~invalid_qty_mask].copy()
    cleaned["quantity"] = cleaned["quantity"].astype(int)

    missing_after = {col: int(cnt) for col, cnt in cleaned.isna().sum().items() if cnt > 0}

    return cleaned, {
        "missing_before": missing_before,
        "missing_after": missing_after,
        "invalid_ages_corrected": invalid_age_count,
        "invalid_quantity_rows_removed": invalid_qty_removed,
    }


def treat_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect and winsorize extreme IQR outliers while recording an audit flag."""
    cleaned = df.copy()
    cleaned["is_outlier_capped"] = False

    outlier_stats: dict[str, dict[str, Any]] = {}

    # Cap category-level unit_price upper outliers using 1.5 * IQR
    unit_price_outliers = 0
    for category, grp in cleaned.groupby("category"):
        q1 = grp["unit_price"].quantile(0.25)
        q3 = grp["unit_price"].quantile(0.75)
        iqr = q3 - q1
        upper_bound = round(float(q3 + 1.5 * iqr), 2)
        lower_bound = max(5.0, round(float(q1 - 1.5 * iqr), 2))

        mask = (cleaned["category"] == category) & (
            (cleaned["unit_price"] > upper_bound) | (cleaned["unit_price"] < lower_bound)
        )
        count = int(mask.sum())
        if count > 0:
            unit_price_outliers += count
            cleaned.loc[mask, "is_outlier_capped"] = True
            cleaned.loc[mask, "unit_price"] = np.clip(cleaned.loc[mask, "unit_price"], lower_bound, upper_bound)

    outlier_stats["unit_price"] = {"method": "Category IQR (1.5x)", "rows_capped": unit_price_outliers}

    # Cap global shipping_cost extreme upper-tail spikes via IQR
    ship_q1 = cleaned["shipping_cost"].quantile(0.25)
    ship_q3 = cleaned["shipping_cost"].quantile(0.75)
    ship_upper = round(float(ship_q3 + 1.5 * (ship_q3 - ship_q1)), 2)
    ship_mask = cleaned["shipping_cost"] > ship_upper
    ship_count = int(ship_mask.sum())
    if ship_count > 0:
        cleaned.loc[ship_mask, "is_outlier_capped"] = True
        cleaned.loc[ship_mask, "shipping_cost"] = ship_upper

    outlier_stats["shipping_cost"] = {
        "method": "Global IQR (1.5x)",
        "upper_bound": ship_upper,
        "rows_capped": ship_count,
    }

    # Recompute order_total and profit consistently after cleaning unit_price & shipping_cost
    cleaned["order_total"] = (
        cleaned["quantity"] * cleaned["unit_price"] * (1.0 - cleaned["discount_pct"] / 100.0)
    ).round(2)

    # Recalculate profit only where outlier capping or missing price adjusted order_total
    cleaned["estimated_profit"] = np.where(
        cleaned["is_outlier_capped"] | cleaned["estimated_profit"].isna(),
        (cleaned["order_total"] * 0.30 - cleaned["shipping_cost"] * 0.35).round(2),
        cleaned["estimated_profit"].round(2),
    )

    # Derive time & age segment columns for downstream storytelling
    cleaned["order_month"] = cleaned["order_date"].dt.to_period("M").astype(str)
    cleaned["age_group"] = pd.cut(
        cleaned["customer_age"],
        bins=[17, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"],
    ).astype(str)

    return cleaned, {
        "total_outlier_rows_flagged": int(cleaned["is_outlier_capped"].sum()),
        "details": outlier_stats,
    }


def run_preprocessing(raw_path: Path, cleaned_path: Path, summary_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Execute full preprocessing workflow and persist cleaned data and audit metrics."""
    raw_df = pd.read_csv(raw_path)

    # Preserve raw numeric snapshots for before-vs-after diagnostic plots
    raw_snapshot = raw_df.copy()

    step1 = standardize_strings_and_dates(raw_df)
    step2, dup_audit = remove_duplicates(step1)
    step3, missing_audit = handle_missing_values(step2)
    cleaned_df, outlier_audit = treat_outliers(step3)

    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(cleaned_path, index=False)

    summary = {
        "raw_row_count": int(len(raw_df)),
        "cleaned_row_count": int(len(cleaned_df)),
        "rows_removed_total": int(len(raw_df) - len(cleaned_df)),
        "duplicates": dup_audit,
        "missing_values": missing_audit,
        "outliers": outlier_audit,
        "kpis": {
            "total_revenue": round(float(cleaned_df["order_total"].sum()), 2),
            "total_profit": round(float(cleaned_df["estimated_profit"].sum()), 2),
            "avg_order_value": round(float(cleaned_df["order_total"].mean()), 2),
            "avg_satisfaction": round(float(cleaned_df["satisfaction_score"].mean()), 2),
            "total_units_sold": int(cleaned_df["quantity"].sum()),
        },
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return raw_snapshot, cleaned_df, summary
