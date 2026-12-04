"""Unit tests for the retail sales preprocessing pipeline."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess import (  # noqa: E402
    handle_missing_values,
    remove_duplicates,
    standardize_strings_and_dates,
    treat_outliers,
)


class TestPreprocessingPipeline(unittest.TestCase):
    def setUp(self):
        self.sample_df = pd.DataFrame(
            [
                {
                    "order_id": "ORD-1",
                    "order_date": "14/03/2025",
                    "customer_id": "CUST-10",
                    "customer_age": 30.0,
                    "region": "north ",
                    "sales_channel": "website",
                    "category": "  electronics ",
                    "quantity": 2,
                    "unit_price": 200.0,
                    "discount_pct": 10.0,
                    "shipping_cost": 8.0,
                    "order_total": 360.0,
                    "estimated_profit": 80.0,
                    "payment_method": "Credit Card",
                    "satisfaction_score": 4.5,
                },
                {
                    # Exact duplicate of ORD-1
                    "order_id": "ORD-1",
                    "order_date": "14/03/2025",
                    "customer_id": "CUST-10",
                    "customer_age": 30.0,
                    "region": "north ",
                    "sales_channel": "website",
                    "category": "  electronics ",
                    "quantity": 2,
                    "unit_price": 200.0,
                    "discount_pct": 10.0,
                    "shipping_cost": 8.0,
                    "order_total": 360.0,
                    "estimated_profit": 80.0,
                    "payment_method": "Credit Card",
                    "satisfaction_score": 4.5,
                },
                {
                    # Missing values + invalid age
                    "order_id": "ORD-2",
                    "order_date": "2025-04-02",
                    "customer_id": "CUST-11",
                    "customer_age": 145.0,
                    "region": "South",
                    "sales_channel": "Mobile App",
                    "category": "Apparel",
                    "quantity": 1,
                    "unit_price": np.nan,
                    "discount_pct": np.nan,
                    "shipping_cost": np.nan,
                    "order_total": 50.0,
                    "estimated_profit": 18.0,
                    "payment_method": np.nan,
                    "satisfaction_score": np.nan,
                },
                {
                    # Normal Apparel row to anchor median
                    "order_id": "ORD-3",
                    "order_date": "2025-04-05",
                    "customer_id": "CUST-12",
                    "customer_age": 27.0,
                    "region": "East",
                    "sales_channel": "Mobile App",
                    "category": "Apparel",
                    "quantity": 2,
                    "unit_price": 55.0,
                    "discount_pct": 10.0,
                    "shipping_cost": 9.0,
                    "order_total": 99.0,
                    "estimated_profit": 35.0,
                    "payment_method": "UPI",
                    "satisfaction_score": 4.2,
                },
                {
                    # Additional Apparel rows so IQR detects the price spike cleanly
                    "order_id": "ORD-4",
                    "order_date": "2025-04-06",
                    "customer_id": "CUST-13",
                    "customer_age": 31.0,
                    "region": "West",
                    "sales_channel": "Website",
                    "category": "Apparel",
                    "quantity": 1,
                    "unit_price": 60.0,
                    "discount_pct": 5.0,
                    "shipping_cost": 8.5,
                    "order_total": 57.0,
                    "estimated_profit": 20.0,
                    "payment_method": "Debit Card",
                    "satisfaction_score": 4.1,
                },
                {
                    # Extreme price outlier
                    "order_id": "ORD-5",
                    "order_date": "2025-04-08",
                    "customer_id": "CUST-14",
                    "customer_age": 34.0,
                    "region": "North",
                    "sales_channel": "Website",
                    "category": "Apparel",
                    "quantity": 1,
                    "unit_price": 2900.0,
                    "discount_pct": 0.0,
                    "shipping_cost": 9.5,
                    "order_total": 2900.0,
                    "estimated_profit": 500.0,
                    "payment_method": "Credit Card",
                    "satisfaction_score": 4.0,
                },
                {
                    # Invalid non-positive quantity should be dropped
                    "order_id": "ORD-6",
                    "order_date": "2025-04-09",
                    "customer_id": "CUST-15",
                    "customer_age": 40.0,
                    "region": "South",
                    "sales_channel": "Website",
                    "category": "Apparel",
                    "quantity": -1,
                    "unit_price": 45.0,
                    "discount_pct": 0.0,
                    "shipping_cost": 9.0,
                    "order_total": -45.0,
                    "estimated_profit": 0.0,
                    "payment_method": "Credit Card",
                    "satisfaction_score": 3.5,
                },
            ]
        )

    def test_full_cleaning_sequence(self):
        std = standardize_strings_and_dates(self.sample_df)
        self.assertEqual(std.loc[0, "category"], "Electronics")
        self.assertEqual(std.loc[0, "region"], "North")
        self.assertFalse(pd.isna(std.loc[0, "order_date"]))

        deduped, dup_audit = remove_duplicates(std)
        self.assertEqual(dup_audit["exact_duplicates_removed"], 1)
        self.assertEqual(len(deduped), 6)

        no_missing, miss_audit = handle_missing_values(deduped)
        self.assertEqual(miss_audit["invalid_ages_corrected"], 1)
        self.assertEqual(miss_audit["invalid_quantity_rows_removed"], 1)
        self.assertEqual(int(no_missing.isna().sum().sum()), 0)
        self.assertIn("Unknown", no_missing["payment_method"].values)

        final_df, outlier_audit = treat_outliers(no_missing)
        self.assertGreaterEqual(outlier_audit["total_outlier_rows_flagged"], 1)
        capped_row = final_df.loc[final_df["order_id"] == "ORD-5"].iloc[0]
        self.assertTrue(capped_row["is_outlier_capped"])
        self.assertLess(capped_row["unit_price"], 2900.0)


if __name__ == "__main__":
    unittest.main()
