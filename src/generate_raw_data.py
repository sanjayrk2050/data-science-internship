"""Generate a realistic, messy retail orders CSV for preprocessing and EDA."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


CATEGORIES = {
    "Electronics": {"price_mean": 215.0, "price_std": 85.0, "margin": 0.24},
    "Home & Living": {"price_mean": 92.0, "price_std": 34.0, "margin": 0.36},
    "Apparel": {"price_mean": 58.0, "price_std": 22.0, "margin": 0.44},
    "Beauty & Care": {"price_mean": 38.0, "price_std": 14.0, "margin": 0.52},
    "Sports & Outdoors": {"price_mean": 115.0, "price_std": 42.0, "margin": 0.33},
}

REGIONS = ["North", "South", "East", "West"]
CHANNELS = ["Website", "Mobile App", "Partner Marketplace"]
PAYMENT_METHODS = ["Credit Card", "Debit Card", "UPI", "Digital Wallet", "Bank Transfer"]


def create_raw_dataset(output_path: Path, n_base_rows: int = 1400, seed: int = 42) -> Path:
    """Create a synthetic raw dataset containing missing values, duplicates, and outliers."""
    rng = np.random.default_rng(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Seasonal month weights (Q4 holiday surge in Oct-Dec)
    month_weights = np.array([0.06, 0.06, 0.07, 0.07, 0.08, 0.08, 0.08, 0.08, 0.09, 0.10, 0.12, 0.11])
    month_weights = month_weights / month_weights.sum()

    rows = []
    category_names = list(CATEGORIES.keys())
    category_probs = [0.24, 0.21, 0.23, 0.17, 0.15]

    for i in range(1, n_base_rows + 1):
        order_id = f"ORD-2025-{10000 + i}"
        month = int(rng.choice(np.arange(1, 13), p=month_weights))
        day = int(rng.integers(1, 29))
        order_date = f"2025-{month:02d}-{day:02d}"

        category = str(rng.choice(category_names, p=category_probs))
        cat_cfg = CATEGORIES[category]

        channel = str(rng.choice(CHANNELS, p=[0.46, 0.39, 0.15]))
        region = str(rng.choice(REGIONS, p=[0.28, 0.24, 0.25, 0.23]))
        payment = str(rng.choice(PAYMENT_METHODS, p=[0.34, 0.20, 0.24, 0.14, 0.08]))

        # Mobile app slightly favors younger shoppers; Website favors slightly higher basket size
        age_shift = -4 if channel == "Mobile App" else 3
        customer_age = int(np.clip(rng.normal(35 + age_shift, 10), 18, 74))

        qty_base = 2 if channel == "Website" else 1
        quantity = int(np.clip(rng.poisson(qty_base) + 1, 1, 8))

        unit_price = round(float(np.clip(rng.normal(cat_cfg["price_mean"], cat_cfg["price_std"]), 12.0, 620.0)), 2)

        # Apparel and Beauty carry slightly higher promotional discounting
        disc_base = 12.0 if category in {"Apparel", "Beauty & Care"} else 6.0
        discount_pct = round(float(np.clip(rng.normal(disc_base, 6.0), 0.0, 35.0)), 1)

        gross = quantity * unit_price
        order_total = round(gross * (1.0 - discount_pct / 100.0), 2)

        # Free shipping threshold over $180 on Website
        if order_total >= 180 and channel == "Website":
            shipping_cost = 0.0
        else:
            shipping_cost = round(float(np.clip(rng.normal(9.5, 3.2), 3.5, 22.0)), 2)

        margin_rate = cat_cfg["margin"] - (discount_pct / 100.0) * 0.45
        estimated_profit = round(order_total * max(margin_rate, 0.05) - shipping_cost * 0.35, 2)
        satisfaction_score = round(float(np.clip(rng.normal(4.3 if shipping_cost < 12 else 3.8, 0.55), 1.0, 5.0)), 1)

        rows.append(
            {
                "order_id": order_id,
                "order_date": order_date,
                "customer_id": f"CUST-{int(rng.integers(1001, 1650))}",
                "customer_age": customer_age,
                "region": region,
                "sales_channel": channel,
                "category": category,
                "quantity": quantity,
                "unit_price": unit_price,
                "discount_pct": discount_pct,
                "shipping_cost": shipping_cost,
                "order_total": order_total,
                "estimated_profit": estimated_profit,
                "payment_method": payment,
                "satisfaction_score": satisfaction_score,
            }
        )

    df = pd.DataFrame(rows)

    # 1. Inject realistic formatting & date inconsistencies
    messy_cat_idx = rng.choice(df.index, size=90, replace=False)
    for idx in messy_cat_idx[:45]:
        df.at[idx, "category"] = f"  {df.at[idx, 'category'].lower()} "
    for idx in messy_cat_idx[45:]:
        df.at[idx, "region"] = f"{df.at[idx, 'region'].upper()} "

    slash_date_idx = rng.choice(df.index, size=65, replace=False)
    for idx in slash_date_idx:
        parts = str(df.at[idx, "order_date"]).split("-")
        df.at[idx, "order_date"] = f"{parts[2]}/{parts[1]}/{parts[0]}"

    # 2. Inject missing values across numeric & categorical columns
    for col, frac in [
        ("customer_age", 0.06),
        ("shipping_cost", 0.05),
        ("payment_method", 0.045),
        ("discount_pct", 0.04),
        ("satisfaction_score", 0.075),
        ("unit_price", 0.025),
    ]:
        missing_idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
        df.loc[missing_idx, col] = np.nan

    # 3. Inject impossible values & extreme statistical outliers
    neg_qty_idx = rng.choice(df.index, size=8, replace=False)
    df.loc[neg_qty_idx, "quantity"] = rng.choice([-2, -1, 0], size=8)

    bad_age_idx = rng.choice(df.index, size=10, replace=False)
    df.loc[bad_age_idx[:5], "customer_age"] = rng.integers(115, 160, size=5)
    df.loc[bad_age_idx[5:], "customer_age"] = rng.integers(3, 11, size=5)

    price_spike_idx = rng.choice(df.index, size=22, replace=False)
    for idx in price_spike_idx:
        df.at[idx, "unit_price"] = round(float(rng.uniform(1450.0, 4200.0)), 2)
        df.at[idx, "order_total"] = round(float(df.at[idx, "unit_price"]) * max(int(df.at[idx, "quantity"]), 1), 2)

    ship_spike_idx = rng.choice(df.index, size=16, replace=False)
    df.loc[ship_spike_idx, "shipping_cost"] = np.round(rng.uniform(95.0, 280.0, size=16), 2)

    # 4. Inject exact duplicates and conflicting order_id duplicates
    exact_dups = df.sample(n=34, random_state=seed)
    near_dups = df.sample(n=18, random_state=seed + 7).copy()
    near_dups["shipping_cost"] = near_dups["shipping_cost"].fillna(9.5) + 1.5
    near_dups["order_date"] = pd.to_datetime(near_dups["order_date"], format="mixed", dayfirst=True).dt.strftime("%Y-%m-%d")

    df_raw = pd.concat([df, exact_dups, near_dups], ignore_index=True)
    df_raw = df_raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    df_raw.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "data" / "raw" / "retail_orders_raw.csv"
    path = create_raw_dataset(target)
    print(f"Generated raw dataset at: {path}")
