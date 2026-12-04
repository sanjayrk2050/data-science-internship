"""Generate a self-contained, interactive HTML storytelling dashboard and report."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _encode_png(path: Path) -> str:
    raw = path.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"


def build_html_dashboard(
    cleaned_df: pd.DataFrame,
    summary: dict[str, Any],
    figure_paths: list[Path],
    output_html: Path,
) -> Path:
    """Compile KPIs, interactive aggregates, storytelling narrative, and Seaborn figures into HTML."""
    output_html.parent.mkdir(parents=True, exist_ok=True)

    # Compact interactive records payload for browser filtering by region, channel, and category
    interactive_agg = (
        cleaned_df.groupby(["order_month", "region", "sales_channel", "category"], as_index=False)
        .agg(
            revenue=("order_total", "sum"),
            profit=("estimated_profit", "sum"),
            orders=("order_id", "count"),
            units=("quantity", "sum"),
            avg_satisfaction=("satisfaction_score", "mean"),
        )
    )
    interactive_agg["revenue"] = interactive_agg["revenue"].round(2)
    interactive_agg["profit"] = interactive_agg["profit"].round(2)
    interactive_agg["avg_satisfaction"] = interactive_agg["avg_satisfaction"].round(2)

    top_category = (
        cleaned_df.groupby("category")["order_total"].sum().sort_values(ascending=False).index[0]
    )
    top_channel = (
        cleaned_df.groupby("sales_channel")["order_total"].sum().sort_values(ascending=False).index[0]
    )
    q4_share = (
        cleaned_df[cleaned_df["order_month"].isin(["2025-10", "2025-11", "2025-12"])]["order_total"].sum()
        / cleaned_df["order_total"].sum()
        * 100
    )

    encoded_figs = {p.name: _encode_png(p) for p in figure_paths}
    payload_json = json.dumps(
        {
            "records": interactive_agg.to_dict(orient="records"),
            "regions": sorted(cleaned_df["region"].unique().tolist()),
            "channels": sorted(cleaned_df["sales_channel"].unique().tolist()),
            "categories": sorted(cleaned_df["category"].unique().tolist()),
        }
    )

    missing_rows_html = "".join(
        f"<tr><td>{col}</td><td>{cnt}</td><td>Imputed / Resolved</td></tr>"
        for col, cnt in summary["missing_values"]["missing_before"].items()
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Retail Sales Analytics — Visual Storytelling Dashboard</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --card: #ffffff;
      --ink: #1e242b;
      --muted: #5d6775;
      --navy: #1d3557;
      --teal: #2a9d8f;
      --coral: #e76f51;
      --border: #dfe5ed;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.55;
    }}
    header {{
      background: linear-gradient(125deg, #1d3557, #2b4c7e);
      color: #ffffff;
      padding: 42px 24px 36px;
    }}
    .container {{
      max-width: 1220px;
      margin: 0 auto;
    }}
    header .eyebrow {{
      font-size: 12px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: #a8dadc;
      font-weight: 600;
    }}
    header h1 {{
      margin: 8px 0 10px;
      font-size: clamp(1.75rem, 3.2vw, 2.5rem);
      font-weight: 700;
    }}
    header p {{
      margin: 0;
      max-width: 760px;
      color: #e4edf5;
      font-size: 15px;
    }}
    main {{
      padding: 28px 24px 64px;
    }}
    .filter-bar {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      align-items: end;
      margin-bottom: 24px;
    }}
    .filter-group {{
      display: flex;
      flex-direction: column;
      gap: 6px;
      min-width: 180px;
      flex: 1;
    }}
    .filter-group label {{
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }}
    select, button {{
      padding: 9px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      font-size: 14px;
      background: #fff;
      color: var(--ink);
    }}
    button.reset-btn {{
      background: var(--navy);
      color: #fff;
      border-color: var(--navy);
      cursor: pointer;
      font-weight: 600;
      flex: 0 0 auto;
    }}
    button.reset-btn:hover {{ opacity: 0.92; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
      margin-bottom: 28px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      border-top: 3px solid var(--teal);
    }}
    .kpi-card.accent {{ border-top-color: var(--navy); }}
    .kpi-card.warn {{ border-top-color: var(--coral); }}
    .kpi-label {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      font-weight: 600;
    }}
    .kpi-value {{
      font-size: 28px;
      font-weight: 700;
      margin: 6px 0 4px;
      color: var(--ink);
    }}
    .kpi-sub {{
      font-size: 13px;
      color: var(--muted);
    }}
    .section-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 24px;
      margin-bottom: 24px;
    }}
    .section-card h2 {{
      margin: 0 0 8px;
      font-size: 20px;
      color: var(--navy);
    }}
    .section-card p.lead {{
      margin: 0 0 18px;
      color: var(--muted);
      font-size: 14.5px;
    }}
    .chart-img {{
      width: 100%;
      height: auto;
      border-radius: 8px;
      border: 1px solid var(--border);
      display: block;
    }}
    .story-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 16px;
      margin-top: 12px;
    }}
    .story-box {{
      background: #f9fbfd;
      border: 1px solid var(--border);
      border-left: 4px solid var(--teal);
      border-radius: 8px;
      padding: 16px;
    }}
    .story-box h3 {{
      margin: 0 0 6px;
      font-size: 15px;
      color: var(--navy);
    }}
    .story-box p {{
      margin: 0;
      font-size: 13.5px;
      color: var(--muted);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 12px;
      font-size: 14px;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }}
    th {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      background: #f9fbfd;
    }}
    .bar-track {{
      background: #edf1f7;
      border-radius: 999px;
      height: 10px;
      overflow: hidden;
      min-width: 110px;
    }}
    .bar-fill {{
      background: var(--teal);
      height: 100%;
      border-radius: 999px;
    }}
    footer {{
      text-align: center;
      color: var(--muted);
      font-size: 13px;
      padding-top: 12px;
    }}
  </style>
</head>
<body>
  <header>
    <div class="container">
      <div class="eyebrow">Data Science Internship · Visual Report &amp; Interactive Dashboard</div>
      <h1>Retail Sales Preprocessing, EDA &amp; Storytelling Report</h1>
      <p>
        End-to-end data quality audit, missing value imputation, outlier treatment, and revenue storytelling
        across {summary['cleaned_row_count']:,} validated transactions.
      </p>
    </div>
  </header>

  <main class="container">
    <!-- Interactive Filter Controls -->
    <section class="filter-bar" aria-label="Dashboard filters">
      <div class="filter-group">
        <label for="regionFilter">Region</label>
        <select id="regionFilter"><option value="ALL">All Regions</option></select>
      </div>
      <div class="filter-group">
        <label for="channelFilter">Sales Channel</label>
        <select id="channelFilter"><option value="ALL">All Channels</option></select>
      </div>
      <div class="filter-group">
        <label for="categoryFilter">Product Category</label>
        <select id="categoryFilter"><option value="ALL">All Categories</option></select>
      </div>
      <button type="button" class="reset-btn" id="resetFilters">Reset Filters</button>
    </section>

    <!-- Live KPI Cards -->
    <section class="kpi-grid">
      <div class="kpi-card accent">
        <div class="kpi-label">Filtered Revenue</div>
        <div class="kpi-value" id="kpiRevenue">$0</div>
        <div class="kpi-sub">Recalculated post-cleaning</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Estimated Profit</div>
        <div class="kpi-value" id="kpiProfit">$0</div>
        <div class="kpi-sub" id="kpiMargin">Margin: 0%</div>
      </div>
      <div class="kpi-card accent">
        <div class="kpi-label">Validated Orders</div>
        <div class="kpi-value" id="kpiOrders">0</div>
        <div class="kpi-sub" id="kpiAov">Avg Order Value: $0</div>
      </div>
      <div class="kpi-card warn">
        <div class="kpi-label">Avg Satisfaction</div>
        <div class="kpi-value" id="kpiSat">0.0 / 5</div>
        <div class="kpi-sub">Cleaned customer feedback</div>
      </div>
    </section>

    <!-- Dynamic Filtered Breakdown Table -->
    <section class="section-card">
      <h2>Interactive Category Breakdown</h2>
      <p class="lead">Updates dynamically with your Region, Sales Channel, and Category selections above.</p>
      <table>
        <thead>
          <tr>
            <th>Category</th>
            <th>Orders</th>
            <th>Units</th>
            <th>Revenue</th>
            <th>Est. Profit</th>
            <th>Share</th>
          </tr>
        </thead>
        <tbody id="categoryTableBody"></tbody>
      </table>
    </section>

    <!-- Storytelling Findings -->
    <section class="section-card">
      <h2>Key Analytical Findings &amp; Data Story</h2>
      <p class="lead">Insights uncovered after eliminating duplicates, imputing missing attributes, and capping extreme price and shipping outliers.</p>
      <div class="story-grid">
        <div class="story-box">
          <h3>1. Cleaning Prevented Revenue Distortion</h3>
          <p>
            Removing {summary['duplicates']['total_duplicates_removed']} duplicate records and capping {summary['outliers']['total_outlier_rows_flagged']} extreme unit-price and shipping spikes stabilized the average order value and prevented skewed category averages.
          </p>
        </div>
        <div class="story-box">
          <h3>2. Top Revenue Drivers</h3>
          <p>
            <strong>{top_category}</strong> leads total store revenue, while <strong>{top_channel}</strong> drives the largest share of transaction value with higher multi-unit baskets.
          </p>
        </div>
        <div class="story-box">
          <h3>3. Q4 Seasonal Concentration</h3>
          <p>
            October through December account for <strong>{q4_share:.1f}%</strong> of annual revenue, highlighting clear inventory and promotional planning windows.
          </p>
        </div>
      </div>
    </section>

    <!-- Visual Charts -->
    <section class="section-card">
      <h2>01 · Data Quality &amp; Preprocessing Audit</h2>
      <p class="lead">Missing fields identified across the raw dataset alongside exact deduplication, validation, and IQR outlier actions.</p>
      <img class="chart-img" src="{encoded_figs['01_data_quality_audit.png']}" alt="Data Quality Audit Chart" />
      <table>
        <thead><tr><th>Column</th><th>Missing Count (Raw)</th><th>Strategy Applied</th></tr></thead>
        <tbody>{missing_rows_html}</tbody>
      </table>
    </section>

    <section class="section-card">
      <h2>02 · Outlier Diagnostics (Before vs. After)</h2>
      <p class="lead">Comparison of unit price and shipping cost distributions before and after 1.5x IQR treatment.</p>
      <img class="chart-img" src="{encoded_figs['02_outlier_diagnostics.png']}" alt="Outlier Diagnostics Chart" />
    </section>

    <section class="section-card">
      <h2>03 · Monthly Revenue &amp; Order Trends</h2>
      <p class="lead">Monthly revenue trajectory overlaid with a 3-month rolling average and order volume.</p>
      <img class="chart-img" src="{encoded_figs['03_revenue_trends.png']}" alt="Monthly Revenue Trends Chart" />
    </section>

    <section class="section-card">
      <h2>04 · Category Profitability &amp; Channel Basket Size</h2>
      <p class="lead">Comparing gross revenue against estimated net profit and channel-level order values.</p>
      <img class="chart-img" src="{encoded_figs['04_category_performance.png']}" alt="Category Performance Chart" />
    </section>

    <section class="section-card">
      <h2>05 · Correlation Matrix &amp; Customer Age Segments</h2>
      <p class="lead">Relationship between pricing, discounts, shipping costs, profit, and customer spending by age bracket.</p>
      <img class="chart-img" src="{encoded_figs['05_customer_segments_heatmap.png']}" alt="Correlations and Age Segments Chart" />
    </section>

    <footer>
      Built with Python · Pandas · NumPy · Matplotlib · Seaborn
    </footer>
  </main>

  <script>
    const DATA = {payload_json};
    const regionSel = document.getElementById("regionFilter");
    const channelSel = document.getElementById("channelFilter");
    const categorySel = document.getElementById("categoryFilter");

    for (const r of DATA.regions) regionSel.add(new Option(r, r));
    for (const c of DATA.channels) channelSel.add(new Option(c, c));
    for (const cat of DATA.categories) categorySel.add(new Option(cat, cat));

    function fmtMoney(val) {{
      return "$" + Number(val).toLocaleString(undefined, {{ maximumFractionDigits: 0 }});
    }}

    function render() {{
      const rVal = regionSel.value;
      const chVal = channelSel.value;
      const catVal = categorySel.value;

      const filtered = DATA.records.filter(row =>
        (rVal === "ALL" || row.region === rVal) &&
        (chVal === "ALL" || row.sales_channel === chVal) &&
        (catVal === "ALL" || row.category === catVal)
      );

      let totalRev = 0, totalProf = 0, totalOrders = 0, weightedSat = 0;
      const byCat = {{}};

      for (const row of filtered) {{
        totalRev += row.revenue;
        totalProf += row.profit;
        totalOrders += row.orders;
        weightedSat += row.avg_satisfaction * row.orders;

        if (!byCat[row.category]) {{
          byCat[row.category] = {{ orders: 0, units: 0, revenue: 0, profit: 0 }};
        }}
        byCat[row.category].orders += row.orders;
        byCat[row.category].units += row.units;
        byCat[row.category].revenue += row.revenue;
        byCat[row.category].profit += row.profit;
      }}

      const margin = totalRev > 0 ? (totalProf / totalRev) * 100 : 0;
      const aov = totalOrders > 0 ? totalRev / totalOrders : 0;
      const avgSat = totalOrders > 0 ? weightedSat / totalOrders : 0;

      document.getElementById("kpiRevenue").textContent = fmtMoney(totalRev);
      document.getElementById("kpiProfit").textContent = fmtMoney(totalProf);
      document.getElementById("kpiMargin").textContent = "Net Margin: " + margin.toFixed(1) + "%";
      document.getElementById("kpiOrders").textContent = totalOrders.toLocaleString();
      document.getElementById("kpiAov").textContent = "Avg Order Value: " + fmtMoney(aov);
      document.getElementById("kpiSat").textContent = avgSat.toFixed(2) + " / 5";

      const sortedCats = Object.entries(byCat).sort((a, b) => b[1].revenue - a[1].revenue);
      const tbody = document.getElementById("categoryTableBody");
      tbody.innerHTML = sortedCats.map(([name, stats]) => {{
        const share = totalRev > 0 ? (stats.revenue / totalRev) * 100 : 0;
        return `
          <tr>
            <td><strong>${{name}}</strong></td>
            <td>${{stats.orders.toLocaleString()}}</td>
            <td>${{stats.units.toLocaleString()}}</td>
            <td>${{fmtMoney(stats.revenue)}}</td>
            <td>${{fmtMoney(stats.profit)}}</td>
            <td>
              <div style="display:flex;align-items:center;gap:8px;">
                <div class="bar-track"><div class="bar-fill" style="width:${{share.toFixed(1)}}%"></div></div>
                <span>${{share.toFixed(1)}}%</span>
              </div>
            </td>
          </tr>
        `;
      }}).join("") || '<tr><td colspan="6">No records match the selected filters.</td></tr>';
    }}

    [regionSel, channelSel, categorySel].forEach(el => el.addEventListener("change", render));
    document.getElementById("resetFilters").addEventListener("click", () => {{
      regionSel.value = "ALL";
      channelSel.value = "ALL";
      categorySel.value = "ALL";
      render();
    }});

    render();
  </script>
</body>
</html>
"""

    output_html.write_text(html, encoding="utf-8")
    return output_html
