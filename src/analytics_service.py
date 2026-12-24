"""Reusable backend analytics, filtering, percentile & reporting service for Banking Segmentation."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd


def compute_weekly_trend_summary(daily_trends: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute real recent-window growth comparing last 2 complete 7-day windows."""
    if not daily_trends or len(daily_trends) < 14:
        return {
            "available": False,
            "period_label": "Observation window",
            "volume_growth_pct": 0.0,
            "customer_growth_pct": 0.0,
            "tx_growth_pct": 0.0,
            "avg_tx_growth_pct": 0.0,
        }

    df = pd.DataFrame(daily_trends).sort_values("TransactionDateStr").reset_index(drop=True)
    # Use the two most recent complete active weeks (ignore tiny sparse October tail if volume < 20% of median day)
    med_tx = float(df["Transactions"].median())
    dense_df = df[df["Transactions"] >= med_tx * 0.25].reset_index(drop=True)
    if len(dense_df) < 14:
        dense_df = df

    curr = dense_df.iloc[-7:]
    prev = dense_df.iloc[-14:-7]

    def _pct(new_v: float, old_v: float) -> float:
        return round((new_v - old_v) / old_v * 100.0, 1) if old_v > 0 else 0.0

    c_amt, p_amt = float(curr["Amount"].sum()), float(prev["Amount"].sum())
    c_tx, p_tx = int(curr["Transactions"].sum()), int(prev["Transactions"].sum())
    c_cust, p_cust = int(curr["Customers"].sum()), int(prev["Customers"].sum())
    c_avg, p_avg = c_amt / max(c_tx, 1), p_amt / max(p_tx, 1)

    return {
        "available": True,
        "period_label": f"{curr['TransactionDateStr'].iloc[0][5:]}–{curr['TransactionDateStr'].iloc[-1][5:]} vs prior 7d",
        "current_volume": round(c_amt, 2),
        "previous_volume": round(p_amt, 2),
        "volume_growth_pct": _pct(c_amt, p_amt),
        "current_tx": c_tx,
        "previous_tx": p_tx,
        "tx_growth_pct": _pct(c_tx, p_tx),
        "current_customers": c_cust,
        "previous_customers": p_cust,
        "customer_growth_pct": _pct(c_cust, p_cust),
        "current_avg_tx": round(c_avg, 2),
        "previous_avg_tx": round(p_avg, 2),
        "avg_tx_growth_pct": _pct(c_avg, p_avg),
        "dense_daily_df": dense_df,
    }


def filter_and_sort_customers(
    df: pd.DataFrame,
    search_query: str = "",
    segments: List[str] | None = None,
    location: str = "All locations",
    gender: str = "All",
    sort_by: str = "Account Balance (High → Low)",
) -> pd.DataFrame:
    """Filter and sort banking customers for the interactive Customer Explorer."""
    out = df

    if segments is not None:
        out = out[out["Segment"].isin(segments)]
    if location and location != "All locations":
        out = out[out["CustLocation"] == location]
    if gender and gender != "All":
        out = out[out["CustGender"] == gender]
    if search_query and search_query.strip():
        q = search_query.strip().lower()
        out = out[
            out["CustomerID"].astype(str).str.lower().str.contains(q, na=False)
            | out["CustLocation"].astype(str).str.lower().str.contains(q, na=False)
        ]

    sort_map: Dict[str, Tuple[str, bool]] = {
        "Account Balance (High → Low)": ("AccountBalance", False),
        "Total Spend (High → Low)": ("Monetary", False),
        "Total Spend (Low → High)": ("Monetary", True),
        "Transactions (High → Low)": ("Frequency", False),
        "Avg Transaction (High → Low)": ("AvgTransactionAmount", False),
        "Recency (Most recent)": ("Recency", True),
        "Recency (Longest inactive)": ("Recency", False),
    }
    col, asc = sort_map.get(sort_by, ("AccountBalance", False))
    if col in out.columns:
        out = out.sort_values(col, ascending=asc)
    return out


def compute_customer_percentiles(
    ref_df: pd.DataFrame,
    customer_row: pd.Series,
) -> Dict[str, float]:
    """Compute exact percentile standing (0–100, higher = stronger) for a customer."""
    return {
        "Recency": round(float((ref_df["Recency"] >= customer_row["Recency"]).mean() * 100), 1),
        "Frequency": round(float((ref_df["Frequency"] <= customer_row["Frequency"]).mean() * 100), 1),
        "Monetary": round(float((ref_df["Monetary"] <= customer_row["Monetary"]).mean() * 100), 1),
        "AvgTransactionAmount": round(float((ref_df["AvgTransactionAmount"] <= customer_row["AvgTransactionAmount"]).mean() * 100), 1),
        "AccountBalance": round(float((ref_df["AccountBalance"] <= customer_row["AccountBalance"]).mean() * 100), 1),
    }


def compute_segment_summary_table(
    profiles: Dict[str, Dict[str, Any]],
    seg_order: List[str],
    selected_segments: List[str] | None = None,
) -> pd.DataFrame:
    """Build an ordered segment comparison DataFrame from full-population segment profiles."""
    rows = []
    for seg_name in seg_order:
        if seg_name not in profiles:
            continue
        if selected_segments is not None and seg_name not in selected_segments:
            continue
        p = profiles[seg_name]
        rows.append(
            {
                "Segment": seg_name,
                "Customers": p["customers"],
                "CustomerShare": p["customer_share_pct"],
                "TotalVolume": p["total_revenue"],
                "VolumeShare": p["revenue_share_pct"],
                "TotalBalance": p["total_balance"],
                "BalanceShare": p["balance_share_pct"],
                "AvgSpendPerCustomer": p["revenue_per_customer"],
                "MedianRecency": p["recency_median"],
                "MeanFrequency": p["frequency_mean"],
                "MedianMonetary": p["monetary_median"],
                "MedianAvgTx": p["avg_tx_median"],
                "MedianBalance": p["balance_median"],
                "MedianAge": p.get("age_median"),
                "Strategy": p["strategy"],
                "Reasoning": p["reasoning"],
                "Color": p["color"],
            }
        )
    return pd.DataFrame(rows)


def derive_business_insights(
    eda: Dict[str, Any],
    profiles: Dict[str, Dict[str, Any]],
    trend_summary: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Generate strictly data-grounded banking insights."""
    insights: List[Dict[str, str]] = []

    top_vol_name = max(profiles.keys(), key=lambda s: profiles[s]["total_revenue"])
    tv = profiles[top_vol_name]
    insights.append(
        {
            "title": "Highest transaction volume segment",
            "metric": f"{tv['revenue_share_pct']:.1f}% of volume",
            "accent": "#7C5CFF",
            "body": (
                f"{top_vol_name} ({tv['customers']:,} accounts, {tv['customer_share_pct']:.1f}% of base) "
                f"drive ${tv['total_revenue']:,.0f} in spend and hold {tv['balance_share_pct']:.1f}% of total balances."
            ),
        }
    )

    top_bal_name = max(profiles.keys(), key=lambda s: profiles[s]["total_balance"])
    tb = profiles[top_bal_name]
    insights.append(
        {
            "title": "Deposit & wealth concentration",
            "metric": f"{eda['top_10_pct_balance_share']:.1f}% held by top 10%",
            "accent": "#10B981",
            "body": (
                f"{top_bal_name} hold ${tb['total_balance']:,.0f} ({tb['balance_share_pct']:.1f}% of all deposits) "
                f"with a median balance of ${tb['balance_median']:,.2f}."
            ),
        }
    )

    if trend_summary.get("available"):
        s = "+" if trend_summary["volume_growth_pct"] >= 0 else ""
        insights.append(
            {
                "title": f"Recent 7-day momentum ({trend_summary['period_label']})",
                "metric": f"{s}{trend_summary['volume_growth_pct']:.1f}% volume",
                "accent": "#38BDF8",
                "body": (
                    f"Transaction volume shifted from ${trend_summary['previous_volume']:,.0f} to "
                    f"${trend_summary['current_volume']:,.0f} ({trend_summary['tx_growth_pct']:+.1f}% transactions)."
                ),
            }
        )

    top_city = eda["location_stats"][0] if eda.get("location_stats") else None
    city_note = (
        f"{top_city['CustLocation']} leads with ${top_city['Amount']:,.0f} ({top_city['AmountSharePct']:.1f}% share). "
        if top_city
        else ""
    )
    insights.append(
        {
            "title": "Repeat banking engagement",
            "metric": f"{eda['repeat_customer_rate_pct']:.1f}% multi-tx users",
            "accent": "#F59E0B",
            "body": (
                f"{city_note}Only {eda['repeat_customer_rate_pct']:.1f}% of accounts transacted more than once "
                f"during this window — a major opportunity for recurring bill-pay & card habit campaigns."
            ),
        }
    )
    return insights


def compute_pareto_curve(df: pd.DataFrame, value_col: str = "Monetary", max_points: int = 180) -> pd.DataFrame:
    """Compute cumulative customer % vs cumulative value % for Pareto concentration chart."""
    sorted_vals = df[value_col].sort_values(ascending=False).reset_index(drop=True)
    cum_val_pct = sorted_vals.cumsum() / max(float(sorted_vals.sum()), 1e-9) * 100.0
    step = max(1, len(sorted_vals) // max_points)
    idxs = list(range(0, len(sorted_vals), step))
    if idxs[-1] != len(sorted_vals) - 1:
        idxs.append(len(sorted_vals) - 1)
    return pd.DataFrame(
        {
            "CustomerPct": [round((i + 1) / len(sorted_vals) * 100.0, 2) for i in idxs],
            "ValuePct": [round(float(cum_val_pct.iloc[i]), 2) for i in idxs],
        }
    )


def build_executive_report(
    cfg: Dict[str, Any],
    cleaning: Dict[str, Any],
    eda: Dict[str, Any],
    profiles: Dict[str, Dict[str, Any]],
    trend_summary: Dict[str, Any],
    seg_order: List[str],
) -> str:
    """Generate a downloadable Markdown executive report grounded in real banking metrics."""
    lines = [
        "# SegmentAI — Banking Customer Segmentation Report",
        "",
        f"- **Dataset:** `{cfg.get('dataset_source', 'bank_transactions.csv')}` ({cleaning['date_min']} to {cleaning['date_max']})",
        f"- **Cleaned Records:** {cleaning['clean_rows']:,} / {cleaning['raw_rows']:,} ({cleaning['retention_rate_pct']:.2f}% retained)",
        f"- **Customers:** {eda['total_customers']:,} | **Transactions:** {eda['total_transactions']:,}",
        f"- **Transaction Volume:** ${eda['total_amount']:,.2f} USD | **Total Account Balances:** ${eda['total_balance']:,.2f} USD (2016 rate: 1 USD = ₹67.2)",
        f"- **Avg Transaction:** ${eda['avg_tx_amount']:,.2f} | **Multi-Transaction Rate:** {eda['repeat_customer_rate_pct']:.1f}%",
        f"- **Model:** K-Means (`k={cfg['chosen_k']}`, features=`{', '.join(cfg['features'])}`, scaler=`{cfg.get('scaler_type', 'standard')}`)",
        f"- **Internal Validity:** Silhouette `{cfg['final_metrics']['silhouette']:.4f}` · Davies-Bouldin `{cfg['final_metrics']['davies_bouldin']:.4f}` · Calinski-Harabasz `{cfg['final_metrics']['calinski_harabasz']:,.2f}`",
        "",
        "## Segment Profiles",
        "",
        "| Segment | Customers | Share % | Volume ($) | Vol % | Balance Share % | Median Bal ($) | Median Spend ($) | Mean Freq |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in seg_order:
        if s not in profiles:
            continue
        p = profiles[s]
        lines.append(
            f"| {s} | {p['customers']:,} | {p['customer_share_pct']:.1f}% | "
            f"${p['total_revenue']:,.0f} | {p['revenue_share_pct']:.1f}% | {p['balance_share_pct']:.1f}% | "
            f"${p['balance_median']:,.2f} | ${p['monetary_median']:,.2f} | {p['frequency_mean']:.2f} |"
        )
    lines.append("")
    lines.append("## Strategic Playbook")
    for s in seg_order:
        if s not in profiles:
            continue
        p = profiles[s]
        lines.append(f"\n### {s}")
        lines.append(f"- **Strategy:** {p['strategy']}")
        lines.append(f"- **Empirical basis:** {p['reasoning']}")
        for action in p["actions"]:
            lines.append(f"- {action}")
    return "\n".join(lines) + "\n"
