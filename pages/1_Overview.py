"""Overview Dashboard — Executive banking KPIs, sparklines, daily volume trends & segment snapshot."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics_service import (
    build_executive_report,
    compute_segment_summary_table,
    compute_weekly_trend_summary,
)
from src.data_loader import (
    load_cleaning_summary,
    load_eda_summary,
    load_model_bundle,
    load_scatter_sample,
    load_segment_profiles,
)
from src.ui_theme import (
    PALETTE,
    SEGMENT_COLORS,
    format_usd_compact,
    ordered_segments,
    render_kpi_strip,
    render_section,
    render_topbar,
    style_plotly,
)

eda = load_eda_summary()
cleaning = load_cleaning_summary()["audit"]
sample_df = load_scatter_sample()
profiles = load_segment_profiles()
_, _, cfg = load_model_bundle()

seg_order = ordered_segments(list(profiles.keys()))
weekly = compute_weekly_trend_summary(eda["daily_trends"])

render_topbar(
    "Overview Dashboard",
    f"Executive view of banking transaction volume, deposit balances, demographics, and "
    f"customer segmentation across {eda['total_customers']:,} accounts and {eda['total_locations']:,} cities.",
    badges=[
        {"text": f"Model: K-Means (k={cfg['chosen_k']})", "accent": True},
        {"text": "Currency: USD ($ · 2016 rate ₹67.2)"},
        {"text": f"Silhouette {cfg['final_metrics']['silhouette']:.3f}"},
    ],
)

f1, f2, f3 = st.columns([3.0, 0.78, 0.78], gap="small")
with f1:
    selected_segs = st.multiselect("Filter segments", options=seg_order, default=seg_order, key="ov_segs")
with f2:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    report_md = build_executive_report(cfg, cleaning, eda, profiles, weekly, seg_order)
    st.download_button(
        "Export report (.md)",
        data=report_md.encode("utf-8"),
        file_name="segmentai_banking_report.md",
        mime="text/markdown",
        width="stretch",
    )
with f3:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    seg_csv = compute_segment_summary_table(profiles, seg_order, selected_segs)
    st.download_button(
        "Export summary CSV",
        data=seg_csv.to_csv(index=False).encode("utf-8"),
        file_name="banking_segment_summary.csv",
        mime="text/csv",
        width="stretch",
    )

# Real daily sparklines (last 21 active days)
dense_daily = weekly.get("dense_daily_df", pd.DataFrame(eda["daily_trends"]))
spark_tail = dense_daily.tail(21)
vol_spark = spark_tail["Amount"].astype(float).tolist() if not spark_tail.empty else []
tx_spark = spark_tail["Transactions"].astype(float).tolist() if not spark_tail.empty else []
cust_spark = spark_tail["Customers"].astype(float).tolist() if not spark_tail.empty else []
avg_spark = spark_tail["AvgTxAmount"].astype(float).tolist() if not spark_tail.empty else []

disp_cust = int(seg_csv["Customers"].sum()) if not seg_csv.empty else eda["total_customers"]
disp_vol = float(seg_csv["TotalVolume"].sum()) if not seg_csv.empty else eda["total_amount"]
disp_bal = float(seg_csv["TotalBalance"].sum()) if not seg_csv.empty else eda["total_balance"]

render_kpi_strip(
    [
        {
            "label": "Total Customers",
            "value": f"{disp_cust:,}",
            "icon": "users",
            "icon_bg": "linear-gradient(135deg, #7C5CFF 0%, #6366F1 100%)",
            "trend": f"{weekly['customer_growth_pct']:+.1f}% 7d" if weekly["available"] else None,
            "trend_dir": "up" if weekly.get("customer_growth_pct", 0) >= 0 else "down",
            "note": f"{eda['repeat_customer_rate_pct']:.1f}% multi-transaction accounts",
            "sparkline": cust_spark,
            "spark_color": "#7C5CFF",
        },
        {
            "label": "Transaction Volume",
            "value": format_usd_compact(disp_vol),
            "icon": "revenue",
            "icon_bg": "linear-gradient(135deg, #3B82F6 0%, #38BDF8 100%)",
            "trend": f"{weekly['volume_growth_pct']:+.1f}% 7d" if weekly["available"] else None,
            "trend_dir": "up" if weekly.get("volume_growth_pct", 0) >= 0 else "down",
            "note": f"${disp_vol / max(disp_cust,1):,.2f} avg per customer",
            "sparkline": vol_spark,
            "spark_color": "#38BDF8",
        },
        {
            "label": "Total Balances",
            "value": format_usd_compact(disp_bal),
            "icon": "shield",
            "icon_bg": "linear-gradient(135deg, #10B981 0%, #059669 100%)",
            "trend": f"Top 10%: {eda['top_10_pct_balance_share']:.0f}%",
            "trend_dir": "neutral",
            "note": f"Median ${eda['median_balance_per_customer']:,.2f} / account",
            "sparkline": [b for b in sorted([float(p["balance_median"]) for p in profiles.values()])],
            "spark_color": "#10B981",
        },
        {
            "label": "Avg Transaction",
            "value": f"${eda['avg_tx_amount']:,.2f}",
            "icon": "chart",
            "icon_bg": "linear-gradient(135deg, #F59E0B 0%, #EA580C 100%)",
            "trend": f"{weekly['avg_tx_growth_pct']:+.1f}% 7d" if weekly["available"] else None,
            "trend_dir": "up" if weekly.get("avg_tx_growth_pct", 0) >= 0 else "down",
            "note": f"{eda['total_transactions']:,} total transactions",
            "sparkline": avg_spark,
            "spark_color": "#F59E0B",
        },
        {
            "label": "Customer Segments",
            "value": f"{len(seg_csv)}",
            "icon": "layers",
            "icon_bg": "linear-gradient(135deg, #EC4899 0%, #7C5CFF 100%)",
            "trend": f"Sil {cfg['final_metrics']['silhouette']:.3f}",
            "trend_dir": "neutral",
            "note": f"Median age: {eda.get('median_customer_age', '—')} yrs",
            "sparkline": tx_spark,
            "spark_color": "#EC4899",
        },
    ]
)

# Row 1 Charts: Daily Transaction Volume + Customer Distribution Donut
daily_df = pd.DataFrame(eda["daily_trends"])
c_left, c_right = st.columns([1.45, 1], gap="large")

with c_left:
    m_pick = st.radio(
        "Daily metric",
        ["Volume ($)", "Transactions", "Active Customers"],
        horizontal=True,
        label_visibility="collapsed",
        key="ov_daily_metric",
    )
    m_map = {
        "Volume ($)": ("Amount", "$%{y:,.0f}"),
        "Transactions": ("Transactions", "%{y:,}"),
        "Active Customers": ("Customers", "%{y:,}"),
    }
    m_col, m_fmt = m_map[m_pick]
    fig_d = go.Figure(
        go.Scatter(
            x=daily_df["TransactionDateStr"],
            y=daily_df[m_col],
            mode="lines+markers",
            line=dict(color=PALETTE["primary"], width=2.6),
            marker=dict(size=4.5, color=PALETTE["secondary"]),
            fill="tozeroy",
            fillcolor="rgba(124, 92, 255, 0.14)",
            hovertemplate=f"<b>%{{x}}</b><br>{m_pick}: {m_fmt}<extra></extra>",
        )
    )
    fig_d.update_xaxes(title="Transaction Date")
    fig_d.update_yaxes(title=m_pick)
    style_plotly(fig_d, height=350, title=f"Daily {m_pick.lower()} trajectory ({cleaning['date_min']} → {cleaning['date_max']})")
    st.plotly_chart(fig_d, width="stretch")

with c_right:
    st.markdown("<div style='height:38px'></div>", unsafe_allow_html=True)
    fig_donut = px.pie(
        seg_csv,
        names="Segment",
        values="Customers",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        hole=0.62,
    )
    fig_donut.update_traces(
        textposition="inside",
        textinfo="percent",
        textfont=dict(color="#F8FAFC", size=11.5),
        marker=dict(line=dict(color="#070B14", width=2)),
        domain=dict(y=[0.12, 0.96]),
        hovertemplate="<b>%{label}</b><br>Customers: %{value:,} (%{percent})<extra></extra>",
    )
    fig_donut.add_annotation(
        text=f"<b>{disp_cust:,}</b><br><span style='font-size:11px;color:#94A3B8'>Customers</span>",
        y=0.54,
        showarrow=False,
        font=dict(size=15, color="#F8FAFC", family="Plus Jakarta Sans"),
    )
    style_plotly(fig_donut, height=375, title="Customer Distribution by Segment")
    st.plotly_chart(fig_donut, width="stretch")

# Row 2 Charts: Volume & Balance Share + Top Cities
c_seg, c_loc = st.columns([1.1, 1], gap="large")
with c_seg:
    s_sorted = seg_csv.sort_values("TotalVolume", ascending=True)
    fig_v = px.bar(
        s_sorted,
        x="TotalVolume",
        y="Segment",
        orientation="h",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        text=s_sorted["VolumeShare"].apply(lambda v: f"{v:.1f}%"),
        custom_data=["Customers", "BalanceShare"],
    )
    fig_v.update_layout(showlegend=False)
    fig_v.update_traces(
        textposition="outside",
        textfont=dict(color="#E2E8F0"),
        hovertemplate="<b>%{y}</b><br>Volume: $%{x:,.0f}<br>Customers: %{customdata[0]:,} · Balance share: %{customdata[1]:.1f}%<extra></extra>",
    )
    fig_v.update_xaxes(title="Transaction Volume ($ USD)", range=[0, s_sorted["TotalVolume"].max() * 1.24])
    fig_v.update_yaxes(title="")
    style_plotly(fig_v, height=330, title="Transaction Volume by Segment")
    st.plotly_chart(fig_v, width="stretch")

with c_loc:
    loc_df = pd.DataFrame(eda["location_stats"]).head(10).sort_values("Amount", ascending=True)
    fig_l = px.bar(
        loc_df,
        x="Amount",
        y="CustLocation",
        orientation="h",
        color_discrete_sequence=[PALETTE["secondary"]],
        custom_data=["Customers", "AmountSharePct"],
    )
    fig_l.update_traces(
        hovertemplate="<b>%{y}</b><br>Volume: $%{x:,.0f} (%{customdata[1]:.2f}%)<br>Customers: %{customdata[0]:,}<extra></extra>"
    )
    fig_l.update_xaxes(title="Transaction Volume ($ USD)")
    fig_l.update_yaxes(title="")
    style_plotly(fig_l, height=330, title="Top 10 Cities by Transaction Volume")
    st.plotly_chart(fig_l, width="stretch")

# Row 3: Demographics (Gender & Age Distribution)
render_section("Customer demographics & activity patterns", "users")
d1, d2, d3 = st.columns(3, gap="medium")
with d1:
    age_df = pd.DataFrame(eda["age_distribution"])
    fig_age = px.bar(age_df, x="AgeGroup", y="Customers", color_discrete_sequence=[PALETTE["primary"]])
    fig_age.update_traces(hovertemplate="<b>%{x} yrs</b><br>Customers: %{y:,}<extra></extra>")
    fig_age.update_xaxes(title="Age Group")
    fig_age.update_yaxes(title="Customers")
    style_plotly(fig_age, height=280, title="Age Distribution (valid DOBs)")
    st.plotly_chart(fig_age, width="stretch")

with d2:
    gen_df = pd.DataFrame(eda["gender_stats"])
    fig_gen = px.pie(gen_df, names="CustGender", values="Customers", hole=0.58, color_discrete_sequence=["#7C5CFF", "#38BDF8", "#64748B", "#F59E0B"])
    fig_gen.update_traces(textinfo="percent", textposition="inside", textfont=dict(color="#F8FAFC"), marker=dict(line=dict(color="#070B14", width=2)), domain=dict(y=[0.12, 0.96]))
    style_plotly(fig_gen, height=300, title="Gender Breakdown")
    st.plotly_chart(fig_gen, width="stretch")

with d3:
    hr_df = pd.DataFrame(eda["hourly_stats"])
    fig_hr = px.bar(hr_df, x="TransactionHour", y="Transactions", color_discrete_sequence=["#10B981"])
    fig_hr.update_xaxes(title="Hour of Day (24h)", dtick=3)
    fig_hr.update_yaxes(title="Transactions")
    style_plotly(fig_hr, height=280, title="Transactions by Hour of Day")
    st.plotly_chart(fig_hr, width="stretch")
