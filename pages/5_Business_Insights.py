"""Business Intelligence — Banking wealth concentration, spend trends & strategic playbook."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics_service import (
    build_executive_report,
    compute_pareto_curve,
    compute_segment_summary_table,
    compute_weekly_trend_summary,
    derive_business_insights,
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
    ordered_segments,
    render_html,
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
seg_df = compute_segment_summary_table(profiles, seg_order)
insights = derive_business_insights(eda, profiles, weekly)

render_topbar(
    "Business Intelligence",
    "Actionable wealth & transaction diagnostics, deposit concentration, and segment-level "
    "banking strategies derived strictly from the cleaned population.",
    badges=[
        {"text": f"Top 10% = {eda['top_10_pct_balance_share']:.1f}% balances", "accent": True},
        {"text": f"Top 10% = {eda['top_10_pct_spend_share']:.1f}% spend"},
    ],
)

rc1, rc2 = st.columns([3.2, 1], gap="medium")
with rc1:
    st.caption("Every metric and recommendation below is computed dynamically from `bank_transactions.csv` (converted to USD at 2016 rate: 1 USD = ₹67.2).")
with rc2:
    st.download_button(
        "Download Report (.md)",
        data=build_executive_report(cfg, cleaning, eda, profiles, weekly, seg_order).encode("utf-8"),
        file_name="segmentai_banking_report.md",
        mime="text/markdown",
        width="stretch",
    )

ins_cols = st.columns(2, gap="medium")
for idx, ins in enumerate(insights):
    with ins_cols[idx % 2]:
        render_html(
            f"""
            <div class="sa-insight" style="border-top:3px solid {ins['accent']};">
                <div class="sa-metric-lbl">{ins['title']}</div>
                <div class="sa-insight-metric" style="color:{ins['accent']};">{ins['metric']}</div>
                <p class="sa-body">{ins['body']}</p>
            </div>
            """
        )

c1, c2 = st.columns([1.3, 1], gap="large")
with c1:
    fig_cv = go.Figure()
    fig_cv.add_trace(go.Bar(name="% Customers", x=seg_df["Segment"], y=seg_df["CustomerShare"], marker_color="rgba(148,163,184,0.45)", text=[f"{v:.1f}%" for v in seg_df["CustomerShare"]], textposition="outside"))
    fig_cv.add_trace(go.Bar(name="% Spend Volume", x=seg_df["Segment"], y=seg_df["VolumeShare"], marker_color=PALETTE["primary"], text=[f"{v:.1f}%" for v in seg_df["VolumeShare"]], textposition="outside"))
    fig_cv.add_trace(go.Bar(name="% Deposit Balances", x=seg_df["Segment"], y=seg_df["BalanceShare"], marker_color=PALETTE["secondary"], text=[f"{v:.1f}%" for v in seg_df["BalanceShare"]], textposition="outside"))
    fig_cv.update_layout(barmode="group")
    fig_cv.update_xaxes(title="", tickangle=-12)
    fig_cv.update_yaxes(title="Share (%)", range=[0, max(seg_df["BalanceShare"].max(), seg_df["VolumeShare"].max(), seg_df["CustomerShare"].max()) * 1.25])
    style_plotly(fig_cv, height=400, title="Customer vs. Spend vs. Balance Share")
    st.plotly_chart(fig_cv, width="stretch")

with c2:
    pareto_bal = compute_pareto_curve(sample_df, value_col="AccountBalance")
    pareto_mon = compute_pareto_curve(sample_df, value_col="Monetary")
    fig_par = go.Figure()
    fig_par.add_trace(go.Scatter(x=pareto_bal["CustomerPct"], y=pareto_bal["ValuePct"], mode="lines", name="Balances (sample)", line=dict(color="#10B981", width=2.6)))
    fig_par.add_trace(go.Scatter(x=pareto_mon["CustomerPct"], y=pareto_mon["ValuePct"], mode="lines", name="Spend (sample)", line=dict(color="#7C5CFF", width=2.6)))
    fig_par.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Equality line", line=dict(color="#64748B", dash="dash", width=1.2)))
    fig_par.update_xaxes(title="Cumulative % of Customers")
    fig_par.update_yaxes(title="Cumulative % of Value")
    style_plotly(fig_par, height=400, title="Pareto Concentration (Balances vs. Spend)")
    st.plotly_chart(fig_par, width="stretch")

render_section("Prioritized banking strategy by segment", "spark")
for name in seg_order:
    if name not in profiles:
        continue
    p = profiles[name]
    render_html(
        f"""
        <div class="sa-seg-card" style="border-left:4px solid {p['color']};">
            <div class="sa-seg-head">
                <div class="sa-seg-name"><span class="sa-seg-dot" style="background:{p['color']};box-shadow:0 0 8px {p['color']};"></span>{name}</div>
                <span class="sa-chip">{p['customers']:,} accounts · {p['balance_share_pct']:.1f}% balances · {p['revenue_share_pct']:.1f}% spend</span>
            </div>
            <p class="sa-body" style="color:#E2E8F0;margin-bottom:0.25rem;"><strong>Strategic priority:</strong> {p['strategy']}</p>
            <p class="sa-body" style="font-size:0.78rem;color:#64748B;margin-bottom:0.35rem;"><em>Empirical basis:</em> {p['reasoning']}</p>
            <ul class="sa-list">{''.join(f'<li>{a}</li>' for a in p['actions'])}</ul>
        </div>
        """
    )

render_section("Full segment comparison table", "database")
tbl_disp = seg_df[
    ["Segment", "Customers", "CustomerShare", "TotalVolume", "VolumeShare", "TotalBalance", "BalanceShare", "MedianBalance", "MedianMonetary", "MeanFrequency", "MedianRecency"]
].copy()
tbl_disp.columns = ["Segment", "Customers", "Cust %", "Volume ($)", "Vol %", "Balances ($)", "Bal %", "Med Bal ($)", "Med Spend ($)", "Mean Tx", "Med R (d)"]
st.dataframe(tbl_disp, width="stretch", hide_index=True)
