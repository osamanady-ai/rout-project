"""Customer Explorer — Instant search across all 880K+ banking accounts with row-click profiles."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics_service import (
    compute_customer_percentiles,
    filter_and_sort_customers,
)
from src.data_loader import (
    load_customers_data,
    load_scatter_sample,
    load_segment_profiles,
)
from src.ui_theme import (
    SEGMENT_COLORS,
    ordered_segments,
    render_empty_state,
    render_html,
    render_section,
    render_topbar,
    svg_ring_gauge,
)

full_df = load_customers_data()
ref_sample = load_scatter_sample()
profiles = load_segment_profiles()
seg_order = ordered_segments(list(profiles.keys()))

render_topbar(
    "Customer Explorer",
    f"Search across all {len(full_df):,} banking customers by ID or city, filter by segment "
    "or gender, sort by balance or spend, and click any row to open their full RFM+ profile.",
    badges=[
        {"text": f"{len(full_df):,} indexed accounts", "accent": True},
        {"text": "Click any row for profile"},
    ],
)

c1, c2, c3, c4, c5 = st.columns([1.45, 1.25, 0.7, 1.15, 0.7], gap="small")
with c1:
    search_q = st.text_input("Search Customer ID or City", value="", placeholder="e.g. C5841053 or MUMBAI", key="exp_search")
with c2:
    seg_filter = st.multiselect("Segment", options=seg_order, default=seg_order, key="exp_seg")
with c3:
    gender_filter = st.selectbox("Gender", ["All", "M", "F", "OTHER", "UNKNOWN"], index=0, key="exp_gender")
with c4:
    sort_by = st.selectbox(
        "Sort by",
        [
            "Account Balance (High → Low)",
            "Total Spend (High → Low)",
            "Total Spend (Low → High)",
            "Transactions (High → Low)",
            "Avg Transaction (High → Low)",
            "Recency (Most recent)",
            "Recency (Longest inactive)",
        ],
        index=0,
        key="exp_sort",
    )

# Avoid scanning 880K rows for full copy on every render — filter lazily!
filtered = filter_and_sort_customers(
    full_df,
    search_query=search_q,
    segments=seg_filter,
    gender=gender_filter,
    sort_by=sort_by,
)
display_df = filtered.head(250).copy()

with c5:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    st.download_button(
        "CSV",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="banking_customers_top250.csv",
        mime="text/csv",
        width="stretch",
        disabled=display_df.empty,
    )

if display_df.empty:
    render_empty_state("No matching accounts", "Try clearing your search term or selecting additional segments.")
    st.stop()

st.caption(f"Found **{len(filtered):,}** matching accounts (showing top **{len(display_df):,}** sorted by {sort_by}). Click a row to view details.")

table_cols = [
    "CustomerID",
    "Segment",
    "CustLocation",
    "CustGender",
    "CustomerAge",
    "AccountBalance",
    "Monetary",
    "Frequency",
    "AvgTransactionAmount",
    "Recency",
]
event = st.dataframe(
    display_df[table_cols],
    width="stretch",
    hide_index=True,
    height=330,
    on_select="rerun",
    selection_mode="single-row",
    column_config={
        "CustomerID": st.column_config.TextColumn("Customer ID"),
        "Segment": st.column_config.TextColumn("Segment"),
        "CustLocation": st.column_config.TextColumn("City"),
        "CustGender": st.column_config.TextColumn("Gender"),
        "CustomerAge": st.column_config.NumberColumn("Age", format="%.0f"),
        "AccountBalance": st.column_config.NumberColumn("Balance ($)", format="$%.2f"),
        "Monetary": st.column_config.NumberColumn("Total Spend ($)", format="$%.2f"),
        "Frequency": st.column_config.NumberColumn("Tx Count", format="%d"),
        "AvgTransactionAmount": st.column_config.NumberColumn("Avg Tx ($)", format="$%.2f"),
        "Recency": st.column_config.NumberColumn("Recency (d)", format="%d"),
    },
)

sel_rows = event.selection.rows if event and hasattr(event, "selection") else []
sel_idx = sel_rows[0] if sel_rows else 0
cust = display_df.iloc[sel_idx]

seg_name = str(cust["Segment"])
seg_prof = profiles[seg_name]
seg_color = SEGMENT_COLORS.get(seg_name, "#7C5CFF")
# Compute exact percentile standing against full dataset sample (fast!)
pcts = compute_customer_percentiles(ref_sample, cust)
age_txt = f"{int(cust['CustomerAge'])} yrs" if pd.notna(cust["CustomerAge"]) else "Unknown"

render_section(f"Account Profile — {cust['CustomerID']}", "users")
render_html(
    f"""
    <div class="sa-hero" style="border-left:4px solid {seg_color};">
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:1rem;align-items:flex-start;">
            <div>
                <span class="sa-chip sa-chip-violet">{cust['CustomerID']}</span>
                <span class="sa-chip" style="margin-left:0.35rem;">{cust['CustLocation']}</span>
                <span class="sa-chip" style="margin-left:0.35rem;">{cust['CustGender']} · {age_txt}</span>
                <div class="sa-hero-title" style="color:{seg_color};">{seg_name}</div>
                <p class="sa-body" style="max-width:740px;">{seg_prof['description']}</p>
            </div>
            <div style="text-align:right;min-width:170px;">
                <div class="sa-metric-lbl">Account Balance (USD)</div>
                <div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.65rem;font-weight:700;color:#F8FAFC;margin-bottom:0.4rem;">${cust['AccountBalance']:,.2f}</div>
                <div class="sa-metric-lbl">First → Last Transaction</div>
                <div style="font-size:0.84rem;color:#CBD5E1;font-weight:500;">{cust['FirstTransactionDate']} → {cust['LastTransactionDate']}</div>
            </div>
        </div>
    </div>
    """
)

rings = "".join(
    [
        svg_ring_gauge(pcts["AccountBalance"], "Balance Rank", f"{pcts['AccountBalance']:.0f}%", "#10B981", f"${cust['AccountBalance']:,.2f}"),
        svg_ring_gauge(pcts["Monetary"], "Spend Rank", f"{pcts['Monetary']:.0f}%", "#7C5CFF", f"${cust['Monetary']:,.2f}"),
        svg_ring_gauge(pcts["AvgTransactionAmount"], "Avg Tx Rank", f"{pcts['AvgTransactionAmount']:.0f}%", "#38BDF8", f"${cust['AvgTransactionAmount']:,.2f}"),
        svg_ring_gauge(pcts["Frequency"], "Activity Rank", f"{pcts['Frequency']:.0f}%", "#F59E0B", f"{int(cust['Frequency'])} tx"),
        svg_ring_gauge(pcts["Recency"], "Recency Rank", f"{pcts['Recency']:.0f}%", "#EC4899", f"{int(cust['Recency'])} days ago"),
    ]
)
render_html(f'<div class="sa-ring-grid">{rings}</div>')

p1, p2 = st.columns([1.15, 1], gap="medium")
with p1:
    s2b = f"{cust['SpendToBalanceRatio']:.2f}x" if pd.notna(cust["SpendToBalanceRatio"]) else "N/A"
    info_rows = [
        ("Max Recorded Balance", f"${cust['MaxAccountBalance']:,.2f}", f"Seg. median: ${seg_prof['balance_median']:,.2f}"),
        ("Spend-to-Balance Ratio", s2b, "Total spend / balance"),
        ("Avg Transaction Hour", f"{cust['AvgHour']:.1f}:00", "24h local time"),
        ("Transaction Span", f"{int(cust['TxSpanDays'])} days", "First to latest tx"),
        ("Customer Age", age_txt, f"Seg. median: {seg_prof.get('age_median') or '—'} yrs"),
    ]
    rows_html = "".join(
        f"<tr><td><strong>{k}</strong></td><td class='num' style='color:#F8FAFC;font-weight:600;'>{v}</td><td class='muted'>{c}</td></tr>"
        for k, v, c in info_rows
    )
    render_html(
        f"""
        <div class="sa-panel" style="min-height:276px;margin-bottom:0.85rem;">
            <div class="sa-panel-title">Account details &amp; context</div>
            <table class="sa-table">
                <thead><tr><th>Metric</th><th class="num">Value</th><th>Context</th></tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        """
    )

with p2:
    render_html(
        f"""
        <div class="sa-panel" style="min-height:276px;border-left:3px solid {seg_color};margin-bottom:0.85rem;">
            <div class="sa-panel-title">Recommended banking actions</div>
            <div class="sa-panel-desc" style="margin-bottom:0.5rem;"><strong>Strategy:</strong> {seg_prof['strategy']}</div>
            <ul class="sa-list">{''.join(f'<li>{a}</li>' for a in seg_prof['actions'])}</ul>
        </div>
        """
    )
