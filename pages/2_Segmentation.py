"""Customer Segmentation — Glowing PCA clusters on 6K stratified sample & full-population stats."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics_service import compute_segment_summary_table
from src.data_loader import (
    load_model_bundle,
    load_model_comparison,
    load_scatter_sample,
    load_segment_profiles,
)
from src.ui_theme import (
    SEGMENT_COLORS,
    format_usd_compact,
    ordered_segments,
    render_empty_state,
    render_html,
    render_kpi_strip,
    render_section,
    render_topbar,
    style_plotly,
    svg_icon,
)

sample_df = load_scatter_sample()
profiles = load_segment_profiles()
comparison = load_model_comparison()
_, _, cfg = load_model_bundle()
seg_order = ordered_segments(list(profiles.keys()))

render_topbar(
    "Customer Segmentation",
    f"Clusters trained on all {cfg['total_customers_trained']:,} banking customers. "
    f"Interactive scatter displays a balanced {len(sample_df):,}-customer stratified sample for smooth 60fps exploration.",
    badges=[
        {"text": f"{len(seg_order)} segments active", "accent": True},
        {"text": f"PCA 2D: {sum(comparison['pca_explained_2d_pct']):.1f}% var"},
    ],
)

fc1, fc2, fc3, fc4 = st.columns([1.8, 1.0, 1.0, 0.7], gap="medium")
with fc1:
    selected_segments = st.multiselect("Customer segments", options=seg_order, default=seg_order, key="seg_ms")
with fc2:
    genders = ["All"] + sorted(sample_df["CustGender"].dropna().unique().tolist())
    selected_gender = st.selectbox("Gender (sample filter)", genders, index=0, key="seg_gender")
with fc3:
    proj_mode = st.selectbox(
        "Projection view",
        ["PCA 2D (79.2%)", "PCA 3D (100% exact)", "Balance vs Spend"],
        index=0,
        key="seg_proj",
    )
with fc4:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    filtered = sample_df[sample_df["Segment"].isin(selected_segments)].copy()
    if selected_gender != "All":
        filtered = filtered[filtered["CustGender"] == selected_gender].copy()
    st.download_button(
        "Export CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="banking_segment_sample.csv",
        mime="text/csv",
        width="stretch",
        disabled=filtered.empty,
    )

if filtered.empty:
    render_empty_state("No customers match these filters", "Select at least one customer segment or choose 'All' genders.")
    st.stop()

seg_tbl = compute_segment_summary_table(profiles, seg_order, selected_segments)

render_kpi_strip(
    [
        {
            "label": "Customers (Full Base)",
            "value": f"{int(seg_tbl['Customers'].sum()):,}",
            "icon": "users",
            "icon_bg": "linear-gradient(135deg, #7C5CFF 0%, #6366F1 100%)",
            "trend": f"{seg_tbl['CustomerShare'].sum():.1f}%",
            "trend_dir": "neutral",
            "note": "Share of total customer population",
        },
        {
            "label": "Transaction Volume",
            "value": format_usd_compact(float(seg_tbl["TotalVolume"].sum())),
            "icon": "revenue",
            "icon_bg": "linear-gradient(135deg, #38BDF8 0%, #3B82F6 100%)",
            "trend": f"{seg_tbl['VolumeShare'].sum():.1f}%",
            "trend_dir": "up",
            "note": "Share of total spend volume (USD)",
        },
        {
            "label": "Deposit Balances",
            "value": format_usd_compact(float(seg_tbl["TotalBalance"].sum())),
            "icon": "shield",
            "icon_bg": "linear-gradient(135deg, #10B981 0%, #059669 100%)",
            "trend": f"{seg_tbl['BalanceShare'].sum():.1f}%",
            "trend_dir": "up",
            "note": "Share of total held balances (USD)",
        },
        {
            "label": "Sample Plotted",
            "value": f"{len(filtered):,}",
            "icon": "spark",
            "icon_bg": "linear-gradient(135deg, #F59E0B 0%, #EA580C 100%)",
            "note": "Stratified sample for fast interactivity",
        },
    ]
)

col_plot, col_pillars = st.columns([2.2, 0.9], gap="large")
with col_plot:
    pca_exp = comparison["pca_explained_2d_pct"]
    if proj_mode.startswith("PCA 2D"):
        fig_sc = px.scatter(
            filtered,
            x="PCA1",
            y="PCA2",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"Segment": seg_order},
            opacity=0.80,
            hover_data={
                "CustomerID": True,
                "CustLocation": True,
                "Recency": True,
                "Frequency": True,
                "Monetary": ":,.2f",
                "AccountBalance": ":,.2f",
                "PCA1": False,
                "PCA2": False,
            },
        )
        fig_sc.update_traces(marker=dict(size=6, line=dict(width=0.25, color="#070B14")))
        centroids_2d = filtered.groupby("Segment")[["PCA1", "PCA2"]].mean().reset_index()
        fig_sc.add_trace(
            go.Scatter(
                x=centroids_2d["PCA1"],
                y=centroids_2d["PCA2"],
                mode="markers",
                name="Cluster Centroids",
                marker=dict(size=13, symbol="diamond", color="#FFFFFF", line=dict(width=2, color="#070B14")),
                text=centroids_2d["Segment"],
                hovertemplate="<b>%{text} Centroid</b><br>PC1: %{x:.2f} · PC2: %{y:.2f}<extra></extra>",
            )
        )
        fig_sc.update_xaxes(title=f"PC1 ({pca_exp[0]:.1f}% variance)")
        fig_sc.update_yaxes(title=f"PC2 ({pca_exp[1]:.1f}% variance)")
        style_plotly(fig_sc, height=500, title=f"Banking Customer Clusters — PCA 2D ({sum(pca_exp):.1f}% variance explained)")
        st.plotly_chart(fig_sc, width="stretch")

        nz_overlap = filtered[(filtered["Segment"] == "Near-Zero Balance") & (filtered["Frequency"] > 1)]
        if len(nz_overlap) > 0:
            st.caption(
                f"Note on the {len(nz_overlap)} red points near the blue cluster: "
                "these are genuine `Near-Zero Balance` accounts with `Frequency = 2` and balances of **$0.00–$1.20**. "
                "K-Means separates them cleanly in **3D** — switch to **PCA 3D (100% exact)** above to see zero overlap "
                "(2D flattens `PC3`, which holds 20.8% of total variance)."
            )
    elif proj_mode.startswith("PCA 3D"):
        pca_exp3 = comparison["pca_explained_3d_pct"]
        fig_sc = px.scatter_3d(
            filtered,
            x="PCA1",
            y="PCA2",
            z="PCA3",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"Segment": seg_order},
            opacity=0.80,
            hover_data=["CustomerID", "Recency", "Frequency", "Monetary", "AccountBalance"],
        )
        fig_sc.update_traces(marker=dict(size=3.4))
        fig_sc.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(17, 24, 39, 0.72)",
            height=500,
            margin=dict(l=0, r=0, t=54, b=0),
            scene=dict(
                xaxis_title=f"PC1 ({pca_exp3[0]:.1f}%)",
                yaxis_title=f"PC2 ({pca_exp3[1]:.1f}%)",
                zaxis_title=f"PC3 ({pca_exp3[2]:.1f}%)",
                bgcolor="rgba(7,11,20,0.6)",
            ),
            title=dict(text=f"Banking Clusters — PCA 3D ({sum(pca_exp3):.1f}% variance · exact separation)", x=0.02, y=0.96, font=dict(family="Plus Jakarta Sans", size=14.5)),
            legend=dict(orientation="h", yanchor="bottom", y=0.0, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_sc, width="stretch")
    else:
        pos = filtered[(filtered["AccountBalance"] > 0) & (filtered["Monetary"] > 0)]
        fig_sc = px.scatter(
            pos,
            x="AccountBalance",
            y="Monetary",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"Segment": seg_order},
            log_x=True,
            log_y=True,
            opacity=0.80,
            hover_data={"CustomerID": True, "Frequency": True, "Recency": True, "CustLocation": True},
        )
        fig_sc.update_traces(marker=dict(size=6, line=dict(width=0.25, color="#070B14")))
        fig_sc.update_xaxes(title="Account Balance ($ USD, log scale)")
        fig_sc.update_yaxes(title="Total Spend ($ USD, log scale)")
        style_plotly(fig_sc, height=500, title="Account Balance vs. Total Spend (Log-Log)")
        st.plotly_chart(fig_sc, width="stretch")

with col_pillars:
    for icon_k, accent, title, desc in [
        ("target", "#7C5CFF", "Core Value Features", "Clusters on Frequency, Monetary ($) & Account Balance ($) for clean separation."),
        ("layers", "#38BDF8", "Behavioral Tiers", f"{cfg['total_customers_trained']:,} accounts grouped into distinct wealth & activity segments."),
        ("spark", "#10B981", "Live Scoring", "Saved clipping, log1p, scaler & centroids score new customers instantly."),
    ]:
        render_html(
            f"""
            <div class="sa-panel" style="text-align:center;padding:1.05rem 0.95rem;border-color:{accent}40;">
                <div style="width:48px;height:48px;border-radius:50%;margin:0 auto 0.65rem auto;display:flex;align-items:center;justify-content:center;background:{accent}1F;border:1px solid {accent}88;color:{accent};box-shadow:0 0 16px {accent}33;">
                    {svg_icon(icon_k)}
                </div>
                <div class="sa-panel-title" style="font-size:0.95rem;">{title}</div>
                <div class="sa-panel-desc" style="font-size:0.8rem;">{desc}</div>
            </div>
            """
        )

c1, c2 = st.columns(2, gap="large")
with c1:
    fig_donut = px.pie(seg_tbl, names="Segment", values="Customers", color="Segment", color_discrete_map=SEGMENT_COLORS, hole=0.6)
    fig_donut.update_traces(textposition="inside", textinfo="percent", textfont=dict(color="#F8FAFC", size=11.5), marker=dict(line=dict(color="#070B14", width=2)), domain=dict(y=[0.12, 0.96]))
    fig_donut.add_annotation(text=f"<b>{int(seg_tbl['Customers'].sum()):,}</b><br><span style='font-size:11px;color:#94A3B8'>Total</span>", y=0.54, showarrow=False, font=dict(size=15, color="#F8FAFC", family="Plus Jakarta Sans"))
    style_plotly(fig_donut, height=375, title="Cluster Size Distribution (Full Base)")
    st.plotly_chart(fig_donut, width="stretch")

with c2:
    bal_s = seg_tbl.sort_values("TotalBalance", ascending=True)
    fig_bal = px.bar(
        bal_s,
        x="TotalBalance",
        y="Segment",
        orientation="h",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        text=bal_s["BalanceShare"].apply(lambda v: f"{v:.1f}%"),
    )
    fig_bal.update_layout(showlegend=False)
    fig_bal.update_traces(textposition="outside", textfont=dict(color="#E2E8F0"))
    fig_bal.update_xaxes(title="Total Account Balances ($ USD)", range=[0, bal_s["TotalBalance"].max() * 1.24])
    fig_bal.update_yaxes(title="")
    style_plotly(fig_bal, height=340, title="Deposit Balance Contribution by Segment")
    st.plotly_chart(fig_bal, width="stretch")

render_section("Behavioral comparison & spending patterns", "chart")
t_bar, t_box, t_rad = st.tabs(["Median Feature Bars", "Balance Distribution (Box)", "Normalized RFM+ Radar"])

with t_bar:
    f_pick = st.selectbox("Metric", ["MedianBalance", "MedianMonetary", "MedianAvgTx", "MeanFrequency", "MedianRecency"], index=0, key="seg_fp")
    fig_b = px.bar(seg_tbl, x="Segment", y=f_pick, color="Segment", color_discrete_map=SEGMENT_COLORS, text_auto=".2s")
    fig_b.update_layout(showlegend=False)
    fig_b.update_traces(textposition="outside", textfont=dict(color="#E2E8F0"))
    fig_b.update_xaxes(title="")
    style_plotly(fig_b, height=330, title=f"{f_pick} Across Segments (Full Base)")
    st.plotly_chart(fig_b, width="stretch")

with t_box:
    fig_box = px.box(
        filtered[filtered["AccountBalance"] > 0],
        x="Segment",
        y="AccountBalance",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        category_orders={"Segment": seg_order},
        log_y=True,
        points=False,
    )
    fig_box.update_layout(showlegend=False)
    fig_box.update_xaxes(title="")
    fig_box.update_yaxes(title="Account Balance ($ USD, log scale)")
    style_plotly(fig_box, height=330, title="Account Balance Distribution (Sample)")
    st.plotly_chart(fig_box, width="stretch")

with t_rad:
    rfm_cols = ["MedianRecency", "MeanFrequency", "MedianMonetary", "MedianAvgTx", "MedianBalance"]
    rad_df = seg_tbl.set_index("Segment")[rfm_cols]
    norm = (rad_df - rad_df.min()) / (rad_df.max() - rad_df.min()).replace(0, 1)
    norm["MedianRecency"] = 1.0 - norm["MedianRecency"]
    fig_rad = go.Figure()
    for s in norm.index:
        vals = norm.loc[s].tolist()
        vals.append(vals[0])
        fig_rad.add_trace(
            go.Scatterpolar(
                r=vals,
                theta=["Recency (inv.)", "Frequency", "Monetary", "Avg Tx", "Balance", "Recency (inv.)"],
                name=s,
                line=dict(color=SEGMENT_COLORS.get(s, "#7C5CFF"), width=2.4),
                fill="toself",
                opacity=0.22,
            )
        )
    fig_rad.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.72)",
        polar=dict(bgcolor="rgba(11,16,32,0.4)", radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(148,163,184,0.18)"), angularaxis=dict(gridcolor="rgba(148,163,184,0.18)")),
        height=430,
        margin=dict(l=48, r=48, t=64, b=82),
        title=dict(text="Relative Segment Profile (Recency inverted so outward = stronger)", x=0.02, y=0.96, font=dict(family="Plus Jakarta Sans", size=14)),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5, font=dict(size=11.5)),
    )
    st.plotly_chart(fig_rad, width="stretch")

render_section("Segment definitions", "layers")
cc = st.columns(2, gap="medium")
for i, s in enumerate([x for x in seg_order if x in selected_segments and x in profiles]):
    p = profiles[s]
    with cc[i % 2]:
        render_html(
            f"""
            <div class="sa-seg-card" style="border-left:3px solid {p['color']};">
                <div class="sa-seg-head">
                    <div class="sa-seg-name"><span class="sa-seg-dot" style="background:{p['color']};box-shadow:0 0 8px {p['color']};"></span>{s}</div>
                    <span class="sa-chip">{p['customers']:,} accounts · {p['customer_share_pct']:.1f}%</span>
                </div>
                <div class="sa-seg-metrics">
                    <div><div class="sa-metric-lbl">Median Balance</div><div class="sa-metric-val">${p['balance_median']:,.2f}</div></div>
                    <div><div class="sa-metric-lbl">Median Spend</div><div class="sa-metric-val">${p['monetary_median']:,.2f}</div></div>
                    <div><div class="sa-metric-lbl">Mean Frequency</div><div class="sa-metric-val">{p['frequency_mean']:.2f} tx</div></div>
                </div>
                <p class="sa-body">{p['description']}</p>
            </div>
            """
        )
