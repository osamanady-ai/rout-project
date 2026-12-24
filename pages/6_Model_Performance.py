"""Model Performance — Radial gauge metrics, algorithm comparisons, Elbow/Silhouette & skewness proof."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_cleaning_summary, load_model_bundle, load_model_comparison
from src.ui_theme import (
    SEGMENT_COLORS,
    render_html,
    render_section,
    render_topbar,
    style_plotly,
    svg_ring_gauge,
)

comparison = load_model_comparison()
cleaning = load_cleaning_summary()["audit"]
_, _, cfg = load_model_bundle()

fm = comparison["final_metrics"]
chosen_k = comparison["chosen_k"]
pca_2d_total = sum(comparison["pca_explained_2d_pct"])
min_share = fm.get("min_cluster_pct", 0)
max_share = fm.get("max_cluster_pct", 0)
balance_score = round(100.0 - (max_share - min_share), 1)

render_topbar(
    "Model Performance & Diagnostics",
    f"Internal validity metrics trained on all {cfg['total_customers_trained']:,} banking accounts. "
    "Compares K-Means, MiniBatchKMeans, RobustScaler K-Means, GMM (80K sample), and DBSCAN (12K sample).",
    badges=[
        {"text": f"Selected: K-Means (k={chosen_k})", "accent": True},
        {"text": f"Scaler: {cfg.get('scaler_type', 'standard')}"},
        {"text": f"Seed: {cfg.get('random_state', 42)}"},
    ],
)

sil_pct = max(0.0, min(100.0, (fm["silhouette"] + 1) / 2 * 100))
db_quality = max(0.0, min(100.0, (1.0 / (1.0 + fm["davies_bouldin"])) * 100))
ch_norm = max(0.0, min(100.0, fm["calinski_harabasz"] / 700000 * 100))

rings = "".join(
    [
        svg_ring_gauge(cleaning["retention_rate_pct"], "Data Retention", f"{cleaning['retention_rate_pct']:.1f}%", "#10B981", f"{cleaning['clean_rows']:,} valid rows", size=78),
        svg_ring_gauge(pca_2d_total, "PCA 2D Var", f"{pca_2d_total:.1f}%", "#38BDF8", "Info retained", size=78),
        svg_ring_gauge(sil_pct, "Silhouette (15K)", f"{fm['silhouette']:.3f}", "#7C5CFF", "-1 to +1 (↑)", size=78),
        svg_ring_gauge(db_quality, "Davies-Bouldin", f"{fm['davies_bouldin']:.3f}", "#F59E0B", "Lower better (↓)", size=78),
        svg_ring_gauge(ch_norm, "Calinski-Har.", f"{fm['calinski_harabasz']/1000:,.0f}K", "#EC4899", "Higher better (↑)", size=78),
        svg_ring_gauge(balance_score, "Balance", f"{balance_score:.0f}%", "#3B82F6", f"{min_share:.1f}%–{max_share:.1f}%", size=78),
    ]
)
render_html(f'<div class="sa-ring-grid">{rings}</div>')

render_section("Algorithm comparison (K-Means vs. MiniBatchKMeans vs. GMM vs. DBSCAN)", "chart")
comp_df = pd.DataFrame(comparison["comparison_table"])
c_tbl, c_bar = st.columns([1.2, 1], gap="medium")
with c_tbl:
    disp = comp_df[["model", "n_clusters", "noise_ratio_pct", "silhouette", "davies_bouldin", "calinski_harabasz", "selected"]].copy()
    disp.columns = ["Algorithm", "k", "Noise %", "Sil (↑)", "DB (↓)", "CH (↑)", "Best"]
    st.dataframe(disp, width="stretch", hide_index=True)
    render_html(
        """
        <div class="sa-panel" style="margin-top:0.75rem;border-left:3px solid #7C5CFF;">
            <div class="sa-panel-title" style="font-size:0.92rem;">Scale-aware evaluation &amp; why accuracy is not used</div>
            <p class="sa-body">
                Customer segmentation is <strong>unsupervised</strong> with no ground-truth target labels, so classification
                accuracy is invalid. At ~880K customers, Silhouette uses a deterministic 15,000-customer sample (since pairwise
                distance is O(n²)), while Davies-Bouldin and Calinski-Harabasz are computed on the <strong>entire population</strong>.
            </p>
        </div>
        """
    )

with c_bar:
    short_names = comp_df["model"].str.replace(", StandardScaler", "", regex=False).str.replace(", RobustScaler", " (Rob)", regex=False).str.slice(0, 18)
    fig_mc = go.Figure()
    fig_mc.add_trace(go.Bar(name="Silhouette (↑)", x=short_names, y=comp_df["silhouette"], marker_color="#7C5CFF", text=[f"{v:.3f}" if v is not None else "—" for v in comp_df["silhouette"]], textposition="outside"))
    fig_mc.add_trace(go.Bar(name="Davies-Bouldin (↓)", x=short_names, y=comp_df["davies_bouldin"], marker_color="#38BDF8", text=[f"{v:.2f}" if v is not None else "—" for v in comp_df["davies_bouldin"]], textposition="outside"))
    fig_mc.update_layout(barmode="group")
    fig_mc.update_xaxes(title="", tickangle=-16)
    style_plotly(fig_mc, height=405, title="Silhouette vs. Davies-Bouldin by Model")
    st.plotly_chart(fig_mc, width="stretch")

render_section("Hyperparameter optimization curves", "activity")
km_df = pd.DataFrame(comparison["kmeans_sweep"])
gmm_df = pd.DataFrame(comparison["gmm_sweep"])
sw1, sw2, sw3 = st.columns(3, gap="medium")
with sw1:
    fig_elb = go.Figure(go.Scatter(x=km_df["k"], y=km_df["inertia"], mode="lines+markers", line=dict(color="#7C5CFF", width=2.6), fill="tozeroy", fillcolor="rgba(124,92,255,0.14)"))
    fig_elb.add_vline(x=chosen_k, line_dash="dash", line_color="#F43F5E")
    fig_elb.update_xaxes(title="k (clusters)", dtick=1)
    fig_elb.update_yaxes(title="Inertia (SSE)")
    style_plotly(fig_elb, height=300, title="K-Means Elbow Curve")
    st.plotly_chart(fig_elb, width="stretch")
with sw2:
    fig_sil = go.Figure()
    fig_sil.add_trace(go.Scatter(x=km_df["k"], y=km_df["silhouette"], mode="lines+markers", name="K-Means", line=dict(color="#38BDF8", width=2.6)))
    fig_sil.add_trace(go.Scatter(x=gmm_df["k"], y=gmm_df["silhouette"], mode="lines+markers", name="GMM (80K)", line=dict(color="#F59E0B", width=2.2, dash="dash")))
    fig_sil.add_vline(x=chosen_k, line_dash="dash", line_color="#F43F5E")
    fig_sil.update_xaxes(title="k", dtick=1)
    fig_sil.update_yaxes(title="Silhouette (↑)")
    style_plotly(fig_sil, height=330, title="Silhouette: K-Means vs. GMM")
    st.plotly_chart(fig_sil, width="stretch")
with sw3:
    fig_ch = go.Figure(go.Scatter(x=km_df["k"], y=km_df["calinski_harabasz"], mode="lines+markers", line=dict(color="#10B981", width=2.6), fill="tozeroy", fillcolor="rgba(16,185,129,0.12)"))
    fig_ch.add_vline(x=chosen_k, line_dash="dash", line_color="#F43F5E")
    fig_ch.update_xaxes(title="k", dtick=1)
    fig_ch.update_yaxes(title="CH Score (↑)")
    style_plotly(fig_ch, height=300, title="K-Means CH Score Sweep")
    st.plotly_chart(fig_ch, width="stretch")

b1, b2 = st.columns(2, gap="large")
with b1:
    c2s = {int(k): v for k, v in cfg["cluster_to_segment"].items()}
    pcs = fm.get("per_cluster_silhouette", {})
    pcs_df = pd.DataFrame([{"Segment": c2s.get(int(cid), f"C{cid}"), "Silhouette": val} for cid, val in pcs.items()]).sort_values("Silhouette", ascending=True)
    fig_pcs = px.bar(pcs_df, x="Silhouette", y="Segment", orientation="h", color="Segment", color_discrete_map=SEGMENT_COLORS, text=pcs_df["Silhouette"].apply(lambda v: f"{v:.3f}"))
    fig_pcs.add_vline(x=fm["silhouette"], line_dash="dash", line_color="#F8FAFC")
    fig_pcs.update_layout(showlegend=False)
    fig_pcs.update_traces(textposition="outside", textfont=dict(color="#E2E8F0"))
    style_plotly(fig_pcs, height=300, title="Per-Cluster Silhouette Quality (15K sample)")
    st.plotly_chart(fig_pcs, width="stretch")
with b2:
    skew_rep = comparison.get("skewness_report", {})
    sk_df = pd.DataFrame([{"Feature": f, "Raw Skew": v["raw_skew"], "After log1p": v["log1p_skew"]} for f, v in skew_rep.items()])
    fig_sk = go.Figure()
    fig_sk.add_trace(go.Bar(name="Raw Skewness", x=sk_df["Feature"], y=sk_df["Raw Skew"], marker_color="#F43F5E"))
    fig_sk.add_trace(go.Bar(name="After log1p", x=sk_df["Feature"], y=sk_df["After log1p"], marker_color="#10B981"))
    fig_sk.update_layout(barmode="group")
    style_plotly(fig_sk, height=335, title="Skewness Reduction (Raw vs. log1p)")
    st.plotly_chart(fig_sk, width="stretch")

with st.expander("DBSCAN Grid Search Results (12K deterministic sample)", expanded=False):
    db_df = pd.DataFrame(comparison["dbscan_sweep"])
    db_df["noise_pct"] = (db_df["noise_ratio"] * 100).round(2)
    st.dataframe(db_df[["eps", "min_samples", "n_clusters", "noise_pct", "silhouette", "davies_bouldin", "calinski_harabasz"]], width="stretch", hide_index=True)
