"""AI Prediction Studio — Real-time USD banking segment scoring using the trained K-Means pipeline."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_model_bundle
from src.prediction import predict_batch, predict_customer_segment
from src.ui_theme import (
    SEGMENT_COLORS,
    render_html,
    render_section,
    render_topbar,
    style_plotly,
    svg_ring_gauge,
)

model, scaler, cfg = load_model_bundle()

render_topbar(
    "AI Prediction Studio",
    "Predict any customer's banking segment in real time using the exact saved preprocessing pipeline "
    "(1st–99th percentile clipping → log1p transform → StandardScaler → K-Means).",
    badges=[
        {"text": f"Live inference · K-Means (k={cfg['chosen_k']})", "accent": True},
        {"text": "USD ($ · 2016 rate: ₹67.2)"},
    ],
)

presets = {
    "Custom": None,
    "VIP wealth holder": {
        "Frequency": 1,
        "Monetary": 450.0,
        "AccountBalance": 12000.0,
    },
    "Repeat active customer": {
        "Frequency": 3,
        "Monetary": 220.0,
        "AccountBalance": 3500.0,
    },
    "Near-zero balance": {
        "Frequency": 1,
        "Monetary": 15.0,
        "AccountBalance": 2.0,
    },
}

preset_choice = st.radio("Load an example banking profile", list(presets.keys()), horizontal=True, key="pred_preset")
defaults = presets[preset_choice] or {
    "Frequency": int(max(1, round(cfg["feature_medians"]["Frequency"]))),
    "Monetary": float(cfg["feature_medians"]["Monetary"]),
    "AccountBalance": float(cfg["feature_medians"]["AccountBalance"]),
}

col_in, col_out = st.columns([1.0, 1.3], gap="large")
with col_in:
    with st.form("banking_pred_form"):
        render_html('<div class="sa-panel-title" style="margin-bottom:0.65rem;">Customer behavioral &amp; wealth inputs (USD)</div>')
        frequency = st.number_input("Frequency (transaction count)", min_value=1, max_value=100, value=int(defaults["Frequency"]), step=1)
        monetary = st.number_input("Monetary (total spend in USD $)", min_value=0.01, max_value=500000.0, value=float(defaults["Monetary"]), step=10.0, format="%.2f")
        balance = st.number_input("Account Balance (USD $)", min_value=0.0, max_value=10000000.0, value=float(defaults["AccountBalance"]), step=50.0, format="%.2f")
        st.caption(f"Derived Avg Transaction: **${monetary / max(frequency, 1):,.2f}** per transaction")
        st.form_submit_button("Predict banking segment", type="primary", width="stretch")

payload = {
    "Frequency": float(frequency),
    "Monetary": float(monetary),
    "AccountBalance": float(balance),
}

with col_out:
    try:
        result = predict_customer_segment(payload, model=model, scaler=scaler, feature_config=cfg)
    except ValueError as exc:
        st.error(f"Invalid input: {exc}")
        st.stop()

    seg_name = result["segment"]
    seg_color = result["color"]

    hl, hr = st.columns([1.85, 0.85], gap="small")
    with hl:
        render_html(
            f"""
            <div class="sa-hero" style="border-left:4px solid {seg_color};margin-bottom:0.8rem;min-height:198px;display:flex;flex-direction:column;justify-content:center;">
                <div>
                    <span class="sa-chip sa-chip-violet">Cluster {result['cluster_id']}</span>
                    <span class="sa-chip" style="margin-left:0.35rem;">Distance {result['distance_to_centroid']:.2f}</span>
                </div>
                <div class="sa-hero-title" style="color:{seg_color};">{seg_name}</div>
                <p class="sa-body">{result['description']}</p>
            </div>
            """
        )
    with hr:
        ring_html = svg_ring_gauge(
            result["confidence_pct"],
            "Segment Affinity",
            f"{result['confidence_pct']:.0f}%",
            seg_color,
            "Centroid proximity",
            size=92,
        )
        render_html(
            ring_html.replace(
                'class="sa-kpi" style="text-align:center;padding:1rem 0.75rem;"',
                'class="sa-kpi" style="text-align:center;padding:1rem 0.75rem;min-height:198px;justify-content:center;align-items:center;"',
            )
        )

    aff_df = pd.DataFrame(result["all_segment_distances"]).sort_values("affinity_pct", ascending=True)
    fig_aff = go.Figure(
        go.Bar(
            x=aff_df["affinity_pct"],
            y=aff_df["segment"],
            orientation="h",
            marker=dict(color=[SEGMENT_COLORS.get(s, "#7C5CFF") for s in aff_df["segment"]]),
            text=[f"{v:.1f}%" for v in aff_df["affinity_pct"]],
            textposition="outside",
            textfont=dict(color="#E2E8F0"),
            customdata=aff_df["distance"],
            hovertemplate="<b>%{y}</b><br>Affinity: %{x:.1f}%<br>Scaled distance: %{customdata:.3f}<extra></extra>",
        )
    )
    fig_aff.update_xaxes(title="Relative affinity (%)", range=[0, max(aff_df["affinity_pct"]) * 1.26 + 5])
    fig_aff.update_yaxes(title="")
    style_plotly(fig_aff, height=265, title="Affinity Across All Segment Centroids")
    st.plotly_chart(fig_aff, width="stretch")

# Full-width balanced row: Playbook + Benchmark glass card (equal height, all 4 columns visible!)
render_section(f"Recommendations & benchmark for {seg_name}", "target")
pb_col, bm_col = st.columns([1.0, 1.18], gap="medium")
with pb_col:
    render_html(
        f"""
        <div class="sa-panel" style="min-height:282px;border-left:3px solid {seg_color};margin-bottom:0.85rem;">
            <div class="sa-panel-title">Recommended banking playbook</div>
            <div class="sa-panel-desc" style="margin-bottom:0.55rem;"><strong>Strategy:</strong> {result['strategy']}</div>
            <ul class="sa-list" style="margin-top:0.35rem;">{''.join(f'<li>{a}</li>' for a in result['actions'])}</ul>
        </div>
        """
    )

with bm_col:
    prof = result["profile"]
    bench_rows = [
        ("Frequency (tx)", f"{payload['Frequency']:.0f}", f"{prof['frequency_mean']:.2f} (mean)", f"{cfg['feature_means']['Frequency']:.2f} (mean)"),
        ("Monetary ($ USD)", f"${payload['Monetary']:,.2f}", f"${prof['monetary_median']:,.2f}", f"${cfg['feature_medians']['Monetary']:,.2f}"),
        ("Account Balance ($)", f"${payload['AccountBalance']:,.2f}", f"${prof['balance_median']:,.2f}", f"${cfg['feature_medians']['AccountBalance']:,.2f}"),
        ("Avg Transaction (est.)", f"${payload['Monetary']/max(payload['Frequency'],1):,.2f}", f"${prof['avg_tx_median']:,.2f}", "—"),
    ]
    rows_html = "".join(
        f"<tr><td><strong>{f}</strong></td><td class='num' style='color:#F8FAFC;font-weight:600;'>{e}</td>"
        f"<td class='num' style='color:{seg_color};'>{s}</td><td class='num muted'>{g}</td></tr>"
        for f, e, s, g in bench_rows
    )
    render_html(
        f"""
        <div class="sa-panel" style="min-height:282px;margin-bottom:0.85rem;">
            <div class="sa-panel-title">Input vs. segment benchmark</div>
            <div class="sa-panel-desc" style="margin-bottom:0.35rem;">Compares entered metrics against <strong>{seg_name}</strong> and the global population.</div>
            <table class="sa-table">
                <thead><tr><th>Feature</th><th class="num">Entered</th><th class="num">Segment Median</th><th class="num">Global</th></tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        """
    )

with st.expander("Batch CSV Scoring", expanded=False):
    st.caption("Upload a CSV with columns: `Frequency`, `Monetary`, `AccountBalance` (in USD $).")
    up_csv = st.file_uploader("Upload customer CSV", type=["csv"], key="pred_batch_csv")
    if up_csv is not None:
        try:
            in_df = pd.read_csv(up_csv)
            scored = predict_batch(in_df, model=model, scaler=scaler, feature_config=cfg)
            st.success(f"Scored {len(scored):,} accounts successfully.")
            st.dataframe(scored.head(30), width="stretch", hide_index=True)
            st.download_button(
                "Download scored CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="segmentai_banking_predictions.csv",
                mime="text/csv",
                width="stretch",
            )
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")
