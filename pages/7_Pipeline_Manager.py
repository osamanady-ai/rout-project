"""Pipeline Manager — Retraining, CSV upload & IDM-safe artifact export."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analytics_service import build_executive_report, compute_weekly_trend_summary
from src.data_loader import (
    MODELS_DIR,
    PROCESSED_DIR,
    load_cleaning_summary,
    load_eda_summary,
    load_model_bundle,
    load_model_comparison,
    load_segment_profiles,
)
from src.train_pipeline import run_pipeline
from src.ui_theme import (
    ordered_segments,
    render_html,
    render_section,
    render_topbar,
    svg_ring_gauge,
)

cleaning = load_cleaning_summary()["audit"]
eda = load_eda_summary()
comparison = load_model_comparison()
profiles = load_segment_profiles()
_, _, cfg = load_model_bundle()
seg_order = ordered_segments(list(profiles.keys()))
weekly = compute_weekly_trend_summary(eda["daily_trends"])

render_topbar(
    "Pipeline Manager",
    "Retrain the entire banking ML pipeline directly from the browser on "
    "<code>bank_transactions.csv</code> or an uploaded CSV, tune clustering settings, and export artifacts.",
    badges=[
        {"text": f"Source: {cfg.get('dataset_source', 'bank_transactions.csv')}", "accent": True},
        {"text": f"k = {cfg['chosen_k']} · {len(cfg['features'])} features"},
    ],
)

stages = "".join(
    [
        svg_ring_gauge(100, "Data Load", "OK", "#10B981", f"{cleaning['raw_rows']:,} rows", size=78),
        svg_ring_gauge(cleaning["retention_rate_pct"], "Cleaning", f"{cleaning['retention_rate_pct']:.0f}%", "#38BDF8", f"{cleaning['clean_rows']:,} kept", size=78),
        svg_ring_gauge(100, "Features", str(len(cfg["features"])), "#7C5CFF", ", ".join(cfg["features"]), size=78),
        svg_ring_gauge(100, "Transform", "log1p", "#F59E0B", cfg.get("scaler_type", "standard"), size=78),
        svg_ring_gauge(100, "Compare", "4", "#EC4899", "KM/MB/GMM/DB", size=78),
        svg_ring_gauge(100, "Serving", "Live", "#10B981", "models/*.pkl", size=78),
    ]
)
render_html(f'<div class="sa-ring-grid">{stages}</div>')

left_col, right_col = st.columns([1.25, 1], gap="large")
with left_col:
    render_html(
        """
        <div class="sa-panel">
            <div class="sa-panel-title">Retrain pipeline end-to-end</div>
            <div class="sa-panel-desc">
                Executes cleaning, INR→USD conversion, DOB century fixing, core feature engineering,
                winsorization + log1p scaling, algorithm comparison, model export, and cache refresh.
            </div>
        </div>
        """
    )

    source_mode = st.radio(
        "Data source",
        ["Use local workspace dataset (bank_transactions.csv)", "Upload a new raw banking CSV"],
        key="pm_source",
    )
    uploaded_raw = None
    if source_mode == "Upload a new raw banking CSV":
        uploaded_raw = st.file_uploader("Upload raw banking CSV", type=["csv"], key="pm_upload")

    c1, c2, c3 = st.columns(3)
    with c1:
        k_mode = st.selectbox("Clusters (k)", ["Auto (best of 3–5)", "3", "4", "5", "6"], index=0, key="pm_k")
    with c2:
        scaler_choice = st.selectbox("Feature scaler", ["standard", "robust"], index=0, key="pm_scaler")
    with c3:
        clip_choice = st.selectbox("Outlier clipping", ["1st – 99th pct", "2nd – 98th pct", "None"], index=0, key="pm_clip")

    clip_map = {"1st – 99th pct": (0.01, 0.99), "2nd – 98th pct": (0.02, 0.98), "None": None}
    chosen_k = None if k_mode.startswith("Auto") else int(k_mode)

    if st.button("Run full ML pipeline & retrain", type="primary", width="stretch"):
        temp_path: Path | None = None
        try:
            target_path: str | Path | None = None
            if source_mode == "Upload a new raw banking CSV":
                if uploaded_raw is None:
                    st.warning("Upload a CSV file first or select the local dataset.")
                    st.stop()
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    tmp.write(uploaded_raw.getvalue())
                    temp_path = Path(tmp.name)
                target_path = temp_path

            with st.status("Executing banking ML pipeline...", expanded=True) as status:
                new_cfg = run_pipeline(
                    data_path=target_path,
                    chosen_k=chosen_k,
                    scaler_type=scaler_choice,
                    clip_quantiles=clip_map[clip_choice],
                )
                st.cache_data.clear()
                st.cache_resource.clear()
                status.update(label="Pipeline finished and artifacts refreshed!", state="complete", expanded=False)

            st.success(f"Retrained K-Means (k={new_cfg['chosen_k']}, Silhouette={new_cfg['final_metrics']['silhouette']:.4f}).")
            st.rerun()
        except Exception as exc:
            st.error(f"Pipeline execution failed: {exc}")
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

with right_col:
    render_html(
        """
        <div class="sa-panel">
            <div class="sa-panel-title">Export models &amp; reports</div>
            <div class="sa-panel-desc">
                Select an artifact below and click <strong>Prepare file</strong> to download it on demand
                (prevents browser download managers like IDM from auto-intercepting binary links).
            </div>
        </div>
        """
    )

    export_options = {
        "Executive Report (.md)": ("segmentai_banking_report.md", "text/markdown", None),
        "Scatter Sample (.csv)": ("scatter_sample.csv", "text/csv", PROCESSED_DIR / "scatter_sample.csv"),
        "Cleaning Audit (.json)": ("cleaning_summary.json", "application/json", PROCESSED_DIR / "cleaning_summary.json"),
        "Model Comparison (.json)": ("model_comparison.json", "application/json", PROCESSED_DIR / "model_comparison.json"),
        "K-Means Model (.pkl)": ("kmeans_model.pkl", "application/octet-stream", MODELS_DIR / "kmeans_model.pkl"),
        "Fitted Scaler (.pkl)": ("scaler.pkl", "application/octet-stream", MODELS_DIR / "scaler.pkl"),
        "Feature Config (.pkl)": ("feature_config.pkl", "application/octet-stream", MODELS_DIR / "feature_config.pkl"),
    }
    chosen_export = st.selectbox("Choose artifact to export", list(export_options.keys()), key="pm_export_choice")

    if "pm_ready_export" not in st.session_state:
        st.session_state["pm_ready_export"] = None

    if st.button("Prepare file for download", width="stretch"):
        st.session_state["pm_ready_export"] = chosen_export

    if st.session_state["pm_ready_export"] == chosen_export:
        fname, mime, path = export_options[chosen_export]
        if path is None:
            payload = build_executive_report(cfg, cleaning, eda, profiles, weekly, seg_order).encode("utf-8")
            st.download_button(f"Click to save {fname}", data=payload, file_name=fname, mime=mime, type="primary", width="stretch")
        elif path.exists():
            st.download_button(f"Click to save {fname}", data=path.read_bytes(), file_name=fname, mime=mime, type="primary", width="stretch")
        else:
            st.warning(f"File not found: `{path.name}`.")

render_section("Cleaning audit log", "shield")
audit_df = pd.DataFrame(cleaning["steps"])
audit_df.columns = ["Cleaning Step", "Rows Removed", "Rows Remaining", "Rationale"]
st.dataframe(audit_df, width="stretch", hide_index=True)

render_section("Saved artifact inventory", "database")
inv = [
    {"Folder": p.parent.name, "File": p.name, "Size (KB)": round(p.stat().st_size / 1024, 1)}
    for p in sorted(list(MODELS_DIR.glob("*")) + list(PROCESSED_DIR.glob("*")))
    if p.is_file()
]
st.dataframe(pd.DataFrame(inv), width="stretch", hide_index=True)

with st.expander("Raw model comparison JSON", expanded=False):
    st.code(json.dumps(comparison["comparison_table"], indent=2), language="json")
