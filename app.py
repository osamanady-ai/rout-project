"""SegmentAI — AI-Powered Customer Segmentation SaaS Platform entry point.

Uses Streamlit's `st.navigation()` for a clean, grouped SaaS sidebar and
loads the shared dark design system and cached ML artifacts once.
"""

from __future__ import annotations

import streamlit as st

from src.data_loader import get_sidebar_metadata
from src.ui_theme import apply_theme, render_sidebar_brand, render_sidebar_status

st.set_page_config(
    page_title="SegmentAI",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme("SegmentAI")
render_sidebar_brand()

nav = st.navigation(
    {
        "Analytics": [
            st.Page("pages/1_Overview.py", title="Overview Dashboard", icon=":material/dashboard:", default=True),
            st.Page("pages/2_Segmentation.py", title="Customer Segmentation", icon=":material/scatter_plot:"),
            st.Page("pages/3_Customer_Analysis.py", title="Customer Explorer", icon=":material/manage_search:"),
        ],
        "AI & Strategy": [
            st.Page("pages/4_Customer_Prediction.py", title="AI Prediction Studio", icon=":material/auto_awesome:"),
            st.Page("pages/5_Business_Insights.py", title="Business Intelligence", icon=":material/insights:"),
        ],
        "ML Operations": [
            st.Page("pages/6_Model_Performance.py", title="Model Performance", icon=":material/query_stats:"),
            st.Page("pages/7_Pipeline_Manager.py", title="Pipeline Manager", icon=":material/tune:"),
        ],
    }
)

try:
    render_sidebar_status(get_sidebar_metadata())
except Exception:
    pass

nav.run()
