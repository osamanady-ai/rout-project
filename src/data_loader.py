"""Cached data and model loaders shared across all Streamlit pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from src.prediction import load_artifacts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def _ensure_artifacts_exist() -> None:
    required = [
        PROCESSED_DIR / "customers_segmented.parquet",
        PROCESSED_DIR / "scatter_sample.csv",
        PROCESSED_DIR / "eda_summary.json",
        PROCESSED_DIR / "cleaning_summary.json",
        PROCESSED_DIR / "model_comparison.json",
        PROCESSED_DIR / "segment_profiles.json",
        MODELS_DIR / "kmeans_model.pkl",
        MODELS_DIR / "scaler.pkl",
        MODELS_DIR / "feature_config.pkl",
    ]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.exists()]
    if missing:
        st.error(
            "Required trained artifacts are missing. Run `python -m src.train_pipeline` "
            f"to generate them.\n\nMissing files: {', '.join(missing)}"
        )
        st.stop()


@st.cache_data(show_spinner=False)
def load_customers_data() -> pd.DataFrame:
    """Load the full segmented banking customer base from compact Parquet."""
    _ensure_artifacts_exist()
    df = pd.read_parquet(PROCESSED_DIR / "customers_segmented.parquet")
    df["CustomerID"] = df["CustomerID"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_scatter_sample() -> pd.DataFrame:
    """Load the stratified 6,000-customer sample for silky-smooth interactive Plotly visuals."""
    _ensure_artifacts_exist()
    df = pd.read_csv(PROCESSED_DIR / "scatter_sample.csv")
    df["CustomerID"] = df["CustomerID"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_eda_summary() -> Dict[str, Any]:
    _ensure_artifacts_exist()
    return json.loads((PROCESSED_DIR / "eda_summary.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_cleaning_summary() -> Dict[str, Any]:
    _ensure_artifacts_exist()
    return json.loads((PROCESSED_DIR / "cleaning_summary.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_comparison() -> Dict[str, Any]:
    _ensure_artifacts_exist()
    return json.loads((PROCESSED_DIR / "model_comparison.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_segment_profiles() -> Dict[str, Dict[str, Any]]:
    _ensure_artifacts_exist()
    return json.loads((PROCESSED_DIR / "segment_profiles.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> Tuple[Any, Any, Dict[str, Any]]:
    _ensure_artifacts_exist()
    return load_artifacts(MODELS_DIR)


def get_sidebar_metadata() -> Dict[str, Any]:
    _, _, cfg = load_model_bundle()
    return {
        "model_type": "K-Means",
        "chosen_k": cfg["chosen_k"],
        "silhouette": cfg["final_metrics"]["silhouette"],
        "total_customers": cfg["total_customers_trained"],
        "snapshot_date": cfg["snapshot_date"],
    }
