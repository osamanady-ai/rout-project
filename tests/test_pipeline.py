"""Automated tests for the Banking Customer Segmentation ML & SaaS pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.predict import inference
from src.analytics_service import (
    build_executive_report,
    compute_customer_percentiles,
    compute_pareto_curve,
    compute_weekly_trend_summary,
    derive_business_insights,
    filter_and_sort_customers,
)
from src.feature_engineering import MODEL_FEATURES, transform_features
from src.prediction import load_artifacts, predict_batch, predict_customer_segment, validate_customer_input
from src.preprocessing import clean_transactions, inspect_data_quality, load_raw_data

MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def test_raw_banking_data_loads_and_cleans():
    df_raw, encoding, path = load_raw_data()
    assert path.name == "bank_transactions.csv"
    assert not df_raw.empty
    quality = inspect_data_quality(df_raw.head(2000))
    assert quality["shape"][0] == 2000

    clean_df, audit = clean_transactions(df_raw.head(1000).copy(), source_file="sample", encoding_used=encoding)
    assert len(clean_df) > 0
    assert clean_df["CustAccountBalance"].isna().sum() == 0
    assert (clean_df["TransactionAmount"] > 0).all()
    assert (clean_df["CustAccountBalance"] >= 0).all()
    assert audit.clean_rows == len(clean_df)


def test_artifacts_exist_and_load():
    for fname in ("kmeans_model.pkl", "scaler.pkl", "feature_config.pkl"):
        assert (MODELS_DIR / fname).exists(), f"Missing {fname}"

    model, scaler, cfg = load_artifacts(MODELS_DIR)
    assert hasattr(model, "predict")
    assert hasattr(scaler, "transform")
    assert cfg["features"] == MODEL_FEATURES
    assert cfg["dataset_type"] == "banking"
    assert cfg["currency_code"] == "USD"
    assert cfg["chosen_k"] >= 3
    assert len(cfg["cluster_to_segment"]) == cfg["chosen_k"]


def test_processed_summaries_and_parquet():
    for fname in (
        "customers_segmented.parquet",
        "scatter_sample.csv",
        "cleaning_summary.json",
        "eda_summary.json",
        "model_comparison.json",
        "segment_profiles.json",
    ):
        path = PROCESSED_DIR / fname
        assert path.exists(), f"Missing {fname}"

    sample = pd.read_csv(PROCESSED_DIR / "scatter_sample.csv")
    assert set(MODEL_FEATURES).issubset(sample.columns)
    assert sample["Segment"].isna().sum() == 0

    full = pd.read_parquet(PROCESSED_DIR / "customers_segmented.parquet")
    assert len(full) > 500000


def test_single_and_batch_predictions():
    vip_input = {
        "Frequency": 1,
        "Monetary": 450.0,
        "AccountBalance": 12000.0,
    }
    res = predict_customer_segment(vip_input)
    assert res["segment"] in ("VIP Wealth Customers", "Repeat Active Customers")
    assert 0 <= res["confidence_pct"] <= 100

    low_input = {
        "Frequency": 1,
        "Monetary": 15.0,
        "AccountBalance": 2.0,
    }
    res_low = inference(low_input)
    assert isinstance(res_low, dict)
    assert res_low["segment"] in ("Near-Zero Balance", "Low-Spend Inactive", "Core Everyday Customers")

    with pytest.raises(ValueError):
        validate_customer_input({**vip_input, "Frequency": 0})
    with pytest.raises(ValueError):
        validate_customer_input({**vip_input, "AccountBalance": -1})
    with pytest.raises(ValueError):
        validate_customer_input({"Frequency": 1})

    model, scaler, cfg = load_artifacts(MODELS_DIR)
    batch_df = pd.DataFrame([vip_input, low_input])
    X_sc = transform_features(batch_df, scaler, cfg)
    assert X_sc.shape == (2, len(MODEL_FEATURES))
    scored = predict_batch(batch_df, model=model, scaler=scaler, feature_config=cfg)
    assert scored["Segment"].notna().all()


def test_analytics_service_banking():
    eda = json.loads((PROCESSED_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    cleaning = json.loads((PROCESSED_DIR / "cleaning_summary.json").read_text(encoding="utf-8"))["audit"]
    profiles = json.loads((PROCESSED_DIR / "segment_profiles.json").read_text(encoding="utf-8"))
    sample = pd.read_csv(PROCESSED_DIR / "scatter_sample.csv")
    sample["CustomerID"] = sample["CustomerID"].astype(str)
    _, _, cfg = load_artifacts(MODELS_DIR)

    weekly = compute_weekly_trend_summary(eda["daily_trends"])
    assert weekly["available"] is True

    top_id = sample.sort_values("AccountBalance", ascending=False)["CustomerID"].iloc[0]
    found = filter_and_sort_customers(sample, search_query=top_id)
    assert not found.empty and found.iloc[0]["CustomerID"] == top_id

    pcts = compute_customer_percentiles(sample, sample.iloc[0])
    assert all(0.0 <= v <= 100.0 for v in pcts.values())

    pareto = compute_pareto_curve(sample, value_col="AccountBalance")
    assert not pareto.empty and pareto["ValuePct"].iloc[-1] <= 100.1

    insights = derive_business_insights(eda, profiles, weekly)
    assert len(insights) >= 3

    report = build_executive_report(cfg, cleaning, eda, profiles, weekly, list(profiles.keys()))
    assert "SegmentAI" in report and "bank_transactions.csv" in report
