"""Customer-level banking RFM + Wealth feature engineering and scaling pipeline."""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler


# Core clustering & inference features selected empirically for highest separation & visual clarity
# (PCA 2D explains ~79.1% variance; DB < 0.88; Silhouette ~0.38 at k=4 vs 0.27 with noisy Recency)
MODEL_FEATURES: List[str] = [
    "Frequency",
    "Monetary",
    "AccountBalance",
]

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "Frequency": "Total count of completed banking transactions in the observation window (repeat vs. single-tx).",
    "Monetary": "Cumulative transaction spend across all completed transactions (USD $ equiv., 2016 rate: 1 USD = ₹67.2).",
    "AccountBalance": "Customer's latest recorded account balance (USD $ equiv., 2016 rate: 1 USD = ₹67.2).",
    "Recency": "Days since most recent transaction (kept for descriptive profiling & explorer view).",
    "AvgTransactionAmount": "Average spend per transaction (Monetary / Frequency, kept for profiling).",
    "CustomerAge": "Estimated customer age in 2016 after fixing 2-digit year pivot and excluding sentinel 1/1/1800 dates.",
    "SpendToBalanceRatio": "Ratio of total spend to account balance, signaling high utilization vs. net savers.",
}


def build_customer_features(
    clean_df: pd.DataFrame,
    snapshot_date: pd.Timestamp | None = None,
) -> Tuple[pd.DataFrame, pd.Timestamp]:
    """Aggregate 1M+ banking transactions into customer-level RFM & wealth profiles."""
    if snapshot_date is None:
        snapshot_date = clean_df["TransactionDate"].max() + timedelta(days=1)

    # Sort once by date & time so 'last' gives the customer's most recent balance/location/gender
    ordered = clean_df.sort_values(["TransactionDate", "TransactionTime"], kind="mergesort")

    cust_df = (
        ordered.groupby("CustomerID", sort=False)
        .agg(
            LastTransactionDate=("TransactionDate", "max"),
            FirstTransactionDate=("TransactionDate", "min"),
            Frequency=("TransactionID", "count"),
            Monetary=("TransactionAmount", "sum"),
            AvgTransactionAmount=("TransactionAmount", "mean"),
            AccountBalance=("CustAccountBalance", "last"),
            MaxAccountBalance=("CustAccountBalance", "max"),
            AvgHour=("TransactionHour", "mean"),
            CustomerAge=("CustomerAge", "last"),
            CustGender=("CustGender", "last"),
            CustLocation=("CustLocation", "last"),
        )
        .reset_index()
    )

    cust_df["Recency"] = (snapshot_date - cust_df["LastTransactionDate"]).dt.days.astype(np.int32)
    cust_df["TxSpanDays"] = (
        cust_df["LastTransactionDate"] - cust_df["FirstTransactionDate"]
    ).dt.days.astype(np.int32)
    cust_df["SpendToBalanceRatio"] = np.where(
        cust_df["AccountBalance"] > 0,
        (cust_df["Monetary"] / cust_df["AccountBalance"]).clip(0, 100),
        np.nan,
    )

    # Compact numeric types for fast Parquet & low memory footprint
    cust_df["Frequency"] = cust_df["Frequency"].astype(np.int32)
    for col in ("Monetary", "AvgTransactionAmount", "AccountBalance", "MaxAccountBalance", "AvgHour", "SpendToBalanceRatio"):
        cust_df[col] = cust_df[col].round(2).astype(np.float64)
    cust_df["CustomerAge"] = cust_df["CustomerAge"].round(0).astype("Float32")
    cust_df["FirstTransactionDate"] = cust_df["FirstTransactionDate"].dt.strftime("%Y-%m-%d")
    cust_df["LastTransactionDate"] = cust_df["LastTransactionDate"].dt.strftime("%Y-%m-%d")

    col_order = [
        "CustomerID",
        "CustGender",
        "CustomerAge",
        "CustLocation",
        "Recency",
        "Frequency",
        "Monetary",
        "AvgTransactionAmount",
        "AccountBalance",
        "MaxAccountBalance",
        "SpendToBalanceRatio",
        "AvgHour",
        "TxSpanDays",
        "FirstTransactionDate",
        "LastTransactionDate",
    ]
    return cust_df[col_order], snapshot_date


def compute_skewness_report(
    customer_df: pd.DataFrame,
    features: List[str] = MODEL_FEATURES,
) -> Dict[str, Dict[str, float]]:
    """Compare raw vs log1p skewness for the modeling features."""
    report = {}
    for col in features:
        vals = customer_df[col].astype(float)
        raw_skew = float(vals.skew())
        log_skew = float(pd.Series(np.log1p(np.clip(vals.values, 0.0, None))).skew())
        report[col] = {
            "raw_skew": round(raw_skew, 3),
            "log1p_skew": round(log_skew, 3),
        }
    return report


def fit_feature_preprocessor(
    customer_df: pd.DataFrame,
    features: List[str] = MODEL_FEATURES,
    use_log1p: bool = True,
    clip_quantiles: Tuple[float, float] | None = (0.01, 0.99),
    scaler_type: str = "standard",
) -> Tuple[np.ndarray, Any, Dict[str, Any]]:
    """Fit clipping bounds, optional log1p transform, and scaler on customer features."""
    X = customer_df[features].astype(np.float64).copy()

    clip_bounds: Dict[str, Tuple[float, float]] = {}
    if clip_quantiles is not None:
        q_low, q_high = clip_quantiles
        for col in features:
            low_val = float(X[col].quantile(q_low))
            high_val = float(X[col].quantile(q_high))
            clip_bounds[col] = (round(low_val, 4), round(high_val, 4))
            X[col] = X[col].clip(lower=low_val, upper=high_val)

    if use_log1p:
        for col in features:
            X[col] = np.log1p(np.clip(X[col].values, 0.0, None))

    if scaler_type == "robust":
        scaler = RobustScaler()
    elif scaler_type == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError(f"Unsupported scaler_type: {scaler_type}")

    X_scaled = scaler.fit_transform(X.values)

    transform_config: Dict[str, Any] = {
        "features": list(features),
        "use_log1p": use_log1p,
        "clip_quantiles": list(clip_quantiles) if clip_quantiles is not None else None,
        "clip_bounds": clip_bounds,
        "scaler_type": scaler_type,
        "feature_medians": {col: round(float(customer_df[col].median()), 2) for col in features},
        "feature_means": {col: round(float(customer_df[col].mean()), 2) for col in features},
        "feature_stds": {col: round(float(customer_df[col].std()), 2) for col in features},
        "feature_mins": {col: round(float(customer_df[col].min()), 2) for col in features},
        "feature_maxs": {col: round(float(customer_df[col].max()), 2) for col in features},
    }
    return X_scaled, scaler, transform_config


def transform_features(
    df: pd.DataFrame,
    scaler: Any,
    transform_config: Dict[str, Any],
) -> np.ndarray:
    """Apply saved clipping bounds, log1p transform, and scaler identically at inference."""
    features = transform_config["features"]
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required features for preprocessing: {missing}")

    X = df[features].astype(np.float64).copy()
    clip_bounds = transform_config.get("clip_bounds") or {}
    for col in features:
        if col in clip_bounds:
            low_val, high_val = clip_bounds[col]
            X[col] = X[col].clip(lower=low_val, upper=high_val)
        if transform_config.get("use_log1p", True):
            X[col] = np.log1p(np.clip(X[col].values, 0.0, None))

    return scaler.transform(X.values)
