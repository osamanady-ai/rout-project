"""Model artifact loading and banking customer segment prediction/inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import MODEL_FEATURES, transform_features


DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_artifacts(models_dir: str | Path = DEFAULT_MODELS_DIR) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load the saved K-Means model, fitted scaler, and feature configuration."""
    models_path = Path(models_dir)
    model_file = models_path / "kmeans_model.pkl"
    scaler_file = models_path / "scaler.pkl"
    config_file = models_path / "feature_config.pkl"

    for fp in (model_file, scaler_file, config_file):
        if not fp.exists():
            raise FileNotFoundError(
                f"Required model artifact missing: '{fp}'. "
                "Run `python -m src.train_pipeline` to generate artifacts."
            )

    return joblib.load(model_file), joblib.load(scaler_file), joblib.load(config_file)


def validate_customer_input(customer_data: Dict[str, Any], features: list[str] = MODEL_FEATURES) -> Dict[str, float]:
    """Validate and coerce customer feature dictionary for safe inference."""
    cleaned: Dict[str, float] = {}
    for feat in features:
        if feat not in customer_data:
            raise ValueError(f"Missing required input feature: '{feat}'.")
        try:
            val = float(customer_data[feat])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{feat}' must be numeric, got {customer_data[feat]!r}.") from exc
        if np.isnan(val) or np.isinf(val):
            raise ValueError(f"Feature '{feat}' must be finite, got {val}.")
        if val < 0:
            raise ValueError(f"Feature '{feat}' cannot be negative, got {val}.")
        if feat == "Frequency" and val < 1:
            raise ValueError("Frequency must be at least 1 transaction.")
        cleaned[feat] = val
    return cleaned


def predict_customer_segment(
    customer_data: Dict[str, Any],
    model: Any | None = None,
    scaler: Any | None = None,
    feature_config: Dict[str, Any] | None = None,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> Dict[str, Any]:
    """Predict a single customer's segment with centroid-distance affinity scores."""
    if model is None or scaler is None or feature_config is None:
        model, scaler, feature_config = load_artifacts(models_dir)

    features = feature_config.get("features", MODEL_FEATURES)
    validated = validate_customer_input(customer_data, features=features)
    input_df = pd.DataFrame([validated])[features]

    X_scaled = transform_features(input_df, scaler, feature_config)
    cluster_id = int(model.predict(X_scaled)[0])

    centers = model.cluster_centers_
    distances = np.linalg.norm(centers - X_scaled[0], axis=1)
    temp = float(np.median(distances)) if np.median(distances) > 0 else 1.0
    logits = -distances / max(temp * 0.5, 1e-6)
    logits -= logits.max()
    exp_logits = np.exp(logits)
    affinities = exp_logits / exp_logits.sum()

    c2s = {int(k): v for k, v in feature_config["cluster_to_segment"].items()}
    segment_profiles = feature_config["segment_profiles"]
    segment_name = c2s[cluster_id]
    profile = segment_profiles[segment_name]

    ranked = sorted(
        [
            {
                "segment": c2s[i],
                "cluster_id": i,
                "distance": round(float(distances[i]), 3),
                "affinity_pct": round(float(affinities[i]) * 100, 1),
            }
            for i in range(len(distances))
        ],
        key=lambda item: item["distance"],
    )

    return {
        "cluster_id": cluster_id,
        "segment": segment_name,
        "color": profile["color"],
        "confidence_pct": round(float(affinities[cluster_id]) * 100, 1),
        "distance_to_centroid": round(float(distances[cluster_id]), 3),
        "description": profile["description"],
        "strategy": profile["strategy"],
        "actions": profile["actions"],
        "profile": profile,
        "all_segment_distances": ranked,
        "input_features": validated,
    }


def predict_batch(
    customers_df: pd.DataFrame,
    model: Any | None = None,
    scaler: Any | None = None,
    feature_config: Dict[str, Any] | None = None,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> pd.DataFrame:
    """Predict segments for a DataFrame of customers."""
    if model is None or scaler is None or feature_config is None:
        model, scaler, feature_config = load_artifacts(models_dir)

    X_scaled = transform_features(customers_df, scaler, feature_config)
    cluster_ids = model.predict(X_scaled)
    c2s = {int(k): v for k, v in feature_config["cluster_to_segment"].items()}

    out = customers_df.copy()
    out["Cluster"] = cluster_ids.astype(int)
    out["Segment"] = [c2s[int(c)] for c in cluster_ids]
    return out
