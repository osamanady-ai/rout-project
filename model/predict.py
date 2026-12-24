"""Compatibility inference module implementing inference(data)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from src.prediction import load_artifacts, predict_batch, predict_customer_segment


def inference(data: Dict[str, Any] | pd.DataFrame) -> Dict[str, Any] | pd.DataFrame:
    """Run customer segment inference on a single dict or a DataFrame."""
    model, scaler, feature_config = load_artifacts()
    if isinstance(data, pd.DataFrame):
        return predict_batch(data, model=model, scaler=scaler, feature_config=feature_config)
    if isinstance(data, dict):
        return predict_customer_segment(
            data, model=model, scaler=scaler, feature_config=feature_config
        )
    raise TypeError(f"Expected dict or pandas DataFrame, got {type(data).__name__}.")


__all__ = ["inference", "load_artifacts"]
