import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ingestion import aggregate_daily_revenue, ingest_data
from monitoring import record_prediction_metrics

DEFAULT_MODEL_DIR = os.environ.get("AAVAIL_MODEL_DIR", "models")
MODEL_VERSION = "v1.0.0"


def _build_features(agg_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    if agg_df.empty:
        return np.empty((0, 5)), np.empty((0,))

    rev = agg_df["revenue"].to_numpy(dtype=float)
    views = agg_df["views"].to_numpy(dtype=float)
    purchases = agg_df["purchases"].to_numpy(dtype=float)
    month = agg_df["month"].to_numpy(dtype=float)
    dow = agg_df["date"].dt.dayofweek.to_numpy(dtype=float)

    lag_1 = np.concatenate([[rev[0]], rev[:-1]])
    roll_7 = pd.Series(rev).rolling(window=7, min_periods=1).mean().to_numpy()

    X = np.column_stack([lag_1, roll_7, views, purchases, month + dow * 0.1])
    y = rev
    return X, y


def _candidate_models() -> Dict[str, Any]:
    return {
        "ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "random_forest": RandomForestRegressor(n_estimators=50, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=50, random_state=42),
    }


def train_model(
    data_dir: Union[str, Path],
    model_dir: Optional[str] = None,
    country: str = "all",
) -> Dict[str, Any]:
    """Train baseline and candidate models on ingested revenue data and save best model."""
    target_model_dir = Path(model_dir or os.environ.get("AAVAIL_MODEL_DIR", DEFAULT_MODEL_DIR))
    target_model_dir.mkdir(parents=True, exist_ok=True)

    raw_df = ingest_data(data_dir)
    agg_df = aggregate_daily_revenue(raw_df, country=country)
    if len(agg_df) < 2:
        raise ValueError(f"Not enough aggregated rows to train for country='{country}'")

    X, y = _build_features(agg_df)

    # Naive baseline: predict previous day's revenue (lag_1)
    baseline_pred = X[:, 0]
    baseline_rmse = float(root_mean_squared_error(y, baseline_pred))
    baseline_mae = float(mean_absolute_error(y, baseline_pred))

    results: Dict[str, Dict[str, float]] = {
        "baseline_lag1": {"rmse": round(baseline_rmse, 4), "mae": round(baseline_mae, 4)}
    }

    best_name = None
    best_rmse = float("inf")
    best_estimator = None

    for name, estimator in _candidate_models().items():
        estimator.fit(X, y)
        preds = estimator.predict(X)
        rmse = float(root_mean_squared_error(y, preds))
        mae = float(mean_absolute_error(y, preds))
        results[name] = {"rmse": round(rmse, 4), "mae": round(mae, 4)}
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_estimator = estimator

    safe_key = country.strip().lower().replace(" ", "_") if country else "all"
    artifact_path = target_model_dir / f"model_{safe_key}.joblib"
    bundle = {
        "estimator": best_estimator,
        "model_name": best_name,
        "model_version": MODEL_VERSION,
        "country": country,
        "metrics": results,
        "last_revenue": float(y[-1]),
        "avg_views": float(agg_df["views"].mean()),
        "avg_purchases": float(agg_df["purchases"].mean()),
    }
    joblib.dump(bundle, artifact_path)

    return {
        "country": country,
        "selected_model": best_name,
        "artifact_path": str(artifact_path),
        "metrics": results,
    }


def predict_revenue(
    country: str,
    year: Union[int, str],
    month: Union[int, str],
    day: Union[int, str],
    model_dir: Optional[str] = None,
    monitor_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Predict revenue for a single country or 'all' countries combined."""
    start_ts = time.perf_counter()
    target_model_dir = Path(model_dir or os.environ.get("AAVAIL_MODEL_DIR", DEFAULT_MODEL_DIR))
    safe_key = country.strip().lower().replace(" ", "_") if country else "all"
    artifact_path = target_model_dir / f"model_{safe_key}.joblib"

    # Fallback to 'all' model if a specific country artifact has not been trained separately
    if not artifact_path.exists():
        fallback_path = target_model_dir / "model_all.joblib"
        if not fallback_path.exists():
            raise FileNotFoundError(f"No trained model artifact found at {artifact_path}")
        artifact_path = fallback_path

    bundle = joblib.load(artifact_path)
    estimator = bundle["estimator"]

    dt = pd.Timestamp(year=int(year), month=int(month), day=int(day))
    lag_1 = float(bundle.get("last_revenue", 100.0))
    roll_7 = lag_1
    views = float(bundle.get("avg_views", 10.0))
    purchases = float(bundle.get("avg_purchases", 5.0))
    feat_season = float(dt.month + dt.dayofweek * 0.1)

    X_pred = np.array([[lag_1, roll_7, views, purchases, feat_season]], dtype=float)
    pred_value = float(estimator.predict(X_pred)[0])
    pred_value = max(0.0, pred_value)

    latency_ms = (time.perf_counter() - start_ts) * 1000.0
    record_prediction_metrics(
        country=country,
        predicted_revenue=pred_value,
        latency_ms=latency_ms,
        model_version=bundle.get("model_version", MODEL_VERSION),
        monitor_dir=monitor_dir,
    )

    return {
        "country": country,
        "date": dt.strftime("%Y-%m-%d"),
        "predicted_revenue": round(pred_value, 4),
        "model_name": bundle.get("model_name", "unknown"),
        "model_version": bundle.get("model_version", MODEL_VERSION),
        "latency_ms": round(latency_ms, 3),
    }