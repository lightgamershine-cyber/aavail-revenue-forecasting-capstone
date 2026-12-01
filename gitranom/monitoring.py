import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_MONITOR_DIR = os.environ.get("AAVAIL_MONITOR_DIR", "monitoring_logs")


def record_prediction_metrics(
    country: str,
    predicted_revenue: float,
    latency_ms: float,
    model_version: str,
    monitor_dir: Optional[str] = None,
) -> Dict[str, Any]:
    target_dir = Path(monitor_dir or os.environ.get("AAVAIL_MONITOR_DIR", DEFAULT_MONITOR_DIR))
    target_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = target_dir / "prediction_metrics.jsonl"

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "country": country,
        "predicted_revenue": round(float(predicted_revenue), 4),
        "latency_ms": round(float(latency_ms), 3),
        "model_version": model_version,
    }
    with metrics_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def get_performance_summary(monitor_dir: Optional[str] = None) -> Dict[str, Any]:
    target_dir = Path(monitor_dir or os.environ.get("AAVAIL_MONITOR_DIR", DEFAULT_MONITOR_DIR))
    metrics_file = target_dir / "prediction_metrics.jsonl"
    if not metrics_file.exists():
        return {"total_predictions": 0, "avg_latency_ms": 0.0, "avg_predicted_revenue": 0.0}

    rows = []
    for line in metrics_file.read_text(encoding="utf-8").strip().splitlines():
        if line.strip():
            rows.append(json.loads(line))

    if not rows:
        return {"total_predictions": 0, "avg_latency_ms": 0.0, "avg_predicted_revenue": 0.0}

    count = len(rows)
    avg_latency = sum(r.get("latency_ms", 0.0) for r in rows) / count
    avg_rev = sum(r.get("predicted_revenue", 0.0) for r in rows) / count
    return {
        "total_predictions": count,
        "avg_latency_ms": round(avg_latency, 3),
        "avg_predicted_revenue": round(avg_rev, 4),
    }