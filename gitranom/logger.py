import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_LOG_DIR = os.environ.get("AAVAIL_LOG_DIR", "logs")


def get_logger(log_dir: Optional[str] = None, name: str = "aavail_workflow") -> logging.Logger:
    target_dir = Path(log_dir or os.environ.get("AAVAIL_LOG_DIR", DEFAULT_LOG_DIR))
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / "aavail_service.log"

    logger = logging.getLogger(f"{name}:{log_file.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.FileHandler(log_file, encoding="utf-8")
        formatter = logging.Formatter("%(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def log_event(
    event_type: str,
    payload: Dict[str, Any],
    log_dir: Optional[str] = None,
) -> Dict[str, Any]:
    logger = get_logger(log_dir=log_dir)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "payload": payload,
    }
    serialized = json.dumps(record)
    logger.info(serialized)
    for h in logger.handlers:
        h.flush()
    return record


def read_logs(log_dir: Optional[str] = None, limit: int = 100) -> list[Dict[str, Any]]:
    target_dir = Path(log_dir or os.environ.get("AAVAIL_LOG_DIR", DEFAULT_LOG_DIR))
    log_file = target_dir / "aavail_service.log"
    if not log_file.exists():
        return []
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    parsed = []
    for line in lines[-limit:]:
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            parsed.append({"raw": line})
    return parsed