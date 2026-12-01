import json
from pathlib import Path
from typing import Union
import pandas as pd

REQUIRED_COLUMNS = [
    "country",
    "customer_id",
    "invoice",
    "price",
    "stream_id",
    "times_viewed",
    "year",
    "month",
    "day",
]


def ingest_data(data_dir: Union[str, Path]) -> pd.DataFrame:
    """Load JSON or CSV transaction files from a directory and normalize columns."""
    path = Path(data_dir)
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {path}")

    frames = []
    for file_path in sorted(path.iterdir()):
        if file_path.suffix.lower() == ".json":
            with file_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                raw = [raw]
            frames.append(pd.DataFrame(raw))
        elif file_path.suffix.lower() == ".csv":
            frames.append(pd.read_csv(file_path))

    if not frames:
        raise ValueError(f"No .json or .csv files found in {path}")

    df = pd.concat(frames, ignore_index=True)

    if "StreamID" in df.columns and "stream_id" not in df.columns:
        df = df.rename(columns={"StreamID": "stream_id"})
    if "TimesViewed" in df.columns and "times_viewed" not in df.columns:
        df = df.rename(columns={"TimesViewed": "times_viewed"})

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    df["times_viewed"] = pd.to_numeric(df["times_viewed"], errors="coerce").fillna(0).astype(int)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)
    df["month"] = pd.to_numeric(df["month"], errors="coerce").fillna(0).astype(int)
    df["day"] = pd.to_numeric(df["day"], errors="coerce").fillna(0).astype(int)
    df["country"] = df["country"].astype(str).str.strip()

    df["date"] = pd.to_datetime(
        dict(year=df["year"], month=df["month"], day=df["day"]),
        errors="coerce",
    )
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def aggregate_daily_revenue(df: pd.DataFrame, country: str = "all") -> pd.DataFrame:
    """Aggregate daily revenue and usage features for a specific country or all countries."""
    if df.empty:
        return pd.DataFrame(columns=["date", "year", "month", "day", "revenue", "views", "purchases"])

    working = df.copy()
    if country and country.strip().lower() != "all":
        target = country.strip().lower()
        working = working[working["country"].str.lower() == target]

    if working.empty:
        return pd.DataFrame(columns=["date", "year", "month", "day", "revenue", "views", "purchases"])

    grouped = (
        working.groupby(["date", "year", "month", "day"], as_index=False)
        .agg(
            revenue=("price", "sum"),
            views=("times_viewed", "sum"),
            purchases=("invoice", "count"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    return grouped