"""Data cleaning and feature preprocessing for the Flight Fare Prediction System."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

RAW_TRAIN_PATH = Path("data/raw/Data_Train.xlsx")
RAW_TEST_PATH = Path("data/raw/Test_set.xlsx")
PROCESSED_DIR = Path("data/processed")
PROCESSED_TRAIN_PATH = PROCESSED_DIR / "train_cleaned.csv"
PROCESSED_TEST_PATH = PROCESSED_DIR / "test_cleaned.csv"

STOPS_MAPPING: Dict[str, int] = {
    "non-stop": 0,
    "1 stop": 1,
    "2 stops": 2,
    "3 stops": 3,
    "4 stops": 4,
}

FEATURE_COLUMNS = [
    "Airline",
    "Source",
    "Destination",
    "Additional_Info",
    "Total_Stops_Num",
    "Journey_Day",
    "Journey_Month",
    "Journey_Weekday",
    "Is_Weekend",
    "Dep_Hour",
    "Dep_Min",
    "Arrival_Hour",
    "Arrival_Min",
    "Arrival_Next_Day",
    "Duration_Mins",
]


def parse_duration_to_minutes(duration_str: object) -> float:
    """Convert a duration string like '2h 50m', '19h', or '5m' into total minutes."""
    if pd.isna(duration_str):
        return np.nan
    text = str(duration_str).strip()
    hours_match = re.search(r"(\d+)\s*h", text)
    mins_match = re.search(r"(\d+)\s*m", text)
    hours = int(hours_match.group(1)) if hours_match else 0
    mins = int(mins_match.group(1)) if mins_match else 0
    if not hours_match and not mins_match:
        return np.nan
    return hours * 60 + mins


def parse_total_stops(stops_str: object) -> float:
    """Map Total_Stops text labels ('non-stop', '1 stop', ...) to ordinal integers."""
    if pd.isna(stops_str):
        return np.nan
    cleaned = str(stops_str).strip()
    if cleaned in STOPS_MAPPING:
        return STOPS_MAPPING[cleaned]
    match = re.search(r"(\d+)", cleaned)
    return int(match.group(1)) if match else np.nan


def standardize_text_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and normalize known category inconsistencies on a copy."""
    cleaned = df.copy()
    text_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        cleaned[col] = cleaned[col].where(cleaned[col].isna(), cleaned[col].astype(str).str.strip())

    if "Destination" in cleaned.columns:
        cleaned["Destination"] = cleaned["Destination"].replace({"New Delhi": "Delhi"})

    if "Additional_Info" in cleaned.columns:
        cleaned["Additional_Info"] = cleaned["Additional_Info"].replace({"No Info": "No info"})

    return cleaned


def engineer_features(df: pd.DataFrame, include_target: bool = False) -> pd.DataFrame:
    """Extract clean numeric date, time, duration, and stop features from raw columns."""
    out = standardize_text_categories(df)

    # Parse Date_of_Journey
    journey_dt = pd.to_datetime(out["Date_of_Journey"], format="%d/%m/%Y")
    out["Journey_Day"] = journey_dt.dt.day.astype(int)
    out["Journey_Month"] = journey_dt.dt.month.astype(int)
    out["Journey_Weekday"] = journey_dt.dt.day_of_week.astype(int)
    out["Is_Weekend"] = out["Journey_Weekday"].isin([5, 6]).astype(int)

    # Parse Dep_Time
    dep_dt = pd.to_datetime(out["Dep_Time"], format="%H:%M")
    out["Dep_Hour"] = dep_dt.dt.hour.astype(int)
    out["Dep_Min"] = dep_dt.dt.minute.astype(int)

    # Parse Arrival_Time (may include trailing next-day date like '01:10 22 Mar')
    arrival_tokens = out["Arrival_Time"].astype(str).str.strip()
    out["Arrival_Next_Day"] = arrival_tokens.str.contains(r"\s").astype(int)
    arrival_clock = arrival_tokens.str.split().str[0]
    arr_dt = pd.to_datetime(arrival_clock, format="%H:%M")
    out["Arrival_Hour"] = arr_dt.dt.hour.astype(int)
    out["Arrival_Min"] = arr_dt.dt.minute.astype(int)

    # Parse Duration and Total_Stops
    out["Duration_Mins"] = out["Duration"].apply(parse_duration_to_minutes).astype(int)
    out["Total_Stops_Num"] = out["Total_Stops"].apply(parse_total_stops).astype(int)

    selected_cols = list(FEATURE_COLUMNS)
    if include_target and "Price" in out.columns:
        selected_cols.append("Price")

    return out[selected_cols].reset_index(drop=True)


def compute_train_duration_medians(train_features: pd.DataFrame) -> Dict[int, int]:
    """Compute valid (>= 30 min) median durations per stop count from training data only."""
    valid = train_features[train_features["Duration_Mins"] >= 30]
    medians = valid.groupby("Total_Stops_Num")["Duration_Mins"].median().round().astype(int)
    return medians.to_dict()


def fix_implausible_durations(
    df: pd.DataFrame,
    stop_duration_medians: Dict[int, int],
    min_multistop_minutes: int = 30,
) -> Tuple[pd.DataFrame, int]:
    """Replace implausibly short multi-stop durations using train-fitted stop medians."""
    fixed = df.copy()
    anomaly_mask = (fixed["Total_Stops_Num"] > 0) & (fixed["Duration_Mins"] < min_multistop_minutes)
    fixed_count = int(anomaly_mask.sum())
    if fixed_count > 0:
        fallback_median = int(round(np.median(list(stop_duration_medians.values()))))
        fixed.loc[anomaly_mask, "Duration_Mins"] = fixed.loc[anomaly_mask, "Total_Stops_Num"].map(
            lambda s: stop_duration_medians.get(int(s), fallback_median)
        )
    return fixed, fixed_count


def preprocess_datasets(
    train_path: Path = RAW_TRAIN_PATH,
    test_path: Path = RAW_TEST_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Load raw Excel files and return cleaned training and test DataFrames plus stats."""
    raw_train = pd.read_excel(train_path, engine="openpyxl")
    raw_test = pd.read_excel(test_path, engine="openpyxl")

    stats: Dict[str, int] = {
        "raw_train_rows": len(raw_train),
        "raw_train_cols": raw_train.shape[1],
        "raw_test_rows": len(raw_test),
        "raw_test_cols": raw_test.shape[1],
    }

    # Step 1: Standardize raw text on copies before deduplicating training rows
    train_clean = standardize_text_categories(raw_train)
    test_clean = standardize_text_categories(raw_test)

    # Step 2: Drop training rows with missing values (Row 9039 has NaN Route & Total_Stops)
    rows_before_dropna = len(train_clean)
    train_clean = train_clean.dropna(subset=["Route", "Total_Stops"]).reset_index(drop=True)
    stats["train_missing_rows_dropped"] = rows_before_dropna - len(train_clean)

    # Step 3: Drop exact duplicate rows from training data only (keep test rows untouched)
    rows_before_dedup = len(train_clean)
    train_clean = train_clean.drop_duplicates().reset_index(drop=True)
    stats["train_duplicate_rows_dropped"] = rows_before_dedup - len(train_clean)

    # Step 4: Engineer clean numeric features
    train_processed = engineer_features(train_clean, include_target=True)
    test_processed = engineer_features(test_clean, include_target=False)

    # Step 5: Impute implausible multi-stop durations (< 30 mins) using train-only medians
    stop_duration_medians = compute_train_duration_medians(train_processed)
    train_processed, train_anom_fixed = fix_implausible_durations(train_processed, stop_duration_medians)
    test_processed, test_anom_fixed = fix_implausible_durations(test_processed, stop_duration_medians)

    stats["train_duration_anomalies_fixed"] = train_anom_fixed
    stats["test_duration_anomalies_fixed"] = test_anom_fixed
    stats["processed_train_rows"] = len(train_processed)
    stats["processed_train_cols"] = train_processed.shape[1]
    stats["processed_test_rows"] = len(test_processed)
    stats["processed_test_cols"] = test_processed.shape[1]

    return train_processed, test_processed, stats


def save_processed_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path = PROCESSED_DIR,
) -> Tuple[Path, Path]:
    """Save cleaned train and test DataFrames to CSV inside data/processed/."""
    os.makedirs(output_dir, exist_ok=True)
    train_out = output_dir / "train_cleaned.csv"
    test_out = output_dir / "test_cleaned.csv"
    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)
    return train_out, test_out


if __name__ == "__main__":
    train_df, test_df, summary = preprocess_datasets()
    train_csv, test_csv = save_processed_data(train_df, test_df)

    print("=== Phase 3: Data Cleaning & Preprocessing Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nSaved cleaned train dataset to: {train_csv}")
    print(f"Saved cleaned test dataset to:  {test_csv}")
    print("\n--- Train Missing Values ---")
    print(train_df.isna().sum().to_string())
    print("\n--- Test Missing Values ---")
    print(test_df.isna().sum().to_string())
    print("\n--- Train Dtypes ---")
    print(train_df.dtypes.to_string())
    print("\n--- Train Cleaned Head ---")
    print(train_df.head(5).to_string())
