"""Prediction pipeline for the Flight Fare Prediction System."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from src.data_preprocessing import (
    FEATURE_COLUMNS,
    STOPS_MAPPING,
    engineer_features,
    parse_duration_to_minutes,
    parse_total_stops,
    standardize_text_categories,
)

MODEL_PATH = Path("models/flight_fare_model.joblib")
METADATA_PATH = Path("models/model_metadata.json")

REQUIRED_RAW_FIELDS = (
    "Airline",
    "Source",
    "Destination",
    "Date_of_Journey",
    "Dep_Time",
    "Arrival_Time",
    "Duration",
    "Total_Stops",
    "Additional_Info",
)


class FlightFareValidationError(ValueError):
    """Raised when user-supplied flight details fail validation."""


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the persisted scikit-learn prediction pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model artifact not found at: {model_path}")
    return joblib.load(model_path)


def load_metadata(metadata_path: Path = METADATA_PATH) -> Dict[str, Any]:
    """Load model metadata JSON containing metrics and feature definitions."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata file not found at: {metadata_path}")
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _format_journey_date(value: Any) -> str:
    """Normalize a date value into 'dd/mm/yyyy' string format."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise FlightFareValidationError("Date_of_Journey is required.")
    if isinstance(value, (dt.date, dt.datetime, pd.Timestamp)):
        return value.strftime("%d/%m/%Y")
    text = str(value).strip()
    if not text:
        raise FlightFareValidationError("Date_of_Journey cannot be empty.")
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            parsed = dt.datetime.strptime(text, fmt)
            return parsed.strftime("%d/%m/%Y")
        except ValueError:
            continue
    raise FlightFareValidationError(
        f"Invalid Date_of_Journey '{value}'. Expected DD/MM/YYYY or YYYY-MM-DD."
    )


def _format_clock_time(value: Any, field_name: str, next_day: bool = False) -> str:
    """Normalize a time value into 'HH:MM' (or 'HH:MM +1d' for next-day arrival)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise FlightFareValidationError(f"{field_name} is required.")
    if isinstance(value, dt.datetime):
        clock = value.strftime("%H:%M")
        return f"{clock} NextDay" if next_day else clock
    if isinstance(value, dt.time):
        clock = value.strftime("%H:%M")
        return f"{clock} NextDay" if next_day else clock

    text = str(value).strip()
    if not text:
        raise FlightFareValidationError(f"{field_name} cannot be empty.")

    tokens = text.split()
    clock_part = tokens[0]
    has_trailing_token = len(tokens) > 1 or next_day
    try:
        parsed_time = dt.datetime.strptime(clock_part, "%H:%M")
    except ValueError as exc:
        raise FlightFareValidationError(
            f"Invalid {field_name} '{value}'. Expected 24-hour HH:MM format."
        ) from exc

    normalized_clock = parsed_time.strftime("%H:%M")
    return f"{normalized_clock} NextDay" if has_trailing_token else normalized_clock


def _normalize_duration(value: Any) -> str:
    """Validate duration input (string like '2h 50m' or integer minutes) and return string."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise FlightFareValidationError("Duration is required.")
    if isinstance(value, (int, float, np.integer, np.floating)):
        mins = int(round(float(value)))
        if mins <= 0:
            raise FlightFareValidationError("Duration must be greater than 0 minutes.")
        hours, rem = divmod(mins, 60)
        if hours > 0 and rem > 0:
            return f"{hours}h {rem}m"
        if hours > 0:
            return f"{hours}h"
        return f"{rem}m"

    text = str(value).strip()
    if not text:
        raise FlightFareValidationError("Duration cannot be empty.")
    parsed_mins = parse_duration_to_minutes(text)
    if pd.isna(parsed_mins) or parsed_mins <= 0:
        raise FlightFareValidationError(
            f"Invalid Duration '{value}'. Use formats like '2h 50m', '3h', or '45m'."
        )
    if parsed_mins > 72 * 60:
        raise FlightFareValidationError(
            f"Duration '{value}' exceeds maximum realistic limit (72 hours)."
        )
    return text


def _normalize_total_stops(value: Any) -> str:
    """Validate Total_Stops (int 0-4 or label like 'non-stop', '1 stop')."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise FlightFareValidationError("Total_Stops is required.")
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        stops_int = int(value)
        if stops_int < 0 or stops_int > 4:
            raise FlightFareValidationError("Total_Stops must be between 0 and 4.")
        return "non-stop" if stops_int == 0 else ("1 stop" if stops_int == 1 else f"{stops_int} stops")

    text = str(value).strip()
    if not text:
        raise FlightFareValidationError("Total_Stops cannot be empty.")
    parsed = parse_total_stops(text)
    if pd.isna(parsed) or int(parsed) < 0 or int(parsed) > 4:
        raise FlightFareValidationError(
            f"Invalid Total_Stops '{value}'. Expected one of: {list(STOPS_MAPPING.keys())}."
        )
    stops_int = int(parsed)
    return "non-stop" if stops_int == 0 else ("1 stop" if stops_int == 1 else f"{stops_int} stops")


def prepare_flight_dataframe(
    flight_inputs: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
    metadata: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Validate raw flight details and apply the exact Phase 3 feature transformations."""
    if isinstance(flight_inputs, dict):
        records = [flight_inputs]
    elif isinstance(flight_inputs, list):
        if not flight_inputs:
            raise FlightFareValidationError("Input record list cannot be empty.")
        records = flight_inputs
    elif isinstance(flight_inputs, pd.DataFrame):
        if flight_inputs.empty:
            raise FlightFareValidationError("Input DataFrame cannot be empty.")
        records = flight_inputs.to_dict(orient="records")
    else:
        raise FlightFareValidationError("Unsupported input type. Provide a dict, list of dicts, or DataFrame.")

    # Allow already-engineered DataFrames directly if all FEATURE_COLUMNS exist
    if isinstance(flight_inputs, pd.DataFrame) and all(col in flight_inputs.columns for col in FEATURE_COLUMNS):
        clean_df = standardize_text_categories(flight_inputs[FEATURE_COLUMNS])
        if clean_df.isna().any().any():
            raise FlightFareValidationError("Engineered input DataFrame contains missing values.")
        return clean_df.reset_index(drop=True)

    normalized_rows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise FlightFareValidationError(f"Record at index {idx} must be a dictionary.")
        for field in REQUIRED_RAW_FIELDS:
            if field not in rec:
                raise FlightFareValidationError(f"Missing required field '{field}' in record {idx}.")

        airline = str(rec["Airline"]).strip() if rec["Airline"] is not None else ""
        source = str(rec["Source"]).strip() if rec["Source"] is not None else ""
        destination = str(rec["Destination"]).strip() if rec["Destination"] is not None else ""
        additional_info = str(rec["Additional_Info"]).strip() if rec["Additional_Info"] is not None else ""

        if not airline or not source or not destination or not additional_info:
            raise FlightFareValidationError(
                "Airline, Source, Destination, and Additional_Info must be non-empty strings."
            )

        # Normalize destination before checking Source == Destination
        norm_dest = "Delhi" if destination == "New Delhi" else destination
        if source.lower() == norm_dest.lower():
            raise FlightFareValidationError(
                f"Source ('{source}') and Destination ('{destination}') cannot be the same city."
            )

        if metadata and "feature_categories" in metadata:
            known_sources = metadata["feature_categories"].get("Source", [])
            known_dests = metadata["feature_categories"].get("Destination", [])
            if known_sources and source not in known_sources:
                raise FlightFareValidationError(
                    f"Unsupported Source '{source}'. Valid options: {known_sources}."
                )
            if known_dests and norm_dest not in known_dests:
                raise FlightFareValidationError(
                    f"Unsupported Destination '{destination}'. Valid options: {known_dests}."
                )

        arrival_next_day = bool(rec.get("Arrival_Next_Day", False))
        stops_label = _normalize_total_stops(rec["Total_Stops"])
        duration_label = _normalize_duration(rec["Duration"])
        duration_mins = int(parse_duration_to_minutes(duration_label))
        stops_num = int(parse_total_stops(stops_label))

        if duration_mins < 30:
            raise FlightFareValidationError(
                "Flight Duration must be at least 30 minutes for a valid itinerary."
            )
        if stops_num > 0 and duration_mins < 60:
            raise FlightFareValidationError(
                "Multi-stop flights must have a total duration of at least 60 minutes."
            )

        normalized_rows.append(
            {
                "Airline": airline,
                "Date_of_Journey": _format_journey_date(rec["Date_of_Journey"]),
                "Source": source,
                "Destination": norm_dest,
                "Dep_Time": _format_clock_time(rec["Dep_Time"], "Dep_Time"),
                "Arrival_Time": _format_clock_time(
                    rec["Arrival_Time"], "Arrival_Time", next_day=arrival_next_day
                ),
                "Duration": duration_label,
                "Total_Stops": stops_label,
                "Additional_Info": additional_info,
            }
        )

    raw_df = pd.DataFrame(normalized_rows)
    return engineer_features(raw_df, include_target=False)


def predict_fare(
    flight_inputs: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
    model: Optional[Any] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict flight fare(s) in INR for one or more raw or engineered flight records."""
    loaded_meta = metadata if metadata is not None else load_metadata()
    loaded_model = model if model is not None else load_model()

    features_df = prepare_flight_dataframe(flight_inputs, metadata=loaded_meta)
    raw_preds = loaded_model.predict(features_df[FEATURE_COLUMNS])
    preds_inr = [max(0.0, round(float(val), 2)) for val in raw_preds]

    val_metrics = loaded_meta.get("val_metrics", {})
    return {
        "predicted_fare_inr": preds_inr[0] if len(preds_inr) == 1 else preds_inr,
        "predictions_inr": preds_inr,
        "model_name": loaded_meta.get("best_model_name", "Extra Trees (Tuned)"),
        "val_r2": val_metrics.get("r2"),
        "val_rmse": val_metrics.get("rmse"),
        "val_mae": val_metrics.get("mae"),
        "features_used": features_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    sample_flight = {
        "Airline": "IndiGo",
        "Source": "Banglore",
        "Destination": "Delhi",
        "Date_of_Journey": "24/03/2019",
        "Dep_Time": "22:20",
        "Arrival_Time": "01:10 22 Mar",
        "Duration": "2h 50m",
        "Total_Stops": "non-stop",
        "Additional_Info": "No info",
    }
    output = predict_fare(sample_flight)
    print(f"Model: {output['model_name']}")
    print(f"Sample Predicted Fare: INR {output['predicted_fare_inr']:,.2f}")
