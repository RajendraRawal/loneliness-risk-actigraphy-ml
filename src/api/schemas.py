"""Request validation for the deployment API.

The project intentionally avoids logging or requiring personal identifiers.
Inputs are sleep summary statistics only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_MEAN_FEATURES = [
    "assumed_sleep_mean",
    "actigraph_sleep_mean",
    "waso_mean",
    "fragmentation_mean",
    "percent_sleep_mean",
]

OPTIONAL_VARIABILITY_FEATURES = [
    "assumed_sleep_std",
    "actigraph_sleep_std",
    "waso_std",
    "fragmentation_std",
    "percent_sleep_std",
]

MISSING_INDICATOR_FEATURES = [f"{feature}_missing" for feature in OPTIONAL_VARIABILITY_FEATURES]

FEATURE_RANGES = {
    "assumed_sleep_mean": (0.0, 1440.0),
    "actigraph_sleep_mean": (0.0, 1440.0),
    "waso_mean": (0.0, 720.0),
    "fragmentation_mean": (0.0, 100.0),
    "percent_sleep_mean": (0.0, 100.0),
    "assumed_sleep_std": (0.0, 720.0),
    "actigraph_sleep_std": (0.0, 720.0),
    "waso_std": (0.0, 360.0),
    "fragmentation_std": (0.0, 100.0),
    "percent_sleep_std": (0.0, 100.0),
}


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]
    features: dict[str, float]


def _coerce_float(value: Any, field: str) -> tuple[float | None, str | None]:
    if value is None or value == "":
        return None, None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, f"`{field}` must be numeric."
    if math.isnan(number) or math.isinf(number):
        return None, f"`{field}` must be finite."
    return number, None


def validate_sleep_payload(payload: dict[str, Any], feature_columns: list[str]) -> ValidationResult:
    """Validate incoming sleep summary data and create model feature values."""

    errors: list[str] = []
    features: dict[str, float] = {}

    if not isinstance(payload, dict):
        return ValidationResult(False, ["Request body must be a JSON object."], {})

    for field in REQUIRED_MEAN_FEATURES:
        if field not in payload:
            errors.append(f"`{field}` is required.")
            continue
        value, error = _coerce_float(payload.get(field), field)
        if error:
            errors.append(error)
            continue
        if value is None:
            errors.append(f"`{field}` is required.")
            continue
        low, high = FEATURE_RANGES[field]
        if value < low or value > high:
            errors.append(f"`{field}` must be between {low:g} and {high:g}.")
        features[field] = value

    for field in OPTIONAL_VARIABILITY_FEATURES:
        value, error = _coerce_float(payload.get(field), field)
        if error:
            errors.append(error)
            continue
        if value is None:
            features[field] = np.nan
            features[f"{field}_missing"] = 1.0
            continue
        low, high = FEATURE_RANGES[field]
        if value < low or value > high:
            errors.append(f"`{field}` must be between {low:g} and {high:g}.")
        features[field] = value
        features[f"{field}_missing"] = 0.0

    missing_for_model = sorted(set(feature_columns).difference(features))
    if missing_for_model:
        errors.append(f"Internal schema mismatch; missing model features: {missing_for_model}")

    ordered = {feature: features.get(feature, np.nan) for feature in feature_columns}
    return ValidationResult(valid=not errors, errors=errors, features=ordered)


def features_to_frame(features: dict[str, float], feature_columns: list[str]) -> pd.DataFrame:
    """Convert validated feature mapping to a one-row dataframe."""

    return pd.DataFrame([{feature: features.get(feature, np.nan) for feature in feature_columns}])

