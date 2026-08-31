"""Feature matrix construction for the NSHAP sleep-only ML task."""

from __future__ import annotations

from typing import Any

import pandas as pd


STD_FEATURE_SUFFIX = "_std"


def get_feature_columns(protocol: dict[str, Any], feature_set: str = "primary_sleep_only") -> list[str]:
    """Return configured feature columns for a named feature set."""

    if feature_set == "primary_sleep_only":
        return list(protocol["features"]["primary_sleep_only"])
    if feature_set == "expanded_sleep":
        return list(protocol["features"]["primary_sleep_only"] + protocol["features"]["exploratory_sleep"])
    if feature_set == "sleep_plus_demographics":
        return list(
            protocol["features"]["primary_sleep_only"]
            + protocol["features"]["subgroup_or_sensitivity_covariates"]
        )
    raise ValueError(f"Unknown feature set: {feature_set}")


def add_missing_indicators(df: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Add missingness indicators for variability features.

    One-night participants have undefined standard deviations. We keep the raw
    missing values for leakage-safe imputation inside CV, while adding explicit
    indicators so models can learn whether variability was observed.
    """

    output = df.copy()
    indicator_columns: list[str] = []
    for col in feature_columns:
        if col.endswith(STD_FEATURE_SUFFIX):
            indicator = f"{col}_missing"
            output[indicator] = output[col].isna().astype(int)
            indicator_columns.append(indicator)
    return output, indicator_columns


def build_feature_matrix(
    df: pd.DataFrame,
    protocol: dict[str, Any],
    feature_set: str = "primary_sleep_only",
    include_missing_indicators: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Build a participant-level feature matrix and target column.

    The output intentionally does not impute or scale predictors. Those steps
    must happen inside cross-validation in Step 5.
    """

    target = protocol["target"]["name"]
    id_col = protocol["dataset"]["id_column"]
    feature_columns = get_feature_columns(protocol, feature_set)

    missing = sorted(set([id_col, target, *feature_columns]).difference(df.columns))
    if missing:
        raise ValueError(f"Cannot build feature matrix; missing columns: {missing}")

    forbidden = set(protocol["features"]["forbidden_predictors"])
    leaked = sorted(forbidden.intersection(feature_columns))
    if leaked:
        raise ValueError(f"Feature set contains forbidden target/leakage columns: {leaked}")

    matrix = df[[id_col, *feature_columns, target]].copy()
    matrix[target] = matrix[target].astype(int)

    final_feature_columns = list(feature_columns)
    if include_missing_indicators:
        matrix, indicator_columns = add_missing_indicators(matrix, feature_columns)
        final_feature_columns.extend(indicator_columns)

    return matrix[[id_col, *final_feature_columns, target]], final_feature_columns


def build_feature_manifest(
    protocol: dict[str, Any],
    feature_set: str,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Create a metadata manifest for a saved feature matrix."""

    return {
        "protocol_version": protocol["version"],
        "feature_set": feature_set,
        "target": protocol["target"]["name"],
        "target_construct": protocol["target"]["construct_label"],
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "forbidden_predictors_checked": protocol["features"]["forbidden_predictors"],
        "preprocessing_note": (
            "Missing values are intentionally retained for imputation inside cross-validation. "
            "Standard-deviation missingness indicators are included because one-night participants "
            "do not have observed night-to-night variability."
        ),
    }

