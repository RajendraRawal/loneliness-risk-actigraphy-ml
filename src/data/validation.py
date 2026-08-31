"""Validation checks for the NSHAP data pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class ValidationReport:
    """Structured validation output for pipeline runs."""

    passed: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        self.passed = False
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "errors": self.errors,
            "warnings": self.warnings,
            "stats": self.stats,
        }


def validate_raw_shapes(ds1: pd.DataFrame, ds14: pd.DataFrame) -> ValidationReport:
    """Validate core DS1/DS14 row and identifier assumptions."""

    report = ValidationReport()
    required_ds1_cols = {"ID", "COMPANION2", "LEFTOUT2", "ISOLATED2"}
    required_ds14_cols = {
        "ID",
        "NIGHT",
        "ASSUMED_SLEEP",
        "ACTIGRAPH_SLEEP",
        "WASO",
        "FRAGMENTATION",
        "PERCENT_SLEEP",
    }

    missing_ds1 = sorted(required_ds1_cols.difference(ds1.columns))
    missing_ds14 = sorted(required_ds14_cols.difference(ds14.columns))
    if missing_ds1:
        report.add_error(f"DS1 missing required columns: {missing_ds1}")
    if missing_ds14:
        report.add_error(f"DS14 missing required columns: {missing_ds14}")

    report.stats.update(
        {
            "ds1_rows": int(len(ds1)),
            "ds1_columns": int(len(ds1.columns)),
            "ds1_unique_ids": int(ds1["ID"].nunique()) if "ID" in ds1.columns else None,
            "ds14_rows": int(len(ds14)),
            "ds14_columns": int(len(ds14.columns)),
            "ds14_unique_ids": int(ds14["ID"].nunique()) if "ID" in ds14.columns else None,
        }
    )

    if "ID" in ds1.columns and ds1["ID"].duplicated().any():
        report.add_error("DS1 is expected to have one row per ID, but duplicate IDs were found.")
    if "ID" in ds14.columns and "NIGHT" in ds14.columns:
        duplicate_nights = ds14.duplicated(subset=["ID", "NIGHT"]).sum()
        if duplicate_nights:
            report.add_error(f"DS14 has duplicate ID/NIGHT rows: {int(duplicate_nights)}")

    return report


def validate_merged_dataset(df: pd.DataFrame, protocol: dict[str, Any]) -> ValidationReport:
    """Validate the participant-level merged dataset against the protocol."""

    report = ValidationReport()
    target = protocol["target"]["name"]
    expected_n = int(protocol["dataset"]["expected_n"])
    required_columns = {
        "ID",
        "target_items_complete",
        "ucla_loneliness_score",
        target,
        *protocol["target"]["items"],
        *protocol["features"]["primary_sleep_only"],
    }

    missing = sorted(required_columns.difference(df.columns))
    if missing:
        report.add_error(f"Merged dataset missing required columns: {missing}")
        return report

    complete = df[df["target_items_complete"] == 1].copy()
    report.stats.update(
        {
            "merged_rows": int(len(df)),
            "merged_unique_ids": int(df["ID"].nunique()),
            "complete_target_rows": int(len(complete)),
            "target_missing_rows": int((df["target_items_complete"] != 1).sum()),
            "positive_class_count": int((complete[target] == 1).sum()),
            "negative_class_count": int((complete[target] == 0).sum()),
        }
    )

    if len(complete) != expected_n:
        report.add_error(f"Expected {expected_n} complete target rows, found {len(complete)}")
    if complete["ID"].duplicated().any():
        report.add_error("Complete-case merged dataset has duplicate IDs.")
    if not set(complete[target].dropna().unique()).issubset({0, 1, 0.0, 1.0}):
        report.add_error(f"Target {target} contains values other than 0/1.")

    for col in protocol["features"]["primary_sleep_only"]:
        missing_rate = float(complete[col].isna().mean())
        if missing_rate > 0.05:
            report.add_warning(f"Primary feature {col} has missingness above 5%: {missing_rate:.3f}")

    return report


def validate_feature_matrix(
    feature_df: pd.DataFrame,
    protocol: dict[str, Any],
    feature_columns: list[str],
) -> ValidationReport:
    """Validate a modelling-ready feature matrix."""

    report = ValidationReport()
    target = protocol["target"]["name"]
    forbidden = set(protocol["features"]["forbidden_predictors"])
    leaked = sorted(forbidden.intersection(feature_columns))

    if leaked:
        report.add_error(f"Forbidden target/leakage columns present in feature set: {leaked}")
    if target not in feature_df.columns:
        report.add_error(f"Feature matrix missing target column: {target}")
    if "ID" not in feature_df.columns:
        report.add_error("Feature matrix missing ID column.")
    if feature_df["ID"].duplicated().any():
        report.add_error("Feature matrix contains duplicate IDs.")

    report.stats.update(
        {
            "feature_matrix_rows": int(len(feature_df)),
            "feature_count": int(len(feature_columns)),
            "target_positive_count": int((feature_df[target] == 1).sum()) if target in feature_df else None,
            "target_negative_count": int((feature_df[target] == 0).sum()) if target in feature_df else None,
            "feature_columns": feature_columns,
        }
    )

    return report


def combine_reports(*reports: ValidationReport) -> ValidationReport:
    """Combine validation reports into one pass/fail object."""

    combined = ValidationReport()
    for report in reports:
        if not report.passed:
            combined.passed = False
        combined.errors.extend(report.errors)
        combined.warnings.extend(report.warnings)
        combined.stats.update(report.stats)
    return combined

