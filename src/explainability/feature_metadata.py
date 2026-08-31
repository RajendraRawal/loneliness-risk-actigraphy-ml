"""Feature labels and grouping for interpretation."""

from __future__ import annotations


FEATURE_LABELS = {
    "assumed_sleep_mean": "Time in bed: mean",
    "actigraph_sleep_mean": "Sleep time: mean",
    "waso_mean": "WASO: mean",
    "fragmentation_mean": "Fragmentation: mean",
    "percent_sleep_mean": "Sleep efficiency: mean",
    "assumed_sleep_std": "Time in bed: variability",
    "actigraph_sleep_std": "Sleep time: variability",
    "waso_std": "WASO: variability",
    "fragmentation_std": "Fragmentation: variability",
    "percent_sleep_std": "Sleep efficiency: variability",
    "assumed_sleep_std_missing": "Time in bed variability missing",
    "actigraph_sleep_std_missing": "Sleep time variability missing",
    "waso_std_missing": "WASO variability missing",
    "fragmentation_std_missing": "Fragmentation variability missing",
    "percent_sleep_std_missing": "Sleep efficiency variability missing",
}


def feature_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def feature_group(feature: str) -> str:
    if feature.endswith("_missing"):
        return "missingness indicator"
    if feature.startswith("waso") or feature.startswith("fragmentation"):
        return "sleep disruption"
    if feature.startswith("percent_sleep"):
        return "sleep efficiency"
    if feature.startswith("assumed_sleep") or feature.startswith("actigraph_sleep"):
        return "sleep duration"
    return "other"

