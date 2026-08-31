"""Run the Step 4 reproducible data pipeline.

This script validates raw NSHAP files, regenerates the merged participant-level
dataset, builds leakage-checked feature matrices, and writes validation reports.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import build_data_dictionaries_and_merge
from src.data.loaders import load_analysis_dataset, load_ds1, load_ds14, load_experiment_protocol, load_merged_dataset
from src.data.paths import EXPANDED_FEATURE_MATRIX, PRIMARY_FEATURE_MATRIX, PROCESSED_DIR, REPORT_TABLES_DIR, ensure_project_dirs
from src.data.validation import combine_reports, validate_feature_matrix, validate_merged_dataset, validate_raw_shapes
from src.features.build_features import build_feature_manifest, build_feature_matrix


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def write_markdown_report(path: Path, report: dict) -> None:
    stats = report.get("stats", {})
    errors = report.get("errors", [])
    warnings = report.get("warnings", [])

    lines = [
        "# Step 4 Data Pipeline Validation Report",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"Overall status: {'PASS' if report.get('passed') else 'FAIL'}",
        "",
        "## Key Statistics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, value in stats.items():
        if key == "feature_columns":
            continue
        lines.append(f"| `{key}` | {value} |")

    lines.extend(["", "## Errors", ""])
    lines.extend([f"- {x}" for x in errors] or ["- None"])
    lines.extend(["", "## Warnings", ""])
    lines.extend([f"- {x}" for x in warnings] or ["- None"])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ensure_project_dirs()

    protocol = load_experiment_protocol()
    ds1 = load_ds1()
    ds14 = load_ds14()
    raw_report = validate_raw_shapes(ds1, ds14)

    build_data_dictionaries_and_merge.main()

    merged = load_merged_dataset()
    analysis_df = load_analysis_dataset(protocol)
    merged_report = validate_merged_dataset(merged, protocol)

    primary_matrix, primary_features = build_feature_matrix(analysis_df, protocol, "primary_sleep_only")
    expanded_matrix, expanded_features = build_feature_matrix(analysis_df, protocol, "expanded_sleep")
    primary_matrix.to_csv(PRIMARY_FEATURE_MATRIX, index=False)
    expanded_matrix.to_csv(EXPANDED_FEATURE_MATRIX, index=False)

    primary_report = validate_feature_matrix(primary_matrix, protocol, primary_features)
    expanded_report = validate_feature_matrix(expanded_matrix, protocol, expanded_features)
    combined = combine_reports(raw_report, merged_report, primary_report, expanded_report)
    combined.stats.pop("feature_matrix_rows", None)
    combined.stats.pop("feature_count", None)
    combined.stats.pop("target_positive_count", None)
    combined.stats.pop("target_negative_count", None)
    combined.stats.pop("feature_columns", None)
    combined.stats.update(
        {
            "primary_feature_matrix_rows": int(len(primary_matrix)),
            "primary_feature_count": int(len(primary_features)),
            "expanded_feature_matrix_rows": int(len(expanded_matrix)),
            "expanded_feature_count": int(len(expanded_features)),
            "primary_target_positive_count": int((primary_matrix[protocol["target"]["name"]] == 1).sum()),
            "primary_target_negative_count": int((primary_matrix[protocol["target"]["name"]] == 0).sum()),
        }
    )

    primary_manifest = build_feature_manifest(protocol, "primary_sleep_only", primary_features)
    expanded_manifest = build_feature_manifest(protocol, "expanded_sleep", expanded_features)
    write_json(PROCESSED_DIR / "model_input_primary_sleep_manifest.json", primary_manifest)
    write_json(PROCESSED_DIR / "model_input_expanded_sleep_manifest.json", expanded_manifest)
    write_json(PROCESSED_DIR / "data_pipeline_validation_report.json", combined.to_dict())
    write_markdown_report(PROCESSED_DIR / "data_pipeline_validation_report.md", combined.to_dict())

    # Small non-sensitive table for dissertation methods/results.
    sample_table = {
        "stage": [
            "DS1 Core Survey respondents",
            "DS14 Sleep Statistics respondent-night rows",
            "DS14 unique sleep participants",
            "DS1/DS14 linked participants",
            "Complete UCLA loneliness target cases",
            "Low-risk complete cases",
            "High-risk complete cases",
            "Primary sleep feature columns",
        ],
        "n": [
            raw_report.stats["ds1_rows"],
            raw_report.stats["ds14_rows"],
            raw_report.stats["ds14_unique_ids"],
            merged_report.stats["merged_rows"],
            merged_report.stats["complete_target_rows"],
            merged_report.stats["negative_class_count"],
            merged_report.stats["positive_class_count"],
            len(primary_features),
        ],
    }
    import pandas as pd

    pd.DataFrame(sample_table).to_csv(REPORT_TABLES_DIR / "step4_pipeline_summary.csv", index=False)

    print("Step 4 data pipeline completed.")
    print(f"Validation status: {'PASS' if combined.passed else 'FAIL'}")
    print(f"Primary feature matrix: {PRIMARY_FEATURE_MATRIX}")
    print(f"Expanded feature matrix: {EXPANDED_FEATURE_MATRIX}")
    print(f"Complete target rows: {len(analysis_df)}")
    print(f"Primary feature count: {len(primary_features)}")

    if combined.errors:
        print("Errors:")
        for error in combined.errors:
            print(f"- {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
