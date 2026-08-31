"""Tests for the Step 4 NSHAP data pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_analysis_dataset, load_experiment_protocol, load_merged_dataset
from src.data.validation import validate_merged_dataset
from src.features.build_features import build_feature_matrix, get_feature_columns


class DataPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = load_experiment_protocol()
        cls.merged = load_merged_dataset()
        cls.analysis = load_analysis_dataset(cls.protocol)

    def test_complete_target_sample_size(self) -> None:
        self.assertEqual(len(self.analysis), 604)
        self.assertEqual(int((self.analysis["loneliness_risk_ge4"] == 1).sum()), 256)
        self.assertEqual(int((self.analysis["loneliness_risk_ge4"] == 0).sum()), 348)

    def test_merged_dataset_validation_passes(self) -> None:
        report = validate_merged_dataset(self.merged, self.protocol)
        self.assertTrue(report.passed, report.errors)

    def test_primary_feature_set_has_no_target_leakage(self) -> None:
        feature_columns = get_feature_columns(self.protocol, "primary_sleep_only")
        forbidden = set(self.protocol["features"]["forbidden_predictors"])
        self.assertFalse(forbidden.intersection(feature_columns))

    def test_feature_matrix_shape_and_columns(self) -> None:
        matrix, feature_columns = build_feature_matrix(self.analysis, self.protocol, "primary_sleep_only")
        self.assertEqual(len(matrix), 604)
        self.assertIn("ID", matrix.columns)
        self.assertIn("loneliness_risk_ge4", matrix.columns)
        self.assertEqual(len(feature_columns), 15)
        self.assertTrue(all(col in matrix.columns for col in feature_columns))

    def test_expanded_feature_matrix_is_larger(self) -> None:
        primary, primary_cols = build_feature_matrix(self.analysis, self.protocol, "primary_sleep_only")
        expanded, expanded_cols = build_feature_matrix(self.analysis, self.protocol, "expanded_sleep")
        self.assertEqual(len(primary), len(expanded))
        self.assertGreater(len(expanded_cols), len(primary_cols))


if __name__ == "__main__":
    unittest.main()

