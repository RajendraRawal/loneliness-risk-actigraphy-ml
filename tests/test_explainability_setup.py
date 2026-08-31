"""Smoke tests for Step 6 explainability setup."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.feature_metadata import feature_group, feature_label


class ExplainabilitySetupTests(unittest.TestCase):
    def test_feature_labels_are_human_readable(self) -> None:
        self.assertEqual(feature_label("waso_mean"), "WASO: mean")
        self.assertEqual(feature_label("percent_sleep_std"), "Sleep efficiency: variability")

    def test_feature_groups_cover_core_sleep_features(self) -> None:
        self.assertEqual(feature_group("waso_mean"), "sleep disruption")
        self.assertEqual(feature_group("percent_sleep_mean"), "sleep efficiency")
        self.assertEqual(feature_group("actigraph_sleep_mean"), "sleep duration")
        self.assertEqual(feature_group("waso_std_missing"), "missingness indicator")


if __name__ == "__main__":
    unittest.main()

