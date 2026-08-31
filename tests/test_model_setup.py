"""Smoke tests for Step 5 model setup."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_experiment_protocol
from src.models.model_factory import build_model_specs


class ModelSetupTests(unittest.TestCase):
    def test_model_specs_include_baseline_and_interpretable_models(self) -> None:
        specs = build_model_specs(include_xgboost=False, include_catboost=False)
        self.assertIn("dummy_prior", specs)
        self.assertIn("logistic_regression", specs)
        self.assertIn("decision_tree", specs)

    def test_model_specs_can_include_optional_catboost_when_installed(self) -> None:
        specs = build_model_specs(include_xgboost=False, include_catboost=True)
        try:
            import catboost  # noqa: F401
        except Exception:
            self.assertNotIn("catboost", specs)
        else:
            self.assertIn("catboost", specs)
            self.assertEqual(specs["catboost"]["category"], "external_boosting")

    def test_model_feature_protocol_forbids_target_leakage(self) -> None:
        protocol = load_experiment_protocol()
        forbidden = set(protocol["features"]["forbidden_predictors"])
        primary = set(protocol["features"]["primary_sleep_only"])
        self.assertFalse(forbidden.intersection(primary))


if __name__ == "__main__":
    unittest.main()
