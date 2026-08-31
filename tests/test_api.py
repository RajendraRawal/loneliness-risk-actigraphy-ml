"""Tests for the Flask research prototype API."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.app import create_app


VALID_PAYLOAD = {
    "assumed_sleep_mean": 470,
    "actigraph_sleep_mean": 430,
    "waso_mean": 40,
    "fragmentation_mean": 15,
    "percent_sleep_mean": 91,
    "assumed_sleep_std": 70,
    "actigraph_sleep_std": 65,
    "waso_std": 25,
    "fragmentation_std": 7,
    "percent_sleep_std": 5,
}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(testing=True)
        cls.client = cls.app.test_client()

    def test_health(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])

    def test_predict_valid_payload(self) -> None:
        response = self.client.post("/predict", json=VALID_PAYLOAD)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("risk_probability", data)
        self.assertIn("risk_label", data)
        self.assertIn("warning", data)
        self.assertGreaterEqual(data["risk_probability"], 0)
        self.assertLessEqual(data["risk_probability"], 1)

    def test_explain_valid_payload(self) -> None:
        response = self.client.post("/explain", json=VALID_PAYLOAD)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("top_contributors", data)
        self.assertGreater(len(data["top_contributors"]), 0)
        self.assertIn("explanation_warning", data)

    def test_predict_rejects_missing_required_field(self) -> None:
        payload = dict(VALID_PAYLOAD)
        payload.pop("waso_mean")
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertTrue(any("waso_mean" in error for error in data["errors"]))

    def test_predict_rejects_out_of_range_value(self) -> None:
        payload = dict(VALID_PAYLOAD)
        payload["percent_sleep_mean"] = 150
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertTrue(any("percent_sleep_mean" in error for error in data["errors"]))


if __name__ == "__main__":
    unittest.main()

