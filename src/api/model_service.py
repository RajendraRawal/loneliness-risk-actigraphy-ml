"""Model loading, prediction, and explanation service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.api.schemas import features_to_frame
from src.explainability.feature_metadata import feature_group, feature_label


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "best_primary_sleep_model.joblib"
MODEL_CARD_PATH = PROJECT_ROOT / "deployment" / "model_card.json"
REFERENCE_STATS_PATH = PROJECT_ROOT / "deployment" / "reference_feature_stats.json"
EXPLANATION_WEIGHTS_PATH = PROJECT_ROOT / "deployment" / "explanation_weights.json"

RESEARCH_WARNING = (
    "Research prototype only. This output is not a diagnosis, clinical advice, "
    "or a validated care decision. Use only for dissertation demonstration and "
    "with professional interpretation."
)


class ModelService:
    """Thin service layer around the saved Step 5 model."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        model_card_path: Path = MODEL_CARD_PATH,
        reference_stats_path: Path = REFERENCE_STATS_PATH,
        explanation_weights_path: Path = EXPLANATION_WEIGHTS_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model artefact not found: {model_path}")
        self.bundle = joblib.load(model_path)
        self.model = self.bundle["model"]
        self.model_name = self.bundle["model_name"]
        self.feature_columns = list(self.bundle["feature_columns"])
        self.threshold = float(self.bundle["threshold"])
        self.target = self.bundle["target"]
        self.model_version = "EXP-STEP5-PRIMARY-SLEEP/k_nearest_neighbours"

        self.model_card = self._read_json(model_card_path, default={})
        self.reference_stats = self._read_json(reference_stats_path, default={})
        self.explanation_weights = self._read_json(explanation_weights_path, default={})

    @staticmethod
    def _read_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        frame = features_to_frame(features, self.feature_columns)
        probability = float(self.model.predict_proba(frame)[0, 1])
        predicted_high_risk = probability >= self.threshold
        return {
            "model_version": self.model_version,
            "model_name": "K-Nearest Neighbours",
            "target": "UCLA three-item loneliness-risk target",
            "risk_probability": round(probability, 6),
            "threshold": round(self.threshold, 6),
            "risk_label": "higher_risk" if predicted_high_risk else "lower_risk",
            "risk_label_text": "Higher loneliness-risk pattern" if predicted_high_risk else "Lower loneliness-risk pattern",
            "warning": RESEARCH_WARNING,
        }

    def explain(self, features: dict[str, float], top_n: int = 5) -> dict[str, Any]:
        prediction = self.predict(features)
        contributions = []
        for feature in self.feature_columns:
            stats = self.reference_stats.get(feature, {})
            weight = float(self.explanation_weights.get(feature, 0.0))
            value = features.get(feature)
            median = stats.get("median")
            std = stats.get("std")
            if value is None or median is None or std in (None, 0):
                deviation = 0.0
            else:
                if isinstance(value, float) and np.isnan(value):
                    deviation = 0.0
                else:
                    deviation = float((value - median) / std)
            contributions.append(
                {
                    "feature": feature,
                    "label": feature_label(feature),
                    "group": feature_group(feature),
                    "input_value": None if isinstance(value, float) and np.isnan(value) else value,
                    "reference_median": median,
                    "std_scaled_deviation": round(deviation, 4),
                    "global_importance_weight": round(weight, 6),
                    "heuristic_contribution": round(abs(deviation) * max(weight, 0.0), 6),
                    "direction_note": "above_reference_median" if deviation > 0 else "below_or_at_reference_median",
                }
            )
        top = sorted(contributions, key=lambda item: item["heuristic_contribution"], reverse=True)[:top_n]
        return {
            **prediction,
            "explanation_method": "Heuristic local profile using Step 6 global permutation weights and deviation from training medians.",
            "explanation_warning": (
                "This is not SHAP and not a causal explanation. It highlights input features "
                "that differ from the training reference distribution and had non-zero global "
                "permutation importance in Step 6."
            ),
            "top_contributors": top,
        }

    def info(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "model_name": "K-Nearest Neighbours",
            "feature_columns": self.feature_columns,
            "threshold": self.threshold,
            "model_card": self.model_card,
            "limitations": [
                "Weak discrimination in Step 5: ROC-AUC 0.536, PR-AUC 0.475.",
                "Sleep-only actigraphy features are insufficient for reliable standalone screening.",
                "The target is UCLA loneliness risk, not objective social isolation.",
                "The prototype is not clinically validated.",
            ],
            "warning": RESEARCH_WARNING,
        }

