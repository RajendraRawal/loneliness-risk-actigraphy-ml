"""Generate deployment metadata files for the research prototype."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment"


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def main() -> int:
    matrix = pd.read_csv(PROJECT_ROOT / "data/processed/model_input_primary_sleep.csv")
    comparison = pd.read_csv(PROJECT_ROOT / "experiments/EXP-STEP5-PRIMARY-SLEEP/model_comparison.csv")
    stability = pd.read_csv(PROJECT_ROOT / "experiments/EXP-STEP6-EXPLAINABILITY/explanation_stability.csv")
    manifest = json.loads((PROJECT_ROOT / "data/processed/model_input_primary_sleep_manifest.json").read_text())

    target = manifest["target"]
    feature_columns = manifest["feature_columns"]
    stats = {}
    for feature in feature_columns:
        stats[feature] = {
            "median": float(matrix[feature].median(skipna=True)),
            "mean": float(matrix[feature].mean(skipna=True)),
            "std": float(matrix[feature].std(skipna=True)),
            "min": float(matrix[feature].min(skipna=True)),
            "max": float(matrix[feature].max(skipna=True)),
        }

    weights = {feature: 0.0 for feature in feature_columns}
    for _, row in stability.iterrows():
        feature = row["feature"]
        if feature in weights:
            weights[feature] = max(0.0, float(row["mean_importance_across_models"]))

    best = comparison.iloc[0]
    model_card = {
        "model_name": "K-Nearest Neighbours",
        "model_version": "EXP-STEP5-PRIMARY-SLEEP/k_nearest_neighbours",
        "target": "UCLA three-item loneliness-risk target",
        "intended_use": "MSc dissertation research prototype for demonstrating transparent risk scoring from actigraphy-derived sleep summary features.",
        "not_intended_for": [
            "clinical diagnosis",
            "autonomous care decisions",
            "screening without professional interpretation",
            "claims about objective social isolation"
        ],
        "training_data": {
            "source": "NSHAP Round 2 DS1 Core Survey and DS14 Sleep Statistics",
            "complete_target_cases": int(len(matrix)),
            "positive_cases": int((matrix[target] == 1).sum()),
            "negative_cases": int((matrix[target] == 0).sum()),
            "feature_count": len(feature_columns)
        },
        "cross_validated_performance": {
            "roc_auc_mean": float(best["roc_auc_mean"]),
            "pr_auc_mean": float(best["pr_auc_mean"]),
            "recall_mean": float(best["recall_mean"]),
            "specificity_mean": float(best["specificity_mean"]),
            "precision_mean": float(best["precision_mean"]),
            "brier_score_mean": float(best["brier_score_mean"])
        },
        "limitations": [
            "Weak discrimination: ROC-AUC close to chance.",
            "Poor specificity under recall-oriented thresholding.",
            "Sleep-only features are insufficient for reliable standalone detection.",
            "Target measures loneliness risk, not objective social isolation.",
            "Explanations are heuristic and not causal."
        ],
        "ethical_notice": "Use only as a research demonstration. Outputs may create stigma or false reassurance if misused."
    }

    write_json(DEPLOYMENT_DIR / "reference_feature_stats.json", stats)
    write_json(DEPLOYMENT_DIR / "explanation_weights.json", weights)
    write_json(DEPLOYMENT_DIR / "model_card.json", model_card)
    print("Deployment metadata generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

