"""Run CatBoost as an additional Step 5 model and append it to the results.

This script uses the same nested CV protocol as `run_modelling_experiments.py`
but avoids rerunning all previously completed models.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_modelling_experiments import (  # noqa: E402
    FIGURE_DIR,
    MODEL_DIR,
    RUN_DIR,
    aggregate_metrics,
    environment_report,
    load_xy,
    plot_results,
    write_markdown_results,
)
from src.data.loaders import load_experiment_protocol  # noqa: E402
from src.data.paths import REPORT_TABLES_DIR  # noqa: E402
from src.models.evaluation import (  # noqa: E402
    choose_threshold,
    discrimination_metrics,
    predict_scores,
    threshold_metrics,
    training_oof_scores,
)
from src.models.model_factory import RANDOM_STATE, build_model_specs  # noqa: E402


MODEL_NAME = "catboost"


def _drop_existing_catboost(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "model" not in df.columns:
        return df
    return df[df["model"] != MODEL_NAME].copy()


def _read_csv_or_empty(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def run() -> int:
    start = time.time()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X, y, ids, feature_columns = load_xy()
    specs = build_model_specs(include_xgboost=False, include_catboost=True)
    if MODEL_NAME not in specs:
        raise RuntimeError("CatBoost is not available. Install `catboost>=1.2` and rerun this script.")

    spec = specs[MODEL_NAME]
    outer_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    fold_rows = []
    prediction_rows = []
    threshold_rows = []
    best_params_rows = []

    print(f"Running CatBoost on {len(X)} rows and {len(feature_columns)} features.")
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx].to_numpy(), y.iloc[test_idx].to_numpy()

        search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            scoring="average_precision",
            cv=inner_cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_estimator = search.best_estimator_
        best_params = search.best_params_
        best_inner_score = float(search.best_score_)

        train_oof = training_oof_scores(best_estimator, X_train, y_train, cv=inner_cv)
        threshold_result = choose_threshold(y_train, train_oof, min_recall=0.80)
        y_score = predict_scores(best_estimator, X_test)

        metrics = {}
        metrics.update(discrimination_metrics(y_test, y_score))
        metrics.update(threshold_metrics(y_test, y_score, threshold_result.threshold))
        fold_rows.append(
            {
                "model": MODEL_NAME,
                "category": spec["category"],
                "outer_fold": fold_idx,
                "inner_pr_auc": best_inner_score,
                "threshold_rule": threshold_result.rule,
                "threshold": threshold_result.threshold,
                "train_threshold_recall": threshold_result.train_recall,
                "train_threshold_specificity": threshold_result.train_specificity,
                **metrics,
            }
        )
        best_params_rows.append(
            {
                "model": MODEL_NAME,
                "outer_fold": fold_idx,
                "best_params": json.dumps(best_params, sort_keys=True),
                "inner_pr_auc": best_inner_score,
            }
        )
        threshold_rows.append(
            {
                "model": MODEL_NAME,
                "outer_fold": fold_idx,
                "threshold": threshold_result.threshold,
                "rule": threshold_result.rule,
                "train_recall": threshold_result.train_recall,
                "train_specificity": threshold_result.train_specificity,
            }
        )

        y_pred = (y_score >= threshold_result.threshold).astype(int)
        for row_id, yt, ys, yp in zip(ids.iloc[test_idx], y_test, y_score, y_pred):
            prediction_rows.append(
                {
                    "model": MODEL_NAME,
                    "outer_fold": fold_idx,
                    "ID": row_id,
                    "y_true": int(yt),
                    "y_score": float(ys),
                    "y_pred": int(yp),
                }
            )
        print(f"Completed CatBoost fold {fold_idx}/15.")

    fold_metrics = pd.concat(
        [_drop_existing_catboost(_read_csv_or_empty(RUN_DIR / "outer_fold_metrics.csv")), pd.DataFrame(fold_rows)],
        ignore_index=True,
    )
    predictions = pd.concat(
        [_drop_existing_catboost(_read_csv_or_empty(RUN_DIR / "outer_fold_predictions.csv")), pd.DataFrame(prediction_rows)],
        ignore_index=True,
    )
    thresholds = pd.concat(
        [_drop_existing_catboost(_read_csv_or_empty(RUN_DIR / "thresholds.csv")), pd.DataFrame(threshold_rows)],
        ignore_index=True,
    )
    best_params = pd.concat(
        [_drop_existing_catboost(_read_csv_or_empty(RUN_DIR / "best_params_by_fold.csv")), pd.DataFrame(best_params_rows)],
        ignore_index=True,
    )

    summary = aggregate_metrics(fold_metrics)
    best_model = summary.iloc[0]["model"]

    fold_metrics.to_csv(RUN_DIR / "outer_fold_metrics.csv", index=False)
    predictions.to_csv(RUN_DIR / "outer_fold_predictions.csv", index=False)
    thresholds.to_csv(RUN_DIR / "thresholds.csv", index=False)
    best_params.to_csv(RUN_DIR / "best_params_by_fold.csv", index=False)
    summary.to_csv(RUN_DIR / "model_comparison.csv", index=False)
    summary.to_csv(REPORT_TABLES_DIR / "model_comparison_primary_sleep.csv", index=False)

    if best_model == MODEL_NAME:
        common_params_json = best_params[best_params["model"] == MODEL_NAME]["best_params"].mode().iloc[0]
        common_params = json.loads(common_params_json)
        final_model = clone(spec["pipeline"])
        final_model.set_params(**common_params)
        final_model.fit(X, y)
        joblib.dump(
            {
                "model": final_model,
                "model_name": MODEL_NAME,
                "feature_columns": feature_columns,
                "target": "loneliness_risk_ge4",
                "threshold": float(thresholds[thresholds["model"] == MODEL_NAME]["threshold"].median()),
                "protocol": load_experiment_protocol(),
            },
            MODEL_DIR / "best_primary_sleep_model.joblib",
        )

    metadata_path = RUN_DIR / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    models = list(dict.fromkeys([*metadata.get("models", []), MODEL_NAME]))
    metadata.update(
        {
            "generated": datetime.now().isoformat(timespec="seconds"),
            "catboost_added": True,
            "catboost_duration_seconds": round(time.time() - start, 2),
            "models": models,
            "best_model_by_pr_auc": best_model,
            "environment": environment_report(),
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    write_markdown_results(summary, best_model, RUN_DIR / "model_results_summary.md")
    plot_results(summary, predictions, best_model)

    print("\nCatBoost experiment completed.")
    print(f"Best model by PR-AUC after adding CatBoost: {best_model}")
    print(summary[["model", "roc_auc_mean", "pr_auc_mean", "recall_mean", "specificity_mean", "brier_score_mean"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
