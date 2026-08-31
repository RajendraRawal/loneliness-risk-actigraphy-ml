"""Run Step 5 modelling experiments for the NSHAP sleep-only feature matrix."""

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
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loaders import load_experiment_protocol
from src.data.paths import EXPERIMENTS_DIR, PRIMARY_FEATURE_MATRIX, REPORT_TABLES_DIR
from src.models.evaluation import (
    choose_threshold,
    confidence_interval,
    discrimination_metrics,
    predict_scores,
    threshold_metrics,
    training_oof_scores,
)
from src.models.model_factory import RANDOM_STATE, build_model_specs


RUN_ID = "EXP-STEP5-PRIMARY-SLEEP"
RUN_DIR = EXPERIMENTS_DIR / RUN_ID
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / RUN_ID
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_LABELS = {
    "dummy_prior": "Dummy Prior",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "gradient_boosting": "Gradient Boosting",
    "support_vector_machine": "Support Vector Machine",
    "k_nearest_neighbours": "K-Nearest Neighbours",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}


def ensure_dirs() -> None:
    for path in [RUN_DIR, FIGURE_DIR, REPORT_TABLES_DIR, MODEL_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def environment_report() -> dict[str, str]:
    import importlib.util
    import platform
    import sklearn

    packages = {}
    for pkg in ["numpy", "pandas", "sklearn", "matplotlib", "joblib", "xgboost", "lightgbm", "catboost", "shap", "imblearn"]:
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            packages[pkg] = "not_available"
            continue
        try:
            mod = __import__(pkg)
            packages[pkg] = getattr(mod, "__version__", "unknown")
        except Exception as exc:
            packages[pkg] = f"available_import_error:{type(exc).__name__}"
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
        "packages": packages,
    }


def load_xy() -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    protocol = load_experiment_protocol()
    df = pd.read_csv(PRIMARY_FEATURE_MATRIX)
    target = protocol["target"]["name"]
    id_col = protocol["dataset"]["id_column"]
    feature_columns = [col for col in df.columns if col not in {id_col, target}]
    X = df[feature_columns]
    y = df[target].astype(int)
    ids = df[id_col]
    return X, y, ids, feature_columns


def aggregate_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "roc_auc",
        "pr_auc",
        "brier_score",
        "recall",
        "specificity",
        "precision",
        "f1",
        "balanced_accuracy",
    ]
    rows = []
    for model_name, group in fold_metrics.groupby("model"):
        row = {"model": model_name, "category": group["category"].iloc[0], "folds": len(group)}
        for metric in metric_columns:
            values = group[metric].astype(float)
            ci_low, ci_high = confidence_interval(values)
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std(ddof=1)
            row[f"{metric}_ci_low"] = ci_low
            row[f"{metric}_ci_high"] = ci_high
        rows.append(row)
    summary = pd.DataFrame(rows)
    return summary.sort_values(["pr_auc_mean", "roc_auc_mean", "brier_score_mean"], ascending=[False, False, True])


def write_markdown_results(summary: pd.DataFrame, best_model: str, output_path: Path) -> None:
    top = summary.head(10).copy()
    columns = [
        "model",
        "category",
        "roc_auc_mean",
        "pr_auc_mean",
        "recall_mean",
        "specificity_mean",
        "precision_mean",
        "f1_mean",
        "brier_score_mean",
    ]
    lines = [
        "# Step 5 Modelling Results",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"Best model by mean PR-AUC: `{best_model}`",
        "",
        "## Model Comparison",
        "",
        "| Model | Category | ROC-AUC | PR-AUC | Recall | Specificity | Precision | F1 | Brier |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in top[columns].iterrows():
        lines.append(
            "| {model} | {category} | {roc:.3f} | {pr:.3f} | {rec:.3f} | {spec:.3f} | {prec:.3f} | {f1:.3f} | {brier:.3f} |".format(
                model=row["model"],
                category=row["category"],
                roc=row["roc_auc_mean"],
                pr=row["pr_auc_mean"],
                rec=row["recall_mean"],
                spec=row["specificity_mean"],
                prec=row["precision_mean"],
                f1=row["f1_mean"],
                brier=row["brier_score_mean"],
            )
        )

    lines.extend(
        [
            "",
            "## Examiner Interpretation",
            "",
            "These are repeated nested cross-validation estimates using sleep-only actigraphy features. "
            "They should be interpreted as predictive performance estimates, not causal evidence.",
            "",
            "Model selection should consider PR-AUC, ROC-AUC, recall/specificity balance, calibration, and interpretability. "
            "The final discussion should compare the important sleep features against Benson et al. (2021), especially WASO, percent sleep, fragmentation, and total sleep time.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(summary: pd.DataFrame, predictions: pd.DataFrame, best_model: str) -> None:
    import matplotlib.pyplot as plt

    top = summary.head(10).sort_values("pr_auc_mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["model"].map(lambda x: MODEL_LABELS.get(x, x)), top["pr_auc_mean"], color="#2d6cdf")
    ax.set_xlabel("Mean PR-AUC")
    ax.set_title("Model Comparison by Mean PR-AUC")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "model_comparison_pr_auc.png", dpi=180)
    plt.close(fig)

    best = predictions[predictions["model"] == best_model].copy()
    best_label = MODEL_LABELS.get(best_model, best_model)
    y_true = best["y_true"].astype(int).to_numpy()
    y_score = best["y_score"].astype(float).to_numpy()
    y_pred = best["y_pred"].astype(int).to_numpy()

    fig, ax = plt.subplots(figsize=(5.5, 5))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax)
    ax.set_title(f"ROC Curve: {best_label}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "best_model_roc_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_score, ax=ax)
    ax.set_title(f"Precision-Recall Curve: {best_label}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "best_model_pr_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
    ax.set_title(f"Aggregated Confusion Matrix: {best_label}")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "best_model_confusion_matrix.png", dpi=180)
    plt.close(fig)

    prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(prob_pred, prob_true, marker="o", label=best_label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.set_title(f"Calibration Curve: {best_label}")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "best_model_calibration_curve.png", dpi=180)
    plt.close(fig)


def run() -> int:
    ensure_dirs()
    X, y, ids, feature_columns = load_xy()
    specs = build_model_specs(include_xgboost=True, include_catboost=True)

    outer_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    fold_rows = []
    prediction_rows = []
    threshold_rows = []
    best_params_rows = []

    start_time = time.time()
    print(f"Running {len(specs)} models on {len(X)} rows and {len(feature_columns)} features.")

    for model_name, spec in specs.items():
        print(f"\nModel: {model_name}")
        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx].to_numpy(), y.iloc[test_idx].to_numpy()

            if spec["param_grid"]:
                search = GridSearchCV(
                    estimator=spec["pipeline"],
                    param_grid=spec["param_grid"],
                    scoring="average_precision",
                    cv=inner_cv,
                    n_jobs=-1,
                    refit=True,
                )
                search.fit(X_train, y_train)
                best_estimator = search.best_estimator_
                best_params = search.best_params_
                best_inner_score = float(search.best_score_)
            else:
                best_estimator = clone(spec["pipeline"])
                best_estimator.fit(X_train, y_train)
                best_params = {}
                best_inner_score = float("nan")

            train_oof = training_oof_scores(best_estimator, X_train, y_train, cv=inner_cv)
            threshold_result = choose_threshold(y_train, train_oof, min_recall=0.80)
            y_score = predict_scores(best_estimator, X_test)

            metrics = {}
            metrics.update(discrimination_metrics(y_test, y_score))
            metrics.update(threshold_metrics(y_test, y_score, threshold_result.threshold))
            fold_rows.append(
                {
                    "model": model_name,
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
                    "model": model_name,
                    "outer_fold": fold_idx,
                    "best_params": json.dumps(best_params, sort_keys=True),
                    "inner_pr_auc": best_inner_score,
                }
            )
            threshold_rows.append(
                {
                    "model": model_name,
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
                        "model": model_name,
                        "outer_fold": fold_idx,
                        "ID": row_id,
                        "y_true": int(yt),
                        "y_score": float(ys),
                        "y_pred": int(yp),
                    }
                )

        print(f"Completed {model_name}.")

    fold_metrics = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)
    thresholds = pd.DataFrame(threshold_rows)
    best_params = pd.DataFrame(best_params_rows)
    summary = aggregate_metrics(fold_metrics)
    best_model = summary.iloc[0]["model"]

    fold_metrics.to_csv(RUN_DIR / "outer_fold_metrics.csv", index=False)
    predictions.to_csv(RUN_DIR / "outer_fold_predictions.csv", index=False)
    thresholds.to_csv(RUN_DIR / "thresholds.csv", index=False)
    best_params.to_csv(RUN_DIR / "best_params_by_fold.csv", index=False)
    summary.to_csv(RUN_DIR / "model_comparison.csv", index=False)
    summary.to_csv(REPORT_TABLES_DIR / "model_comparison_primary_sleep.csv", index=False)

    # Refit best model with most common best params from the nested run for later prototype work.
    best_spec = specs[best_model]
    common_params_json = best_params[best_params["model"] == best_model]["best_params"].mode().iloc[0]
    common_params = json.loads(common_params_json)
    final_model = clone(best_spec["pipeline"])
    if common_params:
        final_model.set_params(**common_params)
    final_model.fit(X, y)
    joblib.dump(
        {
            "model": final_model,
            "model_name": best_model,
            "feature_columns": feature_columns,
            "target": "loneliness_risk_ge4",
            "threshold": float(thresholds[thresholds["model"] == best_model]["threshold"].median()),
            "protocol": load_experiment_protocol(),
        },
        MODEL_DIR / "best_primary_sleep_model.joblib",
    )

    run_metadata = {
        "run_id": RUN_ID,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(time.time() - start_time, 2),
        "rows": len(X),
        "feature_count": len(feature_columns),
        "target_positive": int((y == 1).sum()),
        "target_negative": int((y == 0).sum()),
        "models": list(specs.keys()),
        "best_model_by_pr_auc": best_model,
        "environment": environment_report(),
    }
    (RUN_DIR / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    write_markdown_results(summary, best_model, RUN_DIR / "model_results_summary.md")
    plot_results(summary, predictions, best_model)

    print("\nStep 5 modelling experiments completed.")
    print(f"Best model by PR-AUC: {best_model}")
    print(summary[["model", "roc_auc_mean", "pr_auc_mean", "recall_mean", "specificity_mean", "brier_score_mean"]].to_string(index=False))
    print(f"Results saved to: {RUN_DIR}")
    print(f"Figures saved to: {FIGURE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
