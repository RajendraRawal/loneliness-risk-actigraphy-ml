"""Run Step 6 explainability experiments.

The goal is not to make weak models look persuasive. The script computes
held-out fold permutation importance, stability summaries, logistic regression
coefficients, and representative case profiles for cautious interpretation.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RepeatedStratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_modelling_experiments import MODEL_LABELS
from src.data.loaders import load_experiment_protocol
from src.data.paths import EXPERIMENTS_DIR, PRIMARY_FEATURE_MATRIX, REPORT_TABLES_DIR
from src.explainability.feature_metadata import feature_group, feature_label
from src.models.model_factory import RANDOM_STATE, build_model_specs


RUN_ID = "EXP-STEP6-EXPLAINABILITY"
STEP5_RUN_DIR = EXPERIMENTS_DIR / "EXP-STEP5-PRIMARY-SLEEP"
RUN_DIR = EXPERIMENTS_DIR / RUN_ID
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / RUN_ID

SELECTED_MODELS = ["k_nearest_neighbours", "random_forest", "logistic_regression"]


def ensure_dirs() -> None:
    for path in [RUN_DIR, FIGURE_DIR, REPORT_TABLES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def load_xy() -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    protocol = load_experiment_protocol()
    df = pd.read_csv(PRIMARY_FEATURE_MATRIX)
    target = protocol["target"]["name"]
    id_col = protocol["dataset"]["id_column"]
    feature_columns = [col for col in df.columns if col not in {id_col, target}]
    return df[feature_columns], df[target].astype(int), df[id_col], feature_columns


def load_best_params() -> pd.DataFrame:
    path = STEP5_RUN_DIR / "best_params_by_fold.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Step 5 best-params file: {path}")
    return pd.read_csv(path)


def params_for_fold(params_df: pd.DataFrame, model_name: str, fold_idx: int) -> dict:
    row = params_df[(params_df["model"] == model_name) & (params_df["outer_fold"] == fold_idx)]
    if row.empty:
        return {}
    value = row.iloc[0]["best_params"]
    if pd.isna(value) or value == "":
        return {}
    return json.loads(value)


def run_fold_permutation_importance() -> tuple[pd.DataFrame, pd.DataFrame]:
    X, y, _, feature_columns = load_xy()
    specs = build_model_specs(include_xgboost=True, include_catboost=True)
    params_df = load_best_params()
    outer_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)

    importance_rows = []
    performance_rows = []
    for model_name in SELECTED_MODELS:
        spec = specs[model_name]
        print(f"Explainability model: {model_name}")
        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
            estimator = clone(spec["pipeline"])
            params = params_for_fold(params_df, model_name, fold_idx)
            if params:
                estimator.set_params(**params)
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
            estimator.fit(X_train, y_train)

            for scoring in ["average_precision", "roc_auc"]:
                result = permutation_importance(
                    estimator,
                    X_test,
                    y_test,
                    scoring=scoring,
                    n_repeats=12,
                    random_state=RANDOM_STATE + fold_idx,
                    n_jobs=-1,
                )
                baseline = estimator.score(X_test, y_test)
                performance_rows.append(
                    {
                        "model": model_name,
                        "outer_fold": fold_idx,
                        "scoring": scoring,
                        "estimator_score_method": float(baseline),
                    }
                )
                for feature, mean, std in zip(feature_columns, result.importances_mean, result.importances_std):
                    importance_rows.append(
                        {
                            "model": model_name,
                            "outer_fold": fold_idx,
                            "scoring": scoring,
                            "feature": feature,
                            "feature_label": feature_label(feature),
                            "feature_group": feature_group(feature),
                            "importance_mean": float(mean),
                            "importance_std": float(std),
                        }
                    )
        print(f"Completed explainability for {model_name}.")

    return pd.DataFrame(importance_rows), pd.DataFrame(performance_rows)


def summarize_importance(importance: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = (
        importance.groupby(["model", "scoring", "feature", "feature_label", "feature_group"], as_index=False)
        .agg(
            mean_importance=("importance_mean", "mean"),
            std_importance=("importance_mean", "std"),
            positive_fold_rate=("importance_mean", lambda s: float((s > 0).mean())),
            median_rank=(
                "importance_mean",
                lambda s: float(pd.Series(s).rank(ascending=False, method="average").median()),
            ),
        )
        .sort_values(["model", "scoring", "mean_importance"], ascending=[True, True, False])
    )

    # Rank features within each model/scoring combination by mean importance.
    summary["rank"] = summary.groupby(["model", "scoring"])["mean_importance"].rank(ascending=False, method="first")

    stability = (
        summary[summary["scoring"] == "average_precision"]
        .groupby(["feature", "feature_label", "feature_group"], as_index=False)
        .agg(
            models_with_positive_mean=("mean_importance", lambda s: int((s > 0).sum())),
            mean_importance_across_models=("mean_importance", "mean"),
            mean_positive_fold_rate=("positive_fold_rate", "mean"),
            best_rank_across_models=("rank", "min"),
        )
        .sort_values(["models_with_positive_mean", "mean_importance_across_models"], ascending=[False, False])
    )
    return summary, stability


def logistic_coefficients() -> pd.DataFrame:
    X, y, _, feature_columns = load_xy()
    specs = build_model_specs(include_xgboost=False, include_catboost=False)
    params_df = load_best_params()
    mode_params_json = params_df[params_df["model"] == "logistic_regression"]["best_params"].mode().iloc[0]
    params = json.loads(mode_params_json)
    estimator = clone(specs["logistic_regression"]["pipeline"])
    estimator.set_params(**params)
    estimator.fit(X, y)
    coefficients = estimator.named_steps["model"].coef_[0]
    rows = []
    for feature, coef in zip(feature_columns, coefficients):
        rows.append(
            {
                "feature": feature,
                "feature_label": feature_label(feature),
                "feature_group": feature_group(feature),
                "coefficient": float(coef),
                "absolute_coefficient": float(abs(coef)),
                "direction": "higher_risk" if coef > 0 else "lower_risk",
            }
        )
    return pd.DataFrame(rows).sort_values("absolute_coefficient", ascending=False)


def representative_case_profiles() -> pd.DataFrame:
    X, y, ids, feature_columns = load_xy()
    predictions = pd.read_csv(STEP5_RUN_DIR / "outer_fold_predictions.csv")
    best = predictions[predictions["model"] == "k_nearest_neighbours"].copy()
    best["case_type"] = np.select(
        [
            (best["y_true"] == 1) & (best["y_pred"] == 1),
            (best["y_true"] == 0) & (best["y_pred"] == 1),
            (best["y_true"] == 0) & (best["y_pred"] == 0),
            (best["y_true"] == 1) & (best["y_pred"] == 0),
        ],
        ["true_positive", "false_positive", "true_negative", "false_negative"],
        default="other",
    )
    best["distance_from_0_5"] = (best["y_score"] - 0.5).abs()
    selected = best.sort_values("distance_from_0_5").groupby("case_type", as_index=False).head(1)
    matrix = pd.concat([ids.rename("ID"), X, y.rename("loneliness_risk_ge4")], axis=1)
    merged = selected.merge(matrix, on="ID", how="left")

    # Add z-score style descriptions for the most stable features.
    feature_stats = X.agg(["median", "std"]).T
    rows = []
    descriptive_features = [
        "percent_sleep_mean",
        "waso_mean",
        "fragmentation_mean",
        "actigraph_sleep_mean",
        "percent_sleep_std",
    ]
    for _, row in merged.iterrows():
        for feature in descriptive_features:
            std = feature_stats.loc[feature, "std"]
            median = feature_stats.loc[feature, "median"]
            z_like = 0.0 if std == 0 or pd.isna(std) else (row[feature] - median) / std
            rows.append(
                {
                    "case_type": row["case_type"],
                    "ID": row["ID"],
                    "true_label": int(row["y_true"]),
                    "predicted_label": int(row["y_pred"]),
                    "predicted_score": float(row["y_score"]),
                    "feature": feature,
                    "feature_label": feature_label(feature),
                    "value": row[feature],
                    "dataset_median": median,
                    "std_scaled_deviation_from_median": z_like,
                    "interpretation_warning": "Descriptive profile only; not a local causal explanation.",
                }
            )
    return pd.DataFrame(rows)


def plot_importance(summary: pd.DataFrame, stability: pd.DataFrame, coefficients: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    for model_name in SELECTED_MODELS:
        subset = summary[(summary["model"] == model_name) & (summary["scoring"] == "average_precision")].head(10)
        subset = subset.sort_values("mean_importance")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(subset["feature_label"], subset["mean_importance"], xerr=subset["std_importance"].fillna(0), color="#2d6cdf")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Held-out permutation importance (PR-AUC decrease)")
        ax.set_title(f"Permutation Importance: {MODEL_LABELS.get(model_name, model_name)}")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"permutation_importance_{model_name}.png", dpi=180)
        plt.close(fig)

    stable = stability.head(10).sort_values("mean_importance_across_models")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(stable["feature_label"], stable["mean_importance_across_models"], color="#2a9d8f")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean PR-AUC permutation importance across selected models")
    ax.set_title("Cross-Model Explanation Stability")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "explanation_stability_top_features.png", dpi=180)
    plt.close(fig)

    coef = coefficients.head(10).sort_values("coefficient")
    colors = ["#b23a48" if x > 0 else "#3a6ea5" for x in coef["coefficient"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(coef["feature_label"], coef["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Standardised logistic regression coefficient")
    ax.set_title("Logistic Regression Coefficients")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "logistic_coefficients.png", dpi=180)
    plt.close(fig)


def write_markdown(summary: pd.DataFrame, stability: pd.DataFrame, coefficients: pd.DataFrame, path: Path) -> None:
    top_knn = summary[(summary["model"] == "k_nearest_neighbours") & (summary["scoring"] == "average_precision")].head(8)
    top_rf = summary[(summary["model"] == "random_forest") & (summary["scoring"] == "average_precision")].head(8)
    stable = stability.head(8)

    def table(rows: pd.DataFrame, cols: list[str]) -> list[str]:
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, row in rows.iterrows():
            values = []
            for col in cols:
                value = row[col]
                if isinstance(value, float):
                    values.append(f"{value:.4f}")
                else:
                    values.append(str(value))
            out.append("| " + " | ".join(values) + " |")
        return out

    lines = [
        "# Step 6 Explainability Results",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Method",
        "",
        "Because SHAP is not installed and the best model is KNN, this step uses held-out fold permutation importance as the primary explanation method. Logistic regression coefficients are also reported as an interpretable model-family comparison.",
        "",
        "Permutation importance is not causal evidence. It measures how much model performance changes when a feature is shuffled in held-out data.",
        "",
        "## Most Stable Features Across Selected Models",
        "",
    ]
    lines.extend(table(stable, ["feature_label", "feature_group", "models_with_positive_mean", "mean_importance_across_models", "mean_positive_fold_rate"]))
    lines.extend(["", "## KNN Top Permutation Features", ""])
    lines.extend(table(top_knn, ["feature_label", "feature_group", "mean_importance", "std_importance", "positive_fold_rate"]))
    lines.extend(["", "## Random Forest Top Permutation Features", ""])
    lines.extend(table(top_rf, ["feature_label", "feature_group", "mean_importance", "std_importance", "positive_fold_rate"]))
    lines.extend(["", "## Logistic Regression Largest Coefficients", ""])
    lines.extend(table(coefficients.head(8), ["feature_label", "feature_group", "coefficient", "direction"]))
    lines.extend(
        [
            "",
            "## Examiner Interpretation",
            "",
            "The explanation results should be interpreted cautiously because Step 5 showed weak discrimination. If a model barely predicts above baseline, its explanations can be unstable or reflect noise. The strongest dissertation argument is not that these features reliably detect loneliness risk, but that sleep-only actigraphy provides limited and unstable predictive information.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ensure_dirs()
    importance, performance = run_fold_permutation_importance()
    summary, stability = summarize_importance(importance)
    coefficients = logistic_coefficients()
    cases = representative_case_profiles()

    importance.to_csv(RUN_DIR / "permutation_importance_by_fold.csv", index=False)
    performance.to_csv(RUN_DIR / "explainability_fold_performance.csv", index=False)
    summary.to_csv(RUN_DIR / "feature_importance_summary.csv", index=False)
    stability.to_csv(RUN_DIR / "explanation_stability.csv", index=False)
    coefficients.to_csv(RUN_DIR / "logistic_coefficients.csv", index=False)
    cases.to_csv(RUN_DIR / "representative_case_profiles.csv", index=False)
    summary.to_csv(REPORT_TABLES_DIR / "step6_feature_importance_summary.csv", index=False)
    stability.to_csv(REPORT_TABLES_DIR / "step6_explanation_stability.csv", index=False)

    plot_importance(summary, stability, coefficients)
    write_markdown(summary, stability, coefficients, RUN_DIR / "explainability_results_summary.md")

    metadata = {
        "run_id": RUN_ID,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "selected_models": SELECTED_MODELS,
        "method": "held_out_fold_permutation_importance",
        "scoring": ["average_precision", "roc_auc"],
        "n_repeats": 12,
        "warning": "Explanations are model-behaviour summaries, not causal evidence.",
    }
    (RUN_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Step 6 explainability experiments completed.")
    print(f"Results saved to: {RUN_DIR}")
    print(f"Figures saved to: {FIGURE_DIR}")
    print("Top stable features:")
    print(stability.head(8).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
