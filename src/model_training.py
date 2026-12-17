"""Model training, cross-validation, hyperparameter tuning, and evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

PROCESSED_TRAIN_PATH = Path("data/processed/train_cleaned.csv")
MODELS_DIR = Path("models")
ASSETS_DIR = Path("assets")
MODEL_PATH = MODELS_DIR / "flight_fare_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

CATEGORICAL_FEATURES = ["Airline", "Source", "Destination", "Additional_Info"]
NUMERIC_FEATURES = [
    "Total_Stops_Num",
    "Journey_Day",
    "Journey_Month",
    "Journey_Weekday",
    "Is_Weekend",
    "Dep_Hour",
    "Dep_Min",
    "Arrival_Hour",
    "Arrival_Min",
    "Arrival_Next_Day",
    "Duration_Mins",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "Price"
RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for categorical and numeric features."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics: RMSE, MAE, R2, and MAPE (%)."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
    }


def get_candidate_models() -> Dict[str, Any]:
    """Return baseline and candidate regression estimators to compare."""
    return {
        "Dummy (Median Baseline)": DummyRegressor(strategy="median"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def benchmark_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline]]:
    """Train, cross-validate, and evaluate all candidate models on identical splits."""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    records: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}

    for name, estimator in get_candidate_models().items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", estimator)]
        )

        # 5-fold CV RMSE & R2 on training split only
        cv_rmses: List[float] = []
        cv_r2s: List[float] = []
        for fold_tr_idx, fold_va_idx in cv.split(X_train):
            X_tr_fold = X_train.iloc[fold_tr_idx]
            y_tr_fold = y_train.iloc[fold_tr_idx]
            X_va_fold = X_train.iloc[fold_va_idx]
            y_va_fold = y_train.iloc[fold_va_idx]

            fold_pipe = Pipeline(
                steps=[("preprocessor", build_preprocessor()), ("model", estimator)]
            )
            fold_pipe.fit(X_tr_fold, y_tr_fold)
            fold_pred = fold_pipe.predict(X_va_fold)
            cv_rmses.append(root_mean_squared_error(y_va_fold, fold_pred))
            cv_r2s.append(r2_score(y_va_fold, fold_pred))

        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0

        train_pred = pipeline.predict(X_train)
        t1 = time.perf_counter()
        val_pred = pipeline.predict(X_val)
        infer_ms = (time.perf_counter() - t1) * 1000.0

        train_metrics = evaluate_predictions(y_train.to_numpy(), train_pred)
        val_metrics = evaluate_predictions(y_val.to_numpy(), val_pred)

        records.append(
            {
                "model_name": name,
                "cv_rmse_mean": float(np.mean(cv_rmses)),
                "cv_rmse_std": float(np.std(cv_rmses)),
                "cv_r2_mean": float(np.mean(cv_r2s)),
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2"],
                "val_rmse": val_metrics["rmse"],
                "val_mae": val_metrics["mae"],
                "val_r2": val_metrics["r2"],
                "val_mape_pct": val_metrics["mape_pct"],
                "fit_time_sec": fit_time,
                "val_infer_ms": infer_ms,
            }
        )
        fitted_pipelines[name] = pipeline

    results_df = pd.DataFrame(records).sort_values("val_rmse", ascending=True).reset_index(drop=True)
    return results_df, fitted_pipelines


def tune_top_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline]]:
    """Run RandomizedSearchCV on top ensemble families to reduce overfitting."""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    search_specs = {
        "Random Forest (Tuned)": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [150, 250, 350],
                "model__max_depth": [12, 16, 20, 25, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [0.6, 0.8, 1.0],
            },
        ),
        "Extra Trees (Tuned)": (
            ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [150, 250, 350],
                "model__max_depth": [15, 20, 25, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [0.7, 0.85, 1.0],
            },
        ),
        "Hist Gradient Boosting (Tuned)": (
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__max_iter": [200, 300, 500],
                "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "model__max_depth": [6, 8, 10, None],
                "model__min_samples_leaf": [10, 20, 30],
                "model__l2_regularization": [0.0, 0.1, 1.0],
            },
        ),
    }

    tuned_records: List[Dict[str, Any]] = []
    tuned_pipelines: Dict[str, Pipeline] = {}

    for name, (estimator, param_dist) in search_specs.items():
        base_pipe = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", estimator)]
        )
        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=param_dist,
            n_iter=12,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0

        best_pipe = search.best_estimator_
        train_pred = best_pipe.predict(X_train)
        t1 = time.perf_counter()
        val_pred = best_pipe.predict(X_val)
        infer_ms = (time.perf_counter() - t1) * 1000.0

        train_metrics = evaluate_predictions(y_train.to_numpy(), train_pred)
        val_metrics = evaluate_predictions(y_val.to_numpy(), val_pred)

        # Retrieve fold std from best_index_
        best_idx = search.best_index_
        cv_rmse_mean = float(-search.cv_results_["mean_test_score"][best_idx])
        cv_rmse_std = float(search.cv_results_["std_test_score"][best_idx])

        tuned_records.append(
            {
                "model_name": name,
                "cv_rmse_mean": cv_rmse_mean,
                "cv_rmse_std": cv_rmse_std,
                "cv_r2_mean": np.nan,
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2"],
                "val_rmse": val_metrics["rmse"],
                "val_mae": val_metrics["mae"],
                "val_r2": val_metrics["r2"],
                "val_mape_pct": val_metrics["mape_pct"],
                "fit_time_sec": fit_time,
                "val_infer_ms": infer_ms,
                "best_params": search.best_params_,
            }
        )
        tuned_pipelines[name] = best_pipe

    tuned_df = pd.DataFrame(tuned_records).sort_values("val_rmse", ascending=True).reset_index(drop=True)
    return tuned_df, tuned_pipelines


def save_diagnostic_charts(
    all_results: pd.DataFrame,
    best_model_name: str,
    best_val_pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> None:
    """Save comparison, residual/actual-vs-pred, and feature importance charts."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model Comparison Chart (Validation RMSE & R2)
    plot_df = all_results.sort_values("val_rmse", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.barplot(
        data=plot_df,
        y="model_name",
        x="val_rmse",
        hue="model_name",
        palette="viridis",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Validation RMSE by Model (Lower is Better)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Validation RMSE (INR)")
    axes[0].set_ylabel("Model")

    r2_df = all_results.sort_values("val_r2", ascending=False)
    sns.barplot(
        data=r2_df,
        y="model_name",
        x="val_r2",
        hue="model_name",
        palette="mako",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Validation R² Score by Model (Higher is Better)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Validation R² Score")
    axes[1].set_ylabel("")
    axes[1].set_xlim(min(0.0, r2_df["val_r2"].min() - 0.05), 1.0)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "model_01_comparison.png")
    plt.close()

    # 2. Actual vs Predicted & Residual Distribution for Best Model
    val_pred = best_val_pipeline.predict(X_val)
    residuals = y_val.to_numpy() - val_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].scatter(y_val, val_pred, alpha=0.45, s=22, color="#2b6cb0", edgecolor="none")
    max_val = max(float(y_val.max()), float(val_pred.max()))
    min_val = min(float(y_val.min()), float(val_pred.min()))
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", lw=1.8, label="Perfect Prediction (y = x)")
    axes[0].set_title(f"Actual vs. Predicted Prices ({best_model_name})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Actual Price (INR)")
    axes[0].set_ylabel("Predicted Price (INR)")
    axes[0].legend()

    sns.histplot(residuals, bins=50, kde=True, color="#dd6b20", ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--", lw=1.5, label="Zero Error")
    axes[1].set_title(f"Validation Residual Distribution ({best_model_name})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Residual = Actual - Predicted (INR)")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "model_02_actual_vs_predicted.png")
    plt.close()

    # 3. Feature Importance (if supported by final estimator)
    preprocessor = best_val_pipeline.named_steps["preprocessor"]
    estimator = best_val_pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        feature_names = preprocessor.get_feature_names_out()
        clean_names = [fn.replace("cat__", "").replace("num__", "") for fn in feature_names]
        imp_df = (
            pd.DataFrame({"feature": clean_names, "importance": estimator.feature_importances_})
            .sort_values("importance", ascending=False)
            .head(15)
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=imp_df,
            y="feature",
            x="importance",
            hue="feature",
            palette="Blues_r",
            legend=False,
            ax=ax,
        )
        ax.set_title(f"Top 15 Feature Importances ({best_model_name})", fontsize=13, fontweight="bold")
        ax.set_xlabel("Relative Importance")
        ax.set_ylabel("Feature")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "model_03_feature_importance.png")
        plt.close()


def train_and_save_best_model() -> Dict[str, Any]:
    """Run full Phase 4 training, evaluation, tuning, diagnostics, and persistence."""
    df = pd.read_csv(PROCESSED_TRAIN_PATH)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    # Strict featurization ordering: split BEFORE fitting any preprocessor
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    print(f"Loaded cleaned training dataset: {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"Train split: {len(X_train)} rows | Validation split: {len(X_val)} rows")

    base_results, base_pipes = benchmark_models(X_train, y_train, X_val, y_val)
    print("\n=== Baseline & Candidate Model Comparison (Hold-out Validation) ===")
    print(base_results.round(4).to_string(index=False))

    tuned_results, tuned_pipes = tune_top_models(X_train, y_train, X_val, y_val)
    print("\n=== Hyperparameter-Tuned Ensemble Models ===")
    print(tuned_results.drop(columns=["best_params"]).round(4).to_string(index=False))

    for _, row in tuned_results.iterrows():
        print(f"Best params for {row['model_name']}: {row['best_params']}")

    # Combine all models (excluding Dummy from selection, though keeping in table)
    all_results = pd.concat(
        [base_results, tuned_results.drop(columns=["best_params"])],
        ignore_index=True,
    ).sort_values("val_rmse", ascending=True).reset_index(drop=True)

    all_pipes = {**base_pipes, **tuned_pipes}
    best_row = all_results.iloc[0]
    best_model_name = str(best_row["model_name"])
    best_val_pipeline = all_pipes[best_model_name]

    # Save diagnostic charts using strictly the hold-out validation split
    save_diagnostic_charts(all_results, best_model_name, best_val_pipeline, X_val, y_val)

    # Refit the winning pipeline configuration on 100% of cleaned training data for deployment
    from sklearn.base import clone

    final_pipeline = clone(best_val_pipeline)
    final_pipeline.fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)
    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

    # Extract top feature importances if available
    top_features: List[Dict[str, float]] = []
    final_est = final_pipeline.named_steps["model"]
    if hasattr(final_est, "feature_importances_"):
        feat_names = [
            fn.replace("cat__", "").replace("num__", "")
            for fn in final_pipeline.named_steps["preprocessor"].get_feature_names_out()
        ]
        imp_pairs = sorted(
            zip(feat_names, final_est.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )[:15]
        top_features = [{"feature": f, "importance": round(float(v), 6)} for f, v in imp_pairs]

    metadata = {
        "best_model_name": best_model_name,
        "dataset_rows_total": int(len(df)),
        "train_split_rows": int(len(X_train)),
        "val_split_rows": int(len(X_val)),
        "val_metrics": {
            "rmse": round(float(best_row["val_rmse"]), 4),
            "mae": round(float(best_row["val_mae"]), 4),
            "r2": round(float(best_row["val_r2"]), 4),
            "mape_pct": round(float(best_row["val_mape_pct"]), 4),
        },
        "train_split_metrics": {
            "rmse": round(float(best_row["train_rmse"]), 4),
            "r2": round(float(best_row["train_r2"]), 4),
        },
        "cv_rmse_mean": round(float(best_row["cv_rmse_mean"]), 4),
        "cv_rmse_std": round(float(best_row["cv_rmse_std"]), 4),
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "feature_categories": {
            col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_FEATURES
        },
        "top_features": top_features,
        "model_file": str(MODEL_PATH),
        "model_size_mb": round(model_size_mb, 3),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSelected Best Model: {best_model_name}")
    print(f"Hold-out Validation -> RMSE: {metadata['val_metrics']['rmse']:.2f} | MAE: {metadata['val_metrics']['mae']:.2f} | R2: {metadata['val_metrics']['r2']:.4f} | MAPE: {metadata['val_metrics']['mape_pct']:.2f}%")
    print(f"Saved production model (refit on all {len(df)} rows) to: {MODEL_PATH} ({model_size_mb:.2f} MB)")
    print(f"Saved model metadata to: {METADATA_PATH}")
    return metadata


if __name__ == "__main__":
    train_and_save_best_model()
