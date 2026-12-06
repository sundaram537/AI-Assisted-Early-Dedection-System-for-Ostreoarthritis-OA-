
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    RandomizedSearchCV
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "longitudinal_womac_pairs.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

BASE_NUMERIC = (
    ["age_years"]
    + [f"pain_{i}" for i in range(1, 6)]
    + [f"stiffness_{i}" for i in range(1, 3)]
    + [f"function_{i}" for i in range(1, 18)]
)

PAIN = [f"pain_{i}" for i in range(1, 6)]
STIFFNESS = [f"stiffness_{i}" for i in range(1, 3)]
FUNCTION = [f"function_{i}" for i in range(1, 18)]

ENGINEERED = [
    "current_pain",
    "current_stiffness",
    "current_function",
    "current_total",
    "current_answered_items"
]

NUMERIC = BASE_NUMERIC + ENGINEERED
CATEGORICAL = ["sex", "knee_side"]
FEATURES = NUMERIC + CATEGORICAL

TARGET = "target_womac_total"


def calculate_metrics(actual, predicted):
    error = np.abs(actual - predicted)

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "within_5_points_percent": float((error <= 5).mean() * 100),
        "within_10_points_percent": float((error <= 10).mean() * 100),
        "within_15_points_percent": float((error <= 15).mean() * 100)
    }


def add_engineered_features(df):

    df = df.copy()

    items = PAIN + STIFFNESS + FUNCTION

    for col in items:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["current_pain"] = df[PAIN].sum(axis=1, min_count=1)
    df["current_stiffness"] = df[STIFFNESS].sum(
        axis=1, min_count=1
    )
    df["current_function"] = df[FUNCTION].sum(
        axis=1, min_count=1
    )

    df["current_total"] = df[items].sum(
        axis=1, min_count=1
    )

    df["current_answered_items"] = df[items].notna().sum(axis=1)

    return df


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATA)

    df = df.dropna(subset=[TARGET, "subjectkey"]).copy()

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    valid = df[TARGET].notna() & df[TARGET].between(0, 96)
    df = df.loc[valid].copy()

    # Create features using only current questionnaire answers
    df = add_engineered_features(df)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    groups = df["subjectkey"].copy()

    # Keep exactly the same participant-level split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    groups_train = groups.iloc[train_idx]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training participants:", groups_train.nunique())
    print("Testing participants:", groups.iloc[test_idx].nunique())
    print("Number of features:", len(FEATURES))

    # Evaluate the previously saved tuned model on the same test records
    old_model_path = (
        MODEL_DIR / "womac_next_visit_xgboost_tuned.joblib"
    )

    old_predictions = None

    if old_model_path.exists():

        print("\nEvaluating previous tuned model...")

        old_bundle = joblib.load(old_model_path)
        old_pipeline = old_bundle["pipeline"]
        old_features = old_bundle["features"]

        old_predictions = np.clip(
            old_pipeline.predict(X_test[old_features]),
            0,
            96
        )

        old_metrics = calculate_metrics(y_test, old_predictions)

        print("Previous tuned model:", old_metrics)

    # Preprocessing
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocess = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL)
    ])

    base_model = XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        eval_metric="rmse"
    )

    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("model", base_model)
    ])

    parameters = {
        "model__n_estimators": [300, 450, 600, 800],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5, 7],
        "model__reg_lambda": [1, 2, 3, 5, 10]
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=30,
        scoring="neg_mean_absolute_error",
        cv=GroupKFold(n_splits=5),
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    print("\nStarting feature-engineered XGBoost tuning...")

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    best_model = search.best_estimator_

    predictions = np.clip(
        best_model.predict(X_test),
        0,
        96
    )

    new_metrics = calculate_metrics(y_test, predictions)

    print("\n===== IMPROVED MODEL RESULTS =====")
    print("Best CV MAE:", -search.best_score_)

    for metric, value in new_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nBest parameters:")
    print(search.best_params_)

    # Save model separately
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    joblib.dump(
        {
            "pipeline": best_model,
            "features": FEATURES,
            "numeric_features": NUMERIC,
            "categorical_features": CATEGORICAL,
            "target_range": [0, 96],
            "model_type": "Feature-engineered XGBoost regression"
        },
        MODEL_DIR / "womac_next_visit_xgboost_improved.joblib"
    )

    # Save predictions
    prediction_df = pd.DataFrame({
        "actual_womac": y_test.to_numpy(),
        "improved_predicted_womac": predictions,
        "absolute_error": np.abs(y_test.to_numpy() - predictions)
    })

    if old_predictions is not None:
        prediction_df["previous_predicted_womac"] = old_predictions

    prediction_df.to_csv(
        REPORT_DIR / "improved_test_predictions.csv",
        index=False
    )

    # Evaluate performance by target score group
    group_labels = np.select(
        [
            y_test.to_numpy() == 0,
            (y_test.to_numpy() > 0) & (y_test.to_numpy() <= 10),
            (y_test.to_numpy() > 10) & (y_test.to_numpy() <= 20),
            (y_test.to_numpy() > 20) & (y_test.to_numpy() <= 40),
            (y_test.to_numpy() > 40) & (y_test.to_numpy() <= 60),
            y_test.to_numpy() > 60
        ],
        [
            "0",
            "1-10",
            "11-20",
            "21-40",
            "41-60",
            "61-96"
        ],
        default="Other"
    )

    prediction_df["score_group"] = group_labels

    group_results = []

    for name, part in prediction_df.groupby("score_group"):

        group_results.append({
            "score_group": name,
            "records": len(part),
            "MAE": float(
                mean_absolute_error(
                    part["actual_womac"],
                    part["improved_predicted_womac"]
                )
            ),
            "RMSE": float(
                np.sqrt(
                    mean_squared_error(
                        part["actual_womac"],
                        part["improved_predicted_womac"]
                    )
                )
            )
        })

    pd.DataFrame(group_results).to_csv(
        REPORT_DIR / "improved_score_group_metrics.csv",
        index=False
    )

    results = {
        "model": "Feature-engineered XGBoost",
        "features": FEATURES,
        "cross_validation_MAE": float(-search.best_score_),
        "test_metrics": new_metrics,
        "previous_tuned_model_metrics": (
            old_metrics if old_predictions is not None else None
        ),
        "best_parameters": search.best_params_,
        "test_records": len(X_test),
        "test_participants": int(groups.iloc[test_idx].nunique())
    }

    (REPORT_DIR / "improved_model_metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\n===== MODEL COMPARISON =====")

    if old_predictions is not None:
        print("Previous tuned model MAE:", old_metrics["MAE"])
        print("Improved model MAE:", new_metrics["MAE"])
        print("Previous tuned model R2:", old_metrics["R2"])
        print("Improved model R2:", new_metrics["R2"])

    print("\nSaved files:")
    print("models/womac_next_visit_xgboost_improved.joblib")
    print("reports/improved_model_metrics.json")
    print("reports/improved_test_predictions.csv")
    print("reports/improved_score_group_metrics.csv")

    print("\nFeature-engineered model training completed.")


if __name__ == "__main__":
    main()
