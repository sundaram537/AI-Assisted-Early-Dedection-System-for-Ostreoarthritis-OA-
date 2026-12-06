
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "longitudinal_womac_pairs.csv"
CLEAN_DATA = ROOT / "data" / "processed" / "cleaned_womac_long.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_PATH = MODEL_DIR / "womac_next_visit_xgboost_improved.joblib"
OLD_MODEL_PATH = MODEL_DIR / "womac_next_visit_xgboost_tuned.joblib"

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


def calculate_metrics(actual, predicted):
    error = np.abs(actual - predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "Within ±5 points (%)": (error <= 5).mean() * 100,
        "Within ±10 points (%)": (error <= 10).mean() * 100,
        "Within ±15 points (%)": (error <= 15).mean() * 100
    }


def main():
    print("Loading processed dataset...")

    df = pd.read_csv(DATA)

    # Reproduce the exact filtering used in tune_model.py
    df = df.dropna(subset=[TARGET, "subjectkey"]).copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    valid = df[TARGET].notna() & df[TARGET].between(0, 96)
    df = df.loc[valid].copy()

    df = add_engineered_features(df)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    groups = df["subjectkey"].copy()

    # Reproduce the exact participant-level test split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    test_df = df.iloc[test_idx].copy().reset_index(drop=True)
    X_test = X.iloc[test_idx].copy()
    y_test = y.iloc[test_idx].to_numpy()

    print("Test records:", len(test_df))
    print("Test participants:", test_df["subjectkey"].nunique())

    # Load the already-trained improved model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    bundle = joblib.load(MODEL_PATH)
    model = bundle["pipeline"]
    model_features = bundle["features"]

    improved_predictions = np.clip(
        model.predict(X_test[model_features]),
        0,
        96
    )

    # Keep the original test-record identifiers
    results = test_df[
        [
            "subjectkey",
            "knee_side",
            "current_visit",
            "target_next_visit"
        ]
    ].copy()

    results["actual_womac"] = y_test
    results["improved_predicted_womac"] = improved_predictions

    # Load current complete WOMAC scores for the baseline
    print("\nLoading current WOMAC scores...")

    clean = pd.read_csv(CLEAN_DATA)

    # Support either possible visit-column name
    if "visit" in clean.columns:
        clean = clean.rename(columns={"visit": "current_visit"})
    elif "current_visit" not in clean.columns:
        raise ValueError(
            "Could not find 'visit' or 'current_visit' in cleaned data."
        )

    required = [
        "subjectkey",
        "knee_side",
        "current_visit",
        "womac_total_current"
    ]

    missing = [col for col in required if col not in clean.columns]
    if missing:
        raise ValueError(f"Missing columns in cleaned data: {missing}")

    clean["subjectkey"] = clean["subjectkey"].astype(str)
    results["subjectkey"] = results["subjectkey"].astype(str)

    current_scores = clean[required].copy()

    results = results.merge(
        current_scores,
        on=["subjectkey", "knee_side", "current_visit"],
        how="left",
        validate="one_to_one"
    )

    # Baseline: current complete WOMAC score predicts next-visit score
    results["baseline_current_score"] = results["womac_total_current"]

    # Compare only records with a complete current WOMAC score
    common = results.dropna(
        subset=["baseline_current_score", "actual_womac"]
    ).copy()

    if len(common) == 0:
        raise ValueError(
            "No records have complete current WOMAC scores. "
            "Check the cleaned data visit column and score column."
        )

    actual = common["actual_womac"].to_numpy()

    print("\n======================================")
    print("FAIR COMPARISON: SAME TEST RECORDS")
    print("======================================")
    print("Common test records:", len(common))
    print(
        "Participants:",
        common["subjectkey"].nunique()
    )

    baseline_metrics = calculate_metrics(
        actual,
        common["baseline_current_score"].to_numpy()
    )

    improved_metrics = calculate_metrics(
        actual,
        common["improved_predicted_womac"].to_numpy()
    )

    comparison = pd.DataFrame(
        [baseline_metrics, improved_metrics],
        index=["Current WOMAC baseline", "Improved XGBoost"]
    )

    print("\n", comparison.round(4).to_string())

    # Also evaluate the previous tuned model on the same records
    if OLD_MODEL_PATH.exists():
        old_bundle = joblib.load(OLD_MODEL_PATH)
        old_model = old_bundle["pipeline"]
        old_features = old_bundle["features"]

        old_predictions = np.clip(
            old_model.predict(X_test[old_features]),
            0,
            96
        )

        results["previous_tuned_prediction"] = old_predictions

        old_common = results.dropna(
            subset=["baseline_current_score", "actual_womac"]
        )

        old_metrics = calculate_metrics(
            old_common["actual_womac"].to_numpy(),
            old_common["previous_tuned_prediction"].to_numpy()
        )

        comparison.loc["Previous tuned XGBoost"] = old_metrics

        print("\nIncluding previous tuned model:")
        print(comparison.round(4).to_string())

    # Save detailed records and comparison metrics
    REPORT_DIR.mkdir(exist_ok=True)

    output_path = REPORT_DIR / "baseline_comparison_predictions.csv"
    results.to_csv(output_path, index=False)

    metrics_path = REPORT_DIR / "baseline_comparison_metrics.csv"
    comparison.to_csv(metrics_path)

    print("\nSaved detailed predictions:")
    print(output_path)

    print("\nSaved comparison metrics:")
    print(metrics_path)

    print("\nComparison completed successfully.")


if __name__ == "__main__":
    main()
