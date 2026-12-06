
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed" / "longitudinal_womac_pairs.csv"
)

PREDICTIONS_FILE = (
    ROOT / "reports" / "baseline_comparison_predictions.csv"
)

TRANSITIONS_FILE = (
    ROOT / "reports" / "severe_transition_details.csv"
)

EXISTING_MODEL_FILE = (
    ROOT / "models" / "womac_next_visit_xgboost_improved.joblib"
)

NEW_MODEL_FILE = (
    ROOT / "models" / "womac_delta_xgboost.joblib"
)

REPORT_DIR = ROOT / "reports"

KEYS = [
    "subjectkey",
    "knee_side",
    "current_visit",
    "target_next_visit"
]

PAIN = [f"pain_{i}" for i in range(1, 6)]

STIFFNESS = [
    f"stiffness_{i}" for i in range(1, 3)
]

FUNCTION = [
    f"function_{i}" for i in range(1, 18)
]

ITEMS = PAIN + STIFFNESS + FUNCTION


# ============================================================
# 2. METRICS FUNCTION
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    valid = (
        np.isfinite(actual)
        & np.isfinite(predicted)
    )

    actual = actual[valid]

    predicted = predicted[valid]

    if len(actual) == 0:
        return None

    error = predicted - actual

    absolute_error = np.abs(error)

    return {

        "Records": len(actual),

        "MAE": mean_absolute_error(
            actual,
            predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        ),

        "R2": (
            r2_score(actual, predicted)
            if len(actual) >= 2
            and np.unique(actual).size > 1
            else np.nan
        ),

        "Bias": np.mean(error),

        "Median_Absolute_Error": np.median(
            absolute_error
        ),

        "Within_5_Percent": np.mean(
            absolute_error <= 5
        ) * 100,

        "Within_10_Percent": np.mean(
            absolute_error <= 10
        ) * 100,

        "Within_15_Percent": np.mean(
            absolute_error <= 15
        ) * 100,

        "Underprediction_Percent": np.mean(
            error < 0
        ) * 100,

        "Overprediction_Percent": np.mean(
            error > 0
        ) * 100
    }


# ============================================================
# 3. LOAD EXISTING MODEL AND DATA
# ============================================================

print("\nLoading existing model and datasets...")

if not EXISTING_MODEL_FILE.exists():
    raise FileNotFoundError(EXISTING_MODEL_FILE)

if not DATA_FILE.exists():
    raise FileNotFoundError(DATA_FILE)

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

if not TRANSITIONS_FILE.exists():
    raise FileNotFoundError(TRANSITIONS_FILE)


saved_model = joblib.load(
    EXISTING_MODEL_FILE
)

features = saved_model["features"]

numeric_features = saved_model["numeric_features"]

categorical_features = saved_model["categorical_features"]

print(
    "Number of model features:",
    len(features)
)

df = pd.read_csv(DATA_FILE)

test_reference = pd.read_csv(
    PREDICTIONS_FILE
)

transition_data = pd.read_csv(
    TRANSITIONS_FILE
)

print(
    "Longitudinal records:",
    len(df)
)

print(
    "Existing test prediction records:",
    len(test_reference)
)


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

required_data_columns = (
    KEYS
    + ITEMS
    + [
        "age_years",
        "sex",
        "target_womac_total"
    ]
)

for col in required_data_columns:

    if col not in df.columns:

        raise ValueError(
            f"Missing dataset column: {col}"
        )


required_prediction_columns = (
    KEYS
    + [
        "actual_womac",
        "baseline_current_score",
        "improved_predicted_womac"
    ]
)

for col in required_prediction_columns:

    if col not in test_reference.columns:

        raise ValueError(
            f"Missing prediction column: {col}"
        )


required_transition_columns = (
    KEYS
    + [
        "current_group",
        "next_group",
        "transition"
    ]
)

for col in required_transition_columns:

    if col not in transition_data.columns:

        raise ValueError(
            f"Missing transition column: {col}"
        )


# ============================================================
# 5. PREPARE DATA TYPES
# ============================================================

print("\nPreparing data types...")

for col in ITEMS + [
    "age_years",
    "target_womac_total"
]:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


for col in [
    "actual_womac",
    "baseline_current_score",
    "improved_predicted_womac"
]:

    test_reference[col] = pd.to_numeric(
        test_reference[col],
        errors="coerce"
    )


for col in KEYS:

    df[col] = (
        df[col].astype(str).str.strip()
    )

    test_reference[col] = (
        test_reference[col].astype(str).str.strip()
    )

    transition_data[col] = (
        transition_data[col].astype(str).str.strip()
    )


# Check duplicate records

if df.duplicated(KEYS).any():

    raise ValueError(
        "Duplicate records found in longitudinal data."
    )


if test_reference.duplicated(KEYS).any():

    raise ValueError(
        "Duplicate records found in prediction data."
    )


if transition_data.duplicated(KEYS).any():

    raise ValueError(
        "Duplicate records found in transition data."
    )


# ============================================================
# 6. CALCULATE ENGINEERED FEATURES
# ============================================================

print("\nCalculating engineered WOMAC features...")

df["current_pain"] = df[PAIN].sum(
    axis=1,
    min_count=1
)

df["current_stiffness"] = df[STIFFNESS].sum(
    axis=1,
    min_count=1
)

df["current_function"] = df[FUNCTION].sum(
    axis=1,
    min_count=1
)

df["current_total"] = df[ITEMS].sum(
    axis=1,
    min_count=1
)

df["current_answered_items"] = (
    df[ITEMS].notna().sum(axis=1)
)


# ============================================================
# 7. CALCULATE COMPLETE WOMAC AND DELTA TARGET
# ============================================================

print("\nCreating delta target...")

df["current_complete_total"] = df[ITEMS].sum(
    axis=1,
    min_count=24
)

df["delta_target"] = (
    df["target_womac_total"]
    - df["current_complete_total"]
)


complete = df[
    (df["current_answered_items"] == 24)
    &
    (df["current_complete_total"].between(0, 96))
    &
    (df["target_womac_total"].between(0, 96))
].copy()


complete = complete.dropna(
    subset=[
        "current_complete_total",
        "target_womac_total",
        "delta_target"
    ]
)


print(
    "Complete current questionnaires:",
    len(complete)
)

print(
    "Delta target minimum:",
    complete["delta_target"].min()
)

print(
    "Delta target maximum:",
    complete["delta_target"].max()
)

print(
    "Mean delta:",
    round(complete["delta_target"].mean(), 3)
)


# ============================================================
# 8. PRESERVE EXISTING PATIENT-LEVEL TEST SPLIT
# ============================================================

print("\nPreserving existing test participants...")

test_subjects = set(
    test_reference["subjectkey"].unique()
)


train_data = complete[
    ~complete["subjectkey"].isin(test_subjects)
].copy()


print(
    "Existing test participants:",
    len(test_subjects)
)

print(
    "Delta training records:",
    len(train_data)
)

print(
    "Delta training participants:",
    train_data["subjectkey"].nunique()
)


overlap = (
    set(train_data["subjectkey"].unique())
    & test_subjects
)


if len(overlap) > 0:

    raise ValueError(
        "Participant overlap detected!"
    )


print("Participant overlap: 0")


# ============================================================
# 9. PREPARE EXACT COMMON TEST RECORDS
# ============================================================

print("\nPreparing common test records...")

test_features = complete[
    complete["subjectkey"].isin(test_subjects)
].copy()


# IMPORTANT:
# knee_side is already a key column.
# Do not add it a second time through features.

merge_features = [
    col for col in features
    if col not in KEYS
]


test_feature_columns = (
    KEYS
    + merge_features
    + [
        "current_complete_total",
        "delta_target"
    ]
)


common = test_reference.dropna(
    subset=[
        "baseline_current_score",
        "actual_womac",
        "improved_predicted_womac"
    ]
).copy()


common = common.merge(
    test_features[test_feature_columns],
    on=KEYS,
    how="inner",
    validate="one_to_one"
)


print(
    "Common test records:",
    len(common)
)

print(
    "Common test participants:",
    common["subjectkey"].nunique()
)


if len(common) == 0:

    raise ValueError(
        "No common test records found."
    )


if common.columns.duplicated().any():

    raise ValueError(
        "Duplicate columns found after test merge."
    )


if common["subjectkey"].isin(
    train_data["subjectkey"]
).any():

    raise ValueError(
        "Training/test participant leakage detected."
    )


# Verify that the model input columns are available.

for col in features:

    if col not in common.columns:

        raise ValueError(
            f"Missing model feature in test data: {col}"
        )


# ============================================================
# 10. TRAIN DELTA XGBOOST MODEL
# ============================================================

print("\nTraining delta-based XGBoost model...")

# Clone the original pipeline:
# same preprocessing, same XGBoost configuration.
# Only the training target changes to delta.

delta_pipeline = clone(
    saved_model["pipeline"]
)


X_train = train_data[features]

y_train = train_data["delta_target"]

X_test = common[features]


delta_pipeline.fit(
    X_train,
    y_train
)


print("Delta model training completed.")


# ============================================================
# 11. PREDICT DELTA AND NEXT WOMAC SCORE
# ============================================================

print("\nGenerating delta predictions...")

predicted_delta = delta_pipeline.predict(
    X_test
)


predicted_next_raw = (
    common["current_complete_total"].to_numpy()
    + predicted_delta
)


predicted_next = np.clip(
    predicted_next_raw,
    0,
    96
)


common["delta_predicted_change"] = predicted_delta

common["delta_predicted_womac_raw"] = (
    predicted_next_raw
)

common["delta_predicted_womac"] = (
    predicted_next
)


print("Delta predictions generated.")


# ============================================================
# 12. MERGE TRANSITION CATEGORIES
# ============================================================

print("\nMatching transition categories...")

common = common.merge(
    transition_data[
        KEYS
        + [
            "current_group",
            "next_group",
            "transition"
        ]
    ],
    on=KEYS,
    how="left",
    validate="one_to_one"
)


if common["transition"].isna().any():

    raise ValueError(
        "Some test records could not be matched to transition categories."
    )


# ============================================================
# 13. OVERALL THREE-MODEL COMPARISON
# ============================================================

print("\n============================================")
print("FINAL OVERALL COMPARISON")
print("============================================")


models = {

    "Current WOMAC Baseline":
        "baseline_current_score",

    "Existing Improved XGBoost":
        "improved_predicted_womac",

    "New Delta XGBoost":
        "delta_predicted_womac"

}


overall_rows = []


for model_name, prediction_column in models.items():

    metrics = calculate_metrics(
        common["actual_womac"],
        common[prediction_column]
    )

    metrics["Model"] = model_name

    overall_rows.append(metrics)


overall_results = pd.DataFrame(
    overall_rows
)


# ============================================================
# 14. COMPARISON BY ALL TRANSITIONS
# ============================================================

print("\n============================================")
print("TRANSITION-BASED COMPARISON")
print("============================================")


transition_rows = []


for transition_name, part in common.groupby(
    "transition",
    observed=True
):

    for model_name, prediction_column in models.items():

        metrics = calculate_metrics(
            part["actual_womac"],
            part[prediction_column]
        )

        metrics["Transition"] = transition_name

        metrics["Participants"] = (
            part["subjectkey"].nunique()
        )

        metrics["Model"] = model_name

        transition_rows.append(metrics)


transition_results = pd.DataFrame(
    transition_rows
)


# ============================================================
# 15. TRANSITIONS INTO SEVERE
# ============================================================

print("\n============================================")
print("SEVERE TRANSITION COMPARISON")
print("============================================")


severe = common[
    (common["current_group"] != "Severe")
    &
    (common["next_group"] == "Severe")
].copy()


severe_rows = []


for transition_name, part in severe.groupby(
    "transition",
    observed=True
):

    for model_name, prediction_column in models.items():

        metrics = calculate_metrics(
            part["actual_womac"],
            part[prediction_column]
        )

        metrics["Transition"] = transition_name

        metrics["Participants"] = (
            part["subjectkey"].nunique()
        )

        metrics["Model"] = model_name

        severe_rows.append(metrics)


severe_results = pd.DataFrame(
    severe_rows
)


# ============================================================
# 16. SEVERE TO SEVERE CONTROL GROUP
# ============================================================

print("\n============================================")
print("SEVERE TO SEVERE COMPARISON")
print("============================================")


stable_severe = common[
    common["transition"] == "Severe -> Severe"
].copy()


stable_rows = []


for model_name, prediction_column in models.items():

    metrics = calculate_metrics(
        stable_severe["actual_womac"],
        stable_severe[prediction_column]
    )

    metrics["Transition"] = "Severe -> Severe"

    metrics["Participants"] = (
        stable_severe["subjectkey"].nunique()
    )

    metrics["Model"] = model_name

    stable_rows.append(metrics)


stable_results = pd.DataFrame(
    stable_rows
)


# ============================================================
# 17. SAVE INDIVIDUAL PREDICTIONS
# ============================================================

prediction_columns = (
    KEYS
    + [
        "current_complete_total",
        "actual_womac",
        "baseline_current_score",
        "improved_predicted_womac",
        "delta_predicted_change",
        "delta_predicted_womac_raw",
        "delta_predicted_womac",
        "current_group",
        "next_group",
        "transition"
    ]
)


individual_results = common[
    prediction_columns
].copy()


# ============================================================
# 18. SAVE NEW MODEL SEPARATELY
# ============================================================

print("\nSaving new delta model...")

joblib.dump(
    {
        "pipeline": delta_pipeline,

        "features": features,

        "numeric_features": numeric_features,

        "categorical_features": categorical_features,

        "target_range": [0, 96],

        "model_type": "XGBoost WOMAC delta regression",

        "delta_definition":
            "next_visit_womac - current_womac",

        "training_records": int(len(train_data)),

        "training_participants": int(
            train_data["subjectkey"].nunique()
        ),

        "test_records": int(len(common)),

        "test_participants": int(
            common["subjectkey"].nunique()
        )
    },
    NEW_MODEL_FILE
)


# ============================================================
# 19. SAVE REPORTS
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


overall_results.to_csv(
    REPORT_DIR / "delta_model_overall_comparison.csv",
    index=False
)


transition_results.to_csv(
    REPORT_DIR / "delta_model_transition_comparison.csv",
    index=False
)


severe_results.to_csv(
    REPORT_DIR / "delta_model_severe_entry_comparison.csv",
    index=False
)


stable_results.to_csv(
    REPORT_DIR / "delta_model_stable_severe_comparison.csv",
    index=False
)


individual_results.to_csv(
    REPORT_DIR / "delta_model_predictions.csv",
    index=False
)


# ============================================================
# 20. DISPLAY FINAL RESULTS
# ============================================================

print("\n============================================")
print("FINAL OVERALL COMPARISON")
print("============================================")


print(
    overall_results.round(3).to_string(
        index=False
    )
)


print("\n============================================")
print("SEVERE TRANSITION COMPARISON")
print("============================================")


if not severe_results.empty:

    print(
        severe_results.round(3).to_string(
            index=False
        )
    )

else:

    print("No severe-entry records found.")


print("\n============================================")
print("SEVERE TO SEVERE COMPARISON")
print("============================================")


if not stable_results.empty:

    print(
        stable_results.round(3).to_string(
            index=False
        )
    )

else:

    print("No stable severe records found.")


# ============================================================
# 21. COMPLETION
# ============================================================

print("\n============================================")
print("SAVED FILES")
print("============================================")


print(NEW_MODEL_FILE)

print(
    REPORT_DIR / "delta_model_overall_comparison.csv"
)

print(
    REPORT_DIR / "delta_model_transition_comparison.csv"
)

print(
    REPORT_DIR / "delta_model_severe_entry_comparison.csv"
)

print(
    REPORT_DIR / "delta_model_stable_severe_comparison.csv"
)

print(
    REPORT_DIR / "delta_model_predictions.csv"
)


print("\nDelta model experiment completed successfully.")
