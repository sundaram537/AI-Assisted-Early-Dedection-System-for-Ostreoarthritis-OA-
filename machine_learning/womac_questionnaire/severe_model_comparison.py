
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    ROOT / "reports" / "baseline_comparison_predictions.csv"
)

TRANSITIONS_FILE = (
    ROOT / "reports" / "severe_transition_details.csv"
)

REPORT_DIR = ROOT / "reports"

MODELS = {
    "Current WOMAC Baseline": "baseline_current_score",
    "Improved XGBoost": "improved_predicted_womac",
    "Previous Tuned XGBoost": "previous_tuned_prediction"
}

KEYS = [
    "subjectkey",
    "knee_side",
    "current_visit",
    "target_next_visit"
]


# ============================================================
# 2. HELPER FUNCTIONS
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

    errors = predicted - actual
    absolute_errors = np.abs(errors)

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

        "Bias": np.mean(errors),

        "Median_Absolute_Error": np.median(
            absolute_errors
        ),

        "Within_5": (
            absolute_errors <= 5
        ).mean() * 100,

        "Within_10": (
            absolute_errors <= 10
        ).mean() * 100,

        "Within_15": (
            absolute_errors <= 15
        ).mean() * 100,

        "Within_30": (
            absolute_errors <= 30
        ).mean() * 100,

        "Underprediction_Percent": (
            errors < 0
        ).mean() * 100,

        "Overprediction_Percent": (
            errors > 0
        ).mean() * 100
    }


# ============================================================
# 3. LOAD DATA
# ============================================================

print("Loading prediction and transition data...")

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

if not TRANSITIONS_FILE.exists():
    raise FileNotFoundError(TRANSITIONS_FILE)

pred = pd.read_csv(PREDICTIONS_FILE)

transitions = pd.read_csv(TRANSITIONS_FILE)

print("Prediction records:", len(pred))
print("Transition records:", len(transitions))


# ============================================================
# 4. VALIDATE COLUMNS
# ============================================================

required_prediction_columns = (
    KEYS
    + [
        "actual_womac",
        "improved_predicted_womac",
        "baseline_current_score"
    ]
)

for col in required_prediction_columns:

    if col not in pred.columns:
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

    if col not in transitions.columns:
        raise ValueError(
            f"Missing transition column: {col}"
        )


# ============================================================
# 5. PREPARE DATA
# ============================================================

pred = pred.copy()

transitions = transitions.copy()

for col in [
    "actual_womac",
    "improved_predicted_womac",
    "baseline_current_score",
    "previous_tuned_prediction"
]:

    if col in pred.columns:

        pred[col] = pd.to_numeric(
            pred[col],
            errors="coerce"
        )


for col in KEYS:

    pred[col] = pred[col].astype(str).str.strip()

    transitions[col] = (
        transitions[col].astype(str).str.strip()
    )


# ============================================================
# 6. MERGE TRANSITION INFORMATION
# ============================================================

print("Matching transition categories...")

transition_info = transitions[
    KEYS
    + [
        "current_group",
        "next_group",
        "transition"
    ]
].copy()


if transition_info.duplicated(KEYS).any():

    raise ValueError(
        "Duplicate transition keys found."
    )


df = pred.merge(
    transition_info,
    on=KEYS,
    how="inner",
    validate="one_to_one"
)


print("Matched complete records:", len(df))


if len(df) != len(transitions):

    print(
        "WARNING: Some transition records were not matched."
    )


# ============================================================
# 7. SELECT COMMON FAIR COMPARISON RECORDS
# ============================================================

available_models = {
    name: column
    for name, column in MODELS.items()
    if column in df.columns
}


if "Previous Tuned XGBoost" not in available_models:

    print(
        "Previous tuned model prediction column unavailable."
    )


if "Current WOMAC Baseline" not in available_models:

    raise ValueError(
        "Current WOMAC baseline column is missing."
    )


if "Improved XGBoost" not in available_models:

    raise ValueError(
        "Improved XGBoost prediction column is missing."
    )


common_columns = [
    "actual_womac"
] + list(available_models.values())


common = df.dropna(
    subset=common_columns
).copy()


print(
    "Records available for all selected model comparisons:",
    len(common)
)

print(
    "Participants in fair comparison:",
    common["subjectkey"].nunique()
)


# ============================================================
# 8. OVERALL MODEL COMPARISON
# ============================================================

print("\n============================================")
print("OVERALL MODEL COMPARISON")
print("============================================")


overall_rows = []


for model_name, prediction_column in available_models.items():

    metrics = calculate_metrics(
        common["actual_womac"],
        common[prediction_column]
    )

    if metrics is None:
        continue

    metrics["Model"] = model_name

    overall_rows.append(metrics)


overall_results = pd.DataFrame(
    overall_rows
)


# ============================================================
# 9. COMPARISON BY TRANSITION GROUP
# ============================================================

print("\n============================================")
print("MODEL PERFORMANCE BY TRANSITION")
print("============================================")


group_rows = []


for transition_name, part in common.groupby(
    "transition",
    observed=True
):

    for model_name, prediction_column in available_models.items():

        metrics = calculate_metrics(
            part["actual_womac"],
            part[prediction_column]
        )

        if metrics is None:
            continue

        metrics["Transition"] = transition_name

        metrics["Participants"] = (
            part["subjectkey"].nunique()
        )

        metrics["Model"] = model_name

        group_rows.append(metrics)


group_results = pd.DataFrame(
    group_rows
)


# ============================================================
# 10. FOCUS ON TRANSITIONS INTO SEVERE
# ============================================================

print("\n============================================")
print("SEVERE TRANSITION COMPARISON")
print("============================================")


severe = common[
    (
        common["current_group"] != "Severe"
    )
    &
    (
        common["next_group"] == "Severe"
    )
].copy()


severe_rows = []


for transition_name, part in severe.groupby(
    "transition",
    observed=True
):

    for model_name, prediction_column in available_models.items():

        metrics = calculate_metrics(
            part["actual_womac"],
            part[prediction_column]
        )

        if metrics is None:
            continue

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
# 11. SEVERE TO SEVERE COMPARISON
# ============================================================

stable_severe = common[
    common["transition"] == "Severe -> Severe"
].copy()


stable_severe_rows = []


for model_name, prediction_column in available_models.items():

    metrics = calculate_metrics(
        stable_severe["actual_womac"],
        stable_severe[prediction_column]
    )

    if metrics is None:
        continue

    metrics["Transition"] = "Severe -> Severe"

    metrics["Participants"] = (
        stable_severe["subjectkey"].nunique()
    )

    metrics["Model"] = model_name

    stable_severe_rows.append(metrics)


stable_severe_results = pd.DataFrame(
    stable_severe_rows
)


# ============================================================
# 12. CREATE INDIVIDUAL SEVERE PREDICTION DETAILS
# ============================================================

severe_details = severe[
    KEYS
    + [
        "transition",
        "actual_womac",
        "current_group",
        "next_group"
    ]
].copy()


for model_name, prediction_column in available_models.items():

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
    )

    severe_details[
        f"{safe_name}_prediction"
    ] = severe[prediction_column]

    severe_details[
        f"{safe_name}_absolute_error"
    ] = (
        severe[prediction_column]
        - severe["actual_womac"]
    ).abs()


# ============================================================
# 13. DETERMINE BEST MODEL BY MAE
# ============================================================

best_rows = []


for transition_name, part in common.groupby(
    "transition",
    observed=True
):

    model_scores = []

    for model_name, prediction_column in available_models.items():

        mae = mean_absolute_error(
            part["actual_womac"],
            part[prediction_column]
        )

        model_scores.append({
            "Transition": transition_name,
            "Model": model_name,
            "MAE": mae
        })


    model_scores = sorted(
        model_scores,
        key=lambda x: x["MAE"]
    )


    best_rows.append({

        "Transition": transition_name,

        "Best_Model": model_scores[0]["Model"],

        "Best_MAE": model_scores[0]["MAE"],

        "Second_Best_Model": (
            model_scores[1]["Model"]
            if len(model_scores) > 1
            else None
        ),

        "Second_Best_MAE": (
            model_scores[1]["MAE"]
            if len(model_scores) > 1
            else np.nan
        )

    })


best_model_results = pd.DataFrame(
    best_rows
)


# ============================================================
# 14. SAVE REPORTS
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


reports = {

    "severe_model_overall_comparison.csv":
        overall_results,

    "severe_model_transition_comparison.csv":
        group_results,

    "severe_model_entry_comparison.csv":
        severe_results,

    "severe_model_stable_severe_comparison.csv":
        stable_severe_results,

    "severe_model_entry_details.csv":
        severe_details,

    "severe_model_best_by_transition.csv":
        best_model_results

}


for filename, data in reports.items():

    data.to_csv(
        REPORT_DIR / filename,
        index=False
    )


# ============================================================
# 15. DISPLAY RESULTS
# ============================================================

print("\n============================================")
print("OVERALL COMPARISON")
print("============================================")

if not overall_results.empty:

    print(
        overall_results.round(3).to_string(
            index=False
        )
    )


print("\n============================================")
print("SEVERE TRANSITION RESULTS")
print("============================================")

if not severe_results.empty:

    print(
        severe_results.round(3).to_string(
            index=False
        )
    )

else:

    print(
        "No severe transitions available "
        "in the common comparison subset."
    )


print("\n============================================")
print("SEVERE TO SEVERE RESULTS")
print("============================================")

if not stable_severe_results.empty:

    print(
        stable_severe_results.round(3).to_string(
            index=False
        )
    )

else:

    print("No stable severe records available.")


print("\n============================================")
print("BEST MODEL BY TRANSITION")
print("============================================")

if not best_model_results.empty:

    print(
        best_model_results.round(3).to_string(
            index=False
        )
    )


# ============================================================
# 16. REPORT COMPLETION
# ============================================================

print("\n============================================")
print("REPORTS SAVED")
print("============================================")

for filename in reports:

    print(REPORT_DIR / filename)


print("\nSevere model comparison completed successfully.")
