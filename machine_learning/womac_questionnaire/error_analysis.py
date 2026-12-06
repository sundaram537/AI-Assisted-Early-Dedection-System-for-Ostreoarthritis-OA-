
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "reports" / "baseline_comparison_predictions.csv"
REPORT = ROOT / "reports"

print("Loading comparison predictions...")

df = pd.read_csv(INPUT)

required = [
    "subjectkey",
    "knee_side",
    "current_visit",
    "target_next_visit",
    "actual_womac",
    "improved_predicted_womac",
    "baseline_current_score"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

for col in [
    "actual_womac",
    "improved_predicted_womac",
    "baseline_current_score",
    "previous_tuned_prediction"
]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Use the same complete-score records as the fair comparison.
df = df.dropna(
    subset=[
        "actual_womac",
        "improved_predicted_womac",
        "baseline_current_score"
    ]
).copy()

if len(df) == 0:
    raise ValueError("No complete records available for analysis.")

print("Records analysed:", len(df))
print("Participants:", df["subjectkey"].nunique())

# --------------------------------------------------
# 1. Calculate prediction errors
# --------------------------------------------------

df["xgboost_error"] = (
    df["improved_predicted_womac"] - df["actual_womac"]
)

df["absolute_error"] = df["xgboost_error"].abs()

df["baseline_error"] = (
    df["baseline_current_score"] - df["actual_womac"]
)

df["baseline_absolute_error"] = df["baseline_error"].abs()

if "previous_tuned_prediction" in df.columns:
    df["previous_error"] = (
        df["previous_tuned_prediction"] - df["actual_womac"]
    )
    df["previous_absolute_error"] = df["previous_error"].abs()

# Positive error = overprediction.
# Negative error = underprediction.

df["prediction_direction"] = np.select(
    [
        df["xgboost_error"] > 0,
        df["xgboost_error"] < 0
    ],
    [
        "Overprediction",
        "Underprediction"
    ],
    default="Exact prediction"
)

# --------------------------------------------------
# 2. Overall performance
# --------------------------------------------------

def metrics(actual, predicted):
    error = predicted - actual
    absolute_error = np.abs(error)

    return {
        "Records": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "Mean_Error_Bias": np.mean(error),
        "Median_Absolute_Error": np.median(absolute_error),
        "Within_5_Points_Percent": np.mean(absolute_error <= 5) * 100,
        "Within_10_Points_Percent": np.mean(absolute_error <= 10) * 100,
        "Within_15_Points_Percent": np.mean(absolute_error <= 15) * 100,
        "Within_20_Points_Percent": np.mean(absolute_error <= 20) * 100
    }

overall = pd.DataFrame([
    {
        "Model": "Current WOMAC baseline",
        **metrics(
            df["actual_womac"].to_numpy(),
            df["baseline_current_score"].to_numpy()
        )
    },
    {
        "Model": "Improved XGBoost",
        **metrics(
            df["actual_womac"].to_numpy(),
            df["improved_predicted_womac"].to_numpy()
        )
    }
])

if "previous_tuned_prediction" in df.columns:
    valid_previous = df.dropna(
        subset=["previous_tuned_prediction"]
    )

    overall.loc[len(overall)] = {
        "Model": "Previous tuned XGBoost",
        **metrics(
            valid_previous["actual_womac"].to_numpy(),
            valid_previous["previous_tuned_prediction"].to_numpy()
        )
    }

# --------------------------------------------------
# 3. Overprediction / underprediction
# --------------------------------------------------

direction = (
    df["prediction_direction"]
    .value_counts()
    .rename_axis("Prediction_Direction")
    .reset_index(name="Records")
)

direction["Percentage"] = (
    direction["Records"] / len(df) * 100
)

# --------------------------------------------------
# 4. Error tolerance analysis
# --------------------------------------------------

tolerance_rows = []

for limit in [5, 10, 15, 20, 25, 30]:
    tolerance_rows.append({
        "Maximum_Error_Points": limit,
        "Records_Within_Limit": int(
            (df["absolute_error"] <= limit).sum()
        ),
        "Records_Outside_Limit": int(
            (df["absolute_error"] > limit).sum()
        ),
        "Within_Limit_Percent": (
            df["absolute_error"] <= limit
        ).mean() * 100
    })

tolerance = pd.DataFrame(tolerance_rows)

# --------------------------------------------------
# 5. Performance by current symptom severity
# --------------------------------------------------

bins = [-0.01, 0, 10, 20, 40, 60, 96]
labels = ["0", "1-10", "11-20", "21-40", "41-60", "61-96"]

df["current_severity_group"] = pd.cut(
    df["baseline_current_score"],
    bins=bins,
    labels=labels
)

severity_rows = []

for group, part in df.groupby(
    "current_severity_group",
    observed=False
):
    if len(part) == 0:
        continue

    severity_rows.append({
        "Current_Score_Group": str(group),
        "Records": len(part),
        "Participants": part["subjectkey"].nunique(),
        "MAE": mean_absolute_error(
            part["actual_womac"],
            part["improved_predicted_womac"]
        ),
        "RMSE": np.sqrt(mean_squared_error(
            part["actual_womac"],
            part["improved_predicted_womac"]
        )),
        "Mean_Error_Bias": part["xgboost_error"].mean(),
        "Underprediction_Percent": (
            part["xgboost_error"] < 0
        ).mean() * 100,
        "Overprediction_Percent": (
            part["xgboost_error"] > 0
        ).mean() * 100
    })

severity = pd.DataFrame(severity_rows)

# --------------------------------------------------
# 6. Largest prediction errors
# --------------------------------------------------

worst = df.sort_values(
    "absolute_error",
    ascending=False
).head(25)

worst_columns = [
    "subjectkey",
    "knee_side",
    "current_visit",
    "target_next_visit",
    "baseline_current_score",
    "actual_womac",
    "improved_predicted_womac",
    "xgboost_error",
    "absolute_error",
    "prediction_direction"
]

worst = worst[worst_columns]

# --------------------------------------------------
# 7. Save reports
# --------------------------------------------------

REPORT.mkdir(exist_ok=True)

overall.to_csv(
    REPORT / "error_overall_metrics.csv",
    index=False
)

direction.to_csv(
    REPORT / "error_prediction_direction.csv",
    index=False
)

tolerance.to_csv(
    REPORT / "error_tolerance_analysis.csv",
    index=False
)

severity.to_csv(
    REPORT / "error_severity_analysis.csv",
    index=False
)

worst.to_csv(
    REPORT / "error_worst_predictions.csv",
    index=False
)

# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\n======================================")
print("1. OVERALL MODEL PERFORMANCE")
print("======================================")
print(overall.round(3).to_string(index=False))

print("\n======================================")
print("2. OVERPREDICTION / UNDERPREDICTION")
print("======================================")
print(direction.round(2).to_string(index=False))

print("\n======================================")
print("3. ERROR TOLERANCE")
print("======================================")
print(tolerance.round(2).to_string(index=False))

print("\n======================================")
print("4. PERFORMANCE BY CURRENT SCORE GROUP")
print("======================================")
print(severity.round(3).to_string(index=False))

print("\n======================================")
print("5. LARGEST 25 PREDICTION ERRORS")
print("======================================")
print(worst.head(10).round(2).to_string(index=False))

print("\nReports saved successfully in:")
print(REPORT)

print("\nError analysis completed.")
