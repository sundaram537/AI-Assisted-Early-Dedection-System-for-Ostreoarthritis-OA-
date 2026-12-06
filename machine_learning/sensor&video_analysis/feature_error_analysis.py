
import os
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# 1. FILE PATHS
# ==========================================================

feature_file = "results/data_preparation/test_dataset.csv"
prediction_file = "results/model_training/test_predictions.csv"

output_dir = "results/feature_error_analysis"
os.makedirs(output_dir, exist_ok=True)

# ==========================================================
# 2. LOAD DATA
# ==========================================================

features = pd.read_csv(feature_file)
predictions = pd.read_csv(prediction_file)

print("\n========== FEATURE ERROR ANALYSIS ==========")

print("Feature dataset shape:", features.shape)
print("Prediction dataset shape:", predictions.shape)

# ==========================================================
# 3. VALIDATE REQUIRED COLUMNS
# ==========================================================

required_features = [
    "participant_group",
    "severity",
    "severity_label"
]

required_predictions = [
    "participant_group",
    "severity",
    "actual_label",
    "predicted_label"
]

for col in required_features:
    if col not in features.columns:
        raise ValueError(f"Missing feature column: {col}")

for col in required_predictions:
    if col not in predictions.columns:
        raise ValueError(f"Missing prediction column: {col}")

if len(features) != len(predictions):
    raise ValueError(
        "Feature and prediction files have different row counts."
    )

# ==========================================================
# 4. MATCH RECORDS SAFELY
# ==========================================================

# Create occurrence number within each participant group.
# This distinguishes the first and second records of a participant.

features["record_number"] = (
    features.groupby("participant_group").cumcount()
)

predictions["record_number"] = (
    predictions.groupby("participant_group").cumcount()
)

# Merge using participant group and occurrence number.
df = features.merge(
    predictions[
        [
            "participant_group",
            "record_number",
            "actual_label",
            "predicted_label"
        ]
    ],
    on=["participant_group", "record_number"],
    how="inner",
    validate="one_to_one"
)

if len(df) != len(features):
    raise ValueError("Some feature records could not be matched.")

# Verify actual severity labels.
if not (df["severity_label"] == df["actual_label"]).all():
    raise ValueError(
        "Actual labels do not match. "
        "Check whether prediction and feature row ordering is consistent."
    )

# ==========================================================
# 5. IDENTIFY CORRECT AND INCORRECT PREDICTIONS
# ==========================================================

df["prediction_result"] = (
    df["actual_label"] == df["predicted_label"]
).map({
    True: "Correct",
    False: "Incorrect"
})

df["predicted_severity"] = df["predicted_label"].map({
    0: "Healthy",
    1: "Early",
    2: "Moderate",
    3: "Severe"
})

print("\nMatched records:", len(df))
print("Correct:", (df["prediction_result"] == "Correct").sum())
print("Incorrect:", (df["prediction_result"] == "Incorrect").sum())

# ==========================================================
# 6. SELECT NUMERIC FEATURES
# ==========================================================

excluded_columns = [
    "participant_id",
    "severity_label",
    "actual_label",
    "predicted_label",
    "record_number"
]

feature_columns = [
    col for col in features.columns
    if col not in excluded_columns
    and col not in ["severity", "participant_group"]
    and pd.api.types.is_numeric_dtype(features[col])
]

print("\nFeatures being analyzed:")
print(feature_columns)

# Save matched dataset.
df.to_csv(
    os.path.join(output_dir, "matched_feature_predictions.csv"),
    index=False
)

# ==========================================================
# 7. COMPARE CORRECT VS INCORRECT PREDICTIONS
# ==========================================================

comparison = df.groupby("prediction_result")[
    feature_columns
].mean().T

comparison = comparison.rename_axis("Feature").reset_index()

comparison["Mean_Difference"] = (
    comparison["Incorrect"] - comparison["Correct"]
)

comparison["Absolute_Difference"] = (
    comparison["Mean_Difference"].abs()
)

comparison = comparison.sort_values(
    "Absolute_Difference",
    ascending=False
)

print("\n========== FEATURE COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    os.path.join(output_dir, "correct_vs_incorrect_features.csv"),
    index=False
)

# ==========================================================
# 8. CLASS-WISE FEATURE COMPARISON
# ==========================================================

class_comparison = df.groupby("severity")[
    feature_columns
].mean()

class_comparison.to_csv(
    os.path.join(output_dir, "severity_feature_means.csv")
)

# ==========================================================
# 9. PARTICIPANT-LEVEL FEATURE SUMMARY
# ==========================================================

participant_summary = (
    df.groupby(["participant_group", "severity"])
    .agg(
        Total_Records=("prediction_result", "size"),
        Correct=("prediction_result",
                 lambda x: (x == "Correct").sum()),
        Incorrect=("prediction_result",
                   lambda x: (x == "Incorrect").sum())
    )
    .reset_index()
)

participant_summary["Error_Rate"] = (
    participant_summary["Incorrect"]
    / participant_summary["Total_Records"]
)

participant_summary.to_csv(
    os.path.join(output_dir, "participant_feature_error_summary.csv"),
    index=False
)

# ==========================================================
# 10. FEATURE DIFFERENCE GRAPH
# ==========================================================

top_features = comparison.head(10).sort_values(
    "Absolute_Difference"
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    top_features["Feature"],
    top_features["Absolute_Difference"]
)

ax.set_title("Top 10 Feature Mean Differences")
ax.set_xlabel("Absolute Difference in Mean Feature Value")
ax.set_ylabel("Feature")

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "top_feature_differences.png"),
    dpi=300
)

plt.close()

# ==========================================================
# 11. CORRECT VS INCORRECT FEATURE GRAPH
# ==========================================================

plot_data = comparison.head(10).set_index("Feature")[
    ["Correct", "Incorrect"]
]

ax = plot_data.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Feature Means: Correct vs Incorrect Predictions")
ax.set_ylabel("Mean Feature Value")
ax.set_xlabel("Feature")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "correct_vs_incorrect_comparison.png"),
    dpi=300
)

plt.close()

# ==========================================================
# 12. FINAL SUMMARY
# ==========================================================

print("\n========== FINAL SUMMARY ==========")

print("Total matched records:", len(df))

print("\nMean feature differences:")
print(comparison.head(5).round(4).to_string(index=False))

print("\nFiles saved in:", output_dir)
print("Feature error analysis completed successfully.")
