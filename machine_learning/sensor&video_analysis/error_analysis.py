
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

input_file = "results/model_training/test_predictions.csv"
output_dir = "results/error_analysis"

os.makedirs(output_dir, exist_ok=True)

label_mapping = {
    0: "Healthy",
    1: "Early",
    2: "Moderate",
    3: "Severe"
}

class_names = ["Healthy", "Early", "Moderate", "Severe"]

# ==========================================================
# 2. LOAD PREDICTIONS
# ==========================================================

df = pd.read_csv(input_file)

required_columns = [
    "participant_id",
    "participant_group",
    "severity",
    "actual_label",
    "predicted_label"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

df["actual_severity"] = df["actual_label"].map(label_mapping)
df["predicted_severity"] = df["predicted_label"].map(label_mapping)

if df[["actual_severity", "predicted_severity"]].isna().any().any():
    raise ValueError("Invalid class labels found in prediction file.")

# ==========================================================
# 3. IDENTIFY CORRECT AND INCORRECT PREDICTIONS
# ==========================================================

df["prediction_result"] = (
    df["actual_label"] == df["predicted_label"]
).map({
    True: "Correct",
    False: "Incorrect"
})

correct_df = df[df["prediction_result"] == "Correct"].copy()
incorrect_df = df[df["prediction_result"] == "Incorrect"].copy()

print("\n========== ERROR ANALYSIS ==========")

print("\nTotal test records:", len(df))
print("Correct predictions:", len(correct_df))
print("Incorrect predictions:", len(incorrect_df))

accuracy = len(correct_df) / len(df)

print(f"Accuracy: {accuracy:.4f}")

# Save correct and incorrect predictions
correct_df.to_csv(
    os.path.join(output_dir, "correct_predictions.csv"),
    index=False
)

incorrect_df.to_csv(
    os.path.join(output_dir, "incorrect_predictions.csv"),
    index=False
)

# ==========================================================
# 4. CLASS-WISE ERROR ANALYSIS
# ==========================================================

class_summary = []

for severity in class_names:

    class_df = df[df["actual_severity"] == severity]

    total = len(class_df)

    correct = len(
        class_df[class_df["prediction_result"] == "Correct"]
    )

    incorrect = len(
        class_df[class_df["prediction_result"] == "Incorrect"]
    )

    error_rate = incorrect / total if total > 0 else 0

    class_summary.append({
        "Severity": severity,
        "Total Records": total,
        "Correct Predictions": correct,
        "Incorrect Predictions": incorrect,
        "Error Rate": error_rate
    })

class_summary_df = pd.DataFrame(class_summary)

print("\n========== CLASS-WISE ERROR SUMMARY ==========")
print(class_summary_df.round(4).to_string(index=False))

class_summary_df.to_csv(
    os.path.join(output_dir, "class_wise_error_summary.csv"),
    index=False
)

# ==========================================================
# 5. CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    df["actual_label"],
    df["predicted_label"],
    labels=[0, 1, 2, 3]
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(8, 6))

display.plot(
    cmap="Blues",
    ax=ax,
    values_format="d"
)

ax.set_title("Baseline Logistic Regression - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "confusion_matrix.png"),
    dpi=300
)

plt.close()

# ==========================================================
# 6. MISCLASSIFICATION PATTERNS
# ==========================================================

misclassification = (
    incorrect_df.groupby(
        ["actual_severity", "predicted_severity"]
    )
    .size()
    .reset_index(name="Count")
    .sort_values("Count", ascending=False)
)

print("\n========== MISCLASSIFICATION PATTERNS ==========")

if len(misclassification) > 0:
    print(misclassification.to_string(index=False))
else:
    print("No misclassifications found.")

misclassification.to_csv(
    os.path.join(output_dir, "misclassification_patterns.csv"),
    index=False
)

# ==========================================================
# 7. PARTICIPANT-WISE ERROR ANALYSIS
# ==========================================================

participant_summary = (
    df.groupby(["participant_group", "severity"])
    .agg(
        Total_Records=("prediction_result", "size"),
        Correct_Predictions=(
            "prediction_result",
            lambda x: (x == "Correct").sum()
        ),
        Incorrect_Predictions=(
            "prediction_result",
            lambda x: (x == "Incorrect").sum()
        )
    )
    .reset_index()
)

participant_summary["Error_Rate"] = (
    participant_summary["Incorrect_Predictions"]
    / participant_summary["Total_Records"]
)

print("\n========== PARTICIPANT-WISE ERRORS ==========")

print(
    participant_summary[
        participant_summary["Incorrect_Predictions"] > 0
    ].to_string(index=False)
)

participant_summary.to_csv(
    os.path.join(output_dir, "participant_error_summary.csv"),
    index=False
)

# ==========================================================
# 8. CLASS-WISE ERROR RATE GRAPH
# ==========================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    class_summary_df["Severity"],
    class_summary_df["Error Rate"]
)

ax.set_title("Class-wise Misclassification Rate")
ax.set_xlabel("Actual Severity")
ax.set_ylabel("Error Rate")
ax.set_ylim(0, 1)

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "class_wise_error_rate.png"),
    dpi=300
)

plt.close()

# ==========================================================
# 9. CLASSIFICATION REPORT
# ==========================================================

report = classification_report(
    df["actual_label"],
    df["predicted_label"],
    labels=[0, 1, 2, 3],
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    os.path.join(output_dir, "classification_report.csv")
)

# ==========================================================
# 10. FINAL SUMMARY
# ==========================================================

print("\n========== FINAL SUMMARY ==========")

print("Total records:", len(df))
print("Correct:", len(correct_df))
print("Incorrect:", len(incorrect_df))

if len(incorrect_df) > 0:
    print("\nMost frequent misclassification:")
    print(misclassification.iloc[0].to_dict())

print("\nError analysis completed successfully.")
print("Results saved in:", output_dir)
