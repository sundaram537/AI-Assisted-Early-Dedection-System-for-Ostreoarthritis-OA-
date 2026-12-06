
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

model_file = "models/best_model.pkl"
test_file = "results/data_preparation/test_dataset.csv"

output_dir = "results/probability_based_evaluation"
os.makedirs(output_dir, exist_ok=True)

label_mapping = {
    0: "Healthy",
    1: "Early",
    2: "Moderate",
    3: "Severe"
}

class_names = ["Healthy", "Early", "Moderate", "Severe"]

# Exact feature order used during model training
feature_columns = [
    "detection_rate",
    "left_hip_visibility",
    "right_hip_visibility",
    "left_knee_visibility",
    "right_knee_visibility",
    "left_ankle_visibility",
    "right_ankle_visibility",
    "hip_visibility_difference",
    "knee_visibility_difference",
    "ankle_visibility_difference"
]

# ==========================================================
# 2. LOAD MODEL AND TEST DATA
# ==========================================================

print("\n========== PROBABILITY-BASED EVALUATION ==========")

model = joblib.load(model_file)
df = pd.read_csv(test_file)

print("Model loaded:", type(model).__name__)
print("Test dataset shape:", df.shape)

# ==========================================================
# 3. VALIDATE DATA
# ==========================================================

required_columns = (
    feature_columns
    + ["participant_group", "severity", "severity_label"]
)

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

if df[required_columns].isna().any().any():
    raise ValueError("Missing values found in required test columns.")

if list(model.feature_names_in_) != feature_columns:
    raise ValueError(
        "Feature names or feature order do not match the saved model."
    )

actual_counts = df.groupby("participant_group")["severity_label"].nunique()

if (actual_counts != 1).any():
    raise ValueError("Inconsistent actual labels within a participant.")

# ==========================================================
# 4. GENERATE CLASS PROBABILITIES
# ==========================================================

X_test = df[feature_columns]

actual_classes = df["severity_label"].astype(int)

model_classes = model.named_steps["model"].classes_

print("\nModel classes:", model_classes)

probabilities = model.predict_proba(X_test)

# Save probabilities for every individual record
probability_columns = [
    f"probability_{label_mapping[int(cls)]}"
    for cls in model_classes
]

record_probabilities = pd.DataFrame(
    probabilities,
    columns=probability_columns
)

record_df = pd.concat(
    [
        df[
            [
                "participant_group",
                "severity",
                "severity_label"
            ]
        ].reset_index(drop=True),
        record_probabilities
    ],
    axis=1
)

record_df["predicted_label"] = model_classes[
    probabilities.argmax(axis=1)
]

record_df["predicted_severity"] = (
    record_df["predicted_label"].map(label_mapping)
)

record_df.to_csv(
    os.path.join(output_dir, "record_probabilities.csv"),
    index=False
)

# ==========================================================
# 5. AVERAGE PROBABILITIES PER PARTICIPANT
# ==========================================================

probability_columns = [
    f"probability_{label_mapping[int(cls)]}"
    for cls in model_classes
]

participant_probabilities = (
    record_df.groupby("participant_group")[probability_columns]
    .mean()
    .reset_index()
)

participant_actual = (
    record_df.groupby("participant_group")
    .agg(
        actual_label=("severity_label", "first"),
        actual_severity=("severity", "first"),
        total_records=("severity_label", "size")
    )
    .reset_index()
)

participant_df = participant_actual.merge(
    participant_probabilities,
    on="participant_group",
    validate="one_to_one"
)

# ==========================================================
# 6. PREDICT PARTICIPANT SEVERITY
# ==========================================================

average_probabilities = participant_df[
    probability_columns
].to_numpy()

predicted_indices = average_probabilities.argmax(axis=1)

participant_df["predicted_label"] = [
    int(model_classes[index])
    for index in predicted_indices
]

participant_df["predicted_severity"] = (
    participant_df["predicted_label"].map(label_mapping)
)

participant_df["prediction_result"] = (
    participant_df["actual_label"]
    == participant_df["predicted_label"]
).map({
    True: "Correct",
    False: "Incorrect"
})

participant_df["maximum_probability"] = (
    average_probabilities.max(axis=1)
)

# ==========================================================
# 7. PARTICIPANT-LEVEL METRICS
# ==========================================================

y_true = participant_df["actual_label"]
y_pred = participant_df["predicted_label"]

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3],
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3],
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3],
    average="macro",
    zero_division=0
)

print("\n========== PARTICIPANT-LEVEL RESULTS ==========")

print("Total participants:", len(participant_df))
print("Correct predictions:", (y_true == y_pred).sum())
print("Incorrect predictions:", (y_true != y_pred).sum())

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

# ==========================================================
# 8. CLASSIFICATION REPORT
# ==========================================================

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    os.path.join(
        output_dir,
        "participant_classification_report.csv"
    )
)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=class_names,
        zero_division=0
    )
)

# ==========================================================
# 9. CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    y_true,
    y_pred,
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

ax.set_title("Probability-Averaged Participant Predictions")

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "participant_confusion_matrix.png"),
    dpi=300
)

plt.close()

# ==========================================================
# 10. COMPARE EVALUATION METHODS
# ==========================================================

record_accuracy = accuracy_score(
    record_df["severity_label"],
    record_df["predicted_label"]
)

comparison_df = pd.DataFrame([
    {
        "Evaluation Method": "Record-level",
        "Accuracy": record_accuracy
    },
    {
        "Evaluation Method": "Participant-level probability averaging",
        "Accuracy": accuracy
    }
])

comparison_df.to_csv(
    os.path.join(output_dir, "evaluation_comparison.csv"),
    index=False
)

print("\n========== RECORD VS PARTICIPANT COMPARISON ==========")
print(comparison_df.round(4).to_string(index=False))

# ==========================================================
# 11. SAVE PARTICIPANT PREDICTIONS
# ==========================================================

participant_df.to_csv(
    os.path.join(output_dir, "participant_predictions.csv"),
    index=False
)

# ==========================================================
# 12. ACCURACY COMPARISON GRAPH
# ==========================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    comparison_df["Evaluation Method"],
    comparison_df["Accuracy"]
)

ax.set_title("Record-Level vs Participant-Level Accuracy")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)

plt.xticks(rotation=15, ha="right")
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "accuracy_comparison.png"),
    dpi=300
)

plt.close()

# ==========================================================
# 13. FINAL SUMMARY
# ==========================================================

print("\n========== FINAL SUMMARY ==========")

print("Participants:", len(participant_df))
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nParticipant predictions:")
print(
    participant_df[
        [
            "participant_group",
            "actual_severity",
            "predicted_severity",
            "maximum_probability",
            "prediction_result"
        ]
    ].to_string(index=False)
)

print("\nProbability-based evaluation completed successfully.")
print("Results saved in:", output_dir)
