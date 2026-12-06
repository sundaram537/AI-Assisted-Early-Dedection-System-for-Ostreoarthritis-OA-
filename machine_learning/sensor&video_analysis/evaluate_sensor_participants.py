
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

TEST_FILE = r"datasets\processed\sensor_test.csv"
MODEL_FILE = r"models\best_sensor_model.pkl"
ENCODER_FILE = r"models\sensor_label_encoder.pkl"
FEATURE_FILE = r"models\sensor_feature_columns.pkl"

OUTPUT_DIR = "results/sensor_participant_evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading test data and trained model...")

test_df = pd.read_csv(TEST_FILE)
model = joblib.load(MODEL_FILE)
encoder = joblib.load(ENCODER_FILE)
feature_columns = joblib.load(FEATURE_FILE)

X_test = test_df[feature_columns]

print("Generating prediction probabilities...")

probabilities = model.predict_proba(X_test)

classes = list(encoder.classes_)

# Store probabilities alongside participant information.
prediction_data = test_df[
    ["Name", "activity", "health_label"]
].copy()

for i, class_name in enumerate(classes):
    prediction_data[f"prob_{class_name}"] = probabilities[:, i]

# Aggregate sequences belonging to the same participant and activity.
probability_columns = [
    f"prob_{class_name}" for class_name in classes
]

grouped = (
    prediction_data
    .groupby(["Name", "activity"], as_index=False)
    .agg({
        "health_label": "nunique",
        **{
            col: "mean"
            for col in probability_columns
        },
        "Name": "first"
    })
)

# Every participant/activity group should have one true label.
if (grouped["health_label"] != 1).any():
    raise ValueError(
        "Some participant/activity groups have conflicting labels."
    )

# Recover the actual label for each group.
actual_labels = (
    prediction_data
    .groupby(["Name", "activity"])["health_label"]
    .first()
    .reset_index(drop=True)
)

grouped["actual_label"] = actual_labels

# Select the class with the highest average probability.
grouped["predicted_label"] = (
    grouped[probability_columns]
    .idxmax(axis=1)
    .str.replace("prob_", "", regex=False)
)

grouped["correct"] = (
    grouped["actual_label"] == grouped["predicted_label"]
)

grouped.to_csv(
    f"{OUTPUT_DIR}/participant_activity_predictions.csv",
    index=False
)

labels = classes
y_true = grouped["actual_label"]
y_pred = grouped["predicted_label"]

print("\n========== PARTICIPANT + ACTIVITY RESULTS ==========")
print("Unique participants:", grouped["Name"].nunique())
print("Participant/activity groups:", len(grouped))
print("Correct groups:", int(grouped["correct"].sum()))
print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
print(
    "Macro Precision:",
    round(precision_score(y_true, y_pred, labels=labels,
                           average="macro", zero_division=0), 4)
)
print(
    "Macro Recall:",
    round(recall_score(y_true, y_pred, labels=labels,
                       average="macro", zero_division=0), 4)
)
print(
    "Macro F1:",
    round(f1_score(y_true, y_pred, labels=labels,
                   average="macro", zero_division=0), 4)
)

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0
    )
)

cm = confusion_matrix(y_true, y_pred, labels=labels)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv(f"{OUTPUT_DIR}/confusion_matrix.csv")

# Evaluate Walking and Climbing separately.
print("\n========== ACTIVITY-WISE RESULTS ==========")

for activity in sorted(grouped["activity"].unique()):
    subset = grouped[grouped["activity"] == activity]

    print("\nActivity:", activity)
    print("Participant groups:", len(subset))
    print(
        "Accuracy:",
        round(
            accuracy_score(
                subset["actual_label"],
                subset["predicted_label"]
            ),
            4
        )
    )
    print(
        "Macro F1:",
        round(
            f1_score(
                subset["actual_label"],
                subset["predicted_label"],
                labels=labels,
                average="macro",
                zero_division=0
            ),
            4
        )
    )

print("\nSaved participant-level predictions and confusion matrix.")
print("Output folder:", OUTPUT_DIR)
print("\nEvaluation completed.")
