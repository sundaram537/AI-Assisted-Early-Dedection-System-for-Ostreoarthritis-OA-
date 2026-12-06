
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

TRAIN_FILE = r"datasets\processed\sensor_train.csv"
TEST_FILE = r"datasets\processed\sensor_test.csv"

MODEL_DIR = "models"
OUTPUT_DIR = "results/final_sensor_evaluation"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

excluded = [
    "Name",
    "Gender",
    "Age",
    "BMI",
    "activity",
    "health_label",
    "sequence_length"
]

feature_columns = [
    col for col in train_df.columns
    if col not in excluded
]

X_train = train_df[feature_columns]
X_test = test_df[feature_columns]

encoder = LabelEncoder()

y_train = encoder.fit_transform(
    train_df["health_label"].astype(str)
)

y_test = encoder.transform(
    test_df["health_label"].astype(str)
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Features:", len(feature_columns))
print("Classes:", list(encoder.classes_))

print("\nTraining Logistic Regression...")

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

print("Training completed.")

# Save the selected model and its supporting information.
joblib.dump(model, f"{MODEL_DIR}/best_sensor_model.pkl")
joblib.dump(encoder, f"{MODEL_DIR}/sensor_label_encoder.pkl")
joblib.dump(feature_columns, f"{MODEL_DIR}/sensor_feature_columns.pkl")

print("\nSaved selected Logistic Regression model.")

# Test-set predictions.
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

print("\n========== SEQUENCE-LEVEL TEST RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_test, predictions), 4))

print(
    "Macro Precision:",
    round(precision_score(
        y_test, predictions,
        average="macro", zero_division=0
    ), 4)
)

print(
    "Macro Recall:",
    round(recall_score(
        y_test, predictions,
        average="macro", zero_division=0
    ), 4)
)

print(
    "Macro F1:",
    round(f1_score(
        y_test, predictions,
        average="macro", zero_division=0
    ), 4)
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
))

# Save sequence-level predictions.
sequence_results = test_df[
    ["Name", "activity", "health_label"]
].copy()

sequence_results["predicted_label"] = (
    encoder.inverse_transform(predictions)
)

sequence_results.to_csv(
    f"{OUTPUT_DIR}/sequence_predictions.csv",
    index=False
)

# Save sequence-level confusion matrix.
cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_))
)

pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
).to_csv(
    f"{OUTPUT_DIR}/sequence_confusion_matrix.csv"
)

# Participant + activity probability aggregation.
print("\n========== PARTICIPANT + ACTIVITY RESULTS ==========")

prob_df = test_df[
    ["Name", "activity", "health_label"]
].copy()

for i, class_name in enumerate(encoder.classes_):
    prob_df[f"prob_{class_name}"] = probabilities[:, i]

probability_columns = [
    f"prob_{c}" for c in encoder.classes_
]

grouped = (
    prob_df
    .groupby(["Name", "activity"])
    .agg(
        actual_label=("health_label", "first"),
        label_count=("health_label", "nunique"),
        **{
            col: (col, "mean")
            for col in probability_columns
        }
    )
    .reset_index()
)

if (grouped["label_count"] != 1).any():
    raise ValueError(
        "Conflicting labels within a participant/activity group."
    )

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

y_true_group = grouped["actual_label"]
y_pred_group = grouped["predicted_label"]

print("Unique participants:", grouped["Name"].nunique())
print("Participant/activity groups:", len(grouped))
print("Correct groups:", int(grouped["correct"].sum()))

print(
    "Accuracy:",
    round(accuracy_score(y_true_group, y_pred_group), 4)
)

print(
    "Macro Precision:",
    round(precision_score(
        y_true_group, y_pred_group,
        labels=encoder.classes_,
        average="macro",
        zero_division=0
    ), 4)
)

print(
    "Macro Recall:",
    round(recall_score(
        y_true_group, y_pred_group,
        labels=encoder.classes_,
        average="macro",
        zero_division=0
    ), 4)
)

print(
    "Macro F1:",
    round(f1_score(
        y_true_group, y_pred_group,
        labels=encoder.classes_,
        average="macro",
        zero_division=0
    ), 4)
)

print("\nParticipant-level classification report:")
print(classification_report(
    y_true_group,
    y_pred_group,
    labels=encoder.classes_,
    zero_division=0
))

group_cm = confusion_matrix(
    y_true_group,
    y_pred_group,
    labels=encoder.classes_
)

pd.DataFrame(
    group_cm,
    index=encoder.classes_,
    columns=encoder.classes_
).to_csv(
    f"{OUTPUT_DIR}/participant_activity_confusion_matrix.csv"
)

# Activity-specific results.
print("\n========== ACTIVITY-WISE RESULTS ==========")

for activity in sorted(grouped["activity"].unique()):

    subset = grouped[grouped["activity"] == activity]

    print("\nActivity:", activity)
    print("Groups:", len(subset))

    print(
        "Accuracy:",
        round(accuracy_score(
            subset["actual_label"],
            subset["predicted_label"]
        ), 4)
    )

    print(
        "Macro F1:",
        round(f1_score(
            subset["actual_label"],
            subset["predicted_label"],
            labels=encoder.classes_,
            average="macro",
            zero_division=0
        ), 4)
    )

print("\nSaved all evaluation files in:", OUTPUT_DIR)
print("\nFINAL SENSOR EVALUATION COMPLETED")
