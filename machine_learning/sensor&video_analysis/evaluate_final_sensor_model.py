
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# CONFIGURATION
# =====================================================

TRAIN_FILE = (
    "datasets/processed/label_consistent_sensor/"
    "participant_split/sensor_train.csv"
)

TEST_FILE = (
    "datasets/processed/label_consistent_sensor/"
    "participant_split/sensor_test.csv"
)

OUTPUT_DIR = "results/sensor_final_evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

CLASSES = ["Bad", "Healthy", "Moderate"]

METADATA_COLUMNS = [
    "Name",
    "Gender",
    "Age",
    "BMI",
    "activity",
    "health_label",
    "sequence_length"
]

# =====================================================
# LOAD DATA
# =====================================================

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

feature_columns = [
    c for c in train_df.columns
    if c not in METADATA_COLUMNS
]

if feature_columns != [
    c for c in test_df.columns
    if c not in METADATA_COLUMNS
]:
    raise ValueError("Training and test features do not match.")

if train_df["Name"].nunique() != 112:
    raise ValueError("Expected 112 training participants.")

if test_df["Name"].nunique() != 29:
    raise ValueError("Expected 29 test participants.")

overlap = (
    set(train_df["Name"]) &
    set(test_df["Name"])
)

if overlap:
    raise ValueError("Participant leakage detected!")

if train_df[feature_columns].isna().any().any():
    raise ValueError("Missing training values detected.")

if test_df[feature_columns].isna().any().any():
    raise ValueError("Missing test values detected.")

if not np.isfinite(
    train_df[feature_columns].to_numpy()
).all():
    raise ValueError("Infinite training values detected.")

if not np.isfinite(
    test_df[feature_columns].to_numpy()
).all():
    raise ValueError("Infinite test values detected.")

# =====================================================
# TRAIN SELECTED MODEL
# =====================================================

X_train = train_df[feature_columns]
y_train = train_df["health_label"]

X_test = test_df[feature_columns]

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

# =====================================================
# TEST WINDOW PREDICTIONS
# =====================================================

window_probabilities = model.predict_proba(X_test)

classifier_classes = (
    model.named_steps["classifier"].classes_
)

aligned = np.zeros(
    (len(test_df), len(CLASSES))
)

for j, class_name in enumerate(classifier_classes):
    position = CLASSES.index(class_name)
    aligned[:, position] = window_probabilities[:, j]

probability_columns = [
    f"p_{c}" for c in CLASSES
]

prob_df = pd.DataFrame(
    aligned,
    columns=probability_columns
)

prob_df["Name"] = test_df["Name"].values
prob_df["activity"] = test_df["activity"].values
prob_df["actual"] = test_df["health_label"].values

# =====================================================
# ACTIVITY-LEVEL AGGREGATION
# =====================================================

activity_predictions = (
    prob_df.groupby(["Name", "activity"])[
        probability_columns
    ].mean().reset_index()
)

activity_actual = (
    prob_df.groupby(["Name", "activity"])["actual"]
    .first()
    .reset_index()
)

activity_predictions = activity_predictions.merge(
    activity_actual,
    on=["Name", "activity"]
)

activity_predictions["predicted"] = np.array(CLASSES)[
    np.argmax(
        activity_predictions[
            probability_columns
        ].to_numpy(),
        axis=1
    )
]

activity_predictions.to_csv(
    f"{OUTPUT_DIR}/activity_test_predictions.csv",
    index=False
)

# =====================================================
# PARTICIPANT-LEVEL AGGREGATION
# =====================================================

participant_predictions = (
    activity_predictions.groupby("Name")[
        probability_columns
    ].mean().reset_index()
)

participant_actual = (
    activity_predictions.groupby("Name")["actual"]
    .first()
    .reset_index()
)

participant_predictions = participant_predictions.merge(
    participant_actual,
    on="Name"
)

participant_predictions["predicted"] = np.array(CLASSES)[
    np.argmax(
        participant_predictions[
            probability_columns
        ].to_numpy(),
        axis=1
    )
]

participant_predictions.to_csv(
    f"{OUTPUT_DIR}/participant_test_predictions.csv",
    index=False
)

# =====================================================
# FINAL TEST METRICS
# =====================================================

y_true = participant_predictions["actual"]
y_pred = participant_predictions["predicted"]

accuracy = accuracy_score(y_true, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_true,
    y_pred
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=CLASSES,
    average="macro",
    zero_division=0
)

print("\n========== FINAL SENSOR TEST ==========")
print("Training participants:", train_df["Name"].nunique())
print("Testing participants:", test_df["Name"].nunique())
print("Participant overlap:", len(overlap))
print("Sensor features:", len(feature_columns))

print("\nAccuracy:", round(accuracy, 4))
print("Balanced accuracy:", round(balanced_accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        zero_division=0
    )
)

print("\nConfusion matrix:")
print(
    pd.DataFrame(
        confusion_matrix(
            y_true,
            y_pred,
            labels=CLASSES
        ),
        index=[f"Actual_{c}" for c in CLASSES],
        columns=[f"Predicted_{c}" for c in CLASSES]
    )
)

# =====================================================
# SAVE FINAL MODEL
# =====================================================

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns,
        "classes": CLASSES
    },
    f"{MODEL_DIR}/final_sensor_model.pkl"
)

print("\nFinal model saved.")
print("Results saved in:", OUTPUT_DIR)
print("FINAL SENSOR EVALUATION COMPLETED")
