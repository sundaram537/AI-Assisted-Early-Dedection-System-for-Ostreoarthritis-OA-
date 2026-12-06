
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

INPUT_FILE = (
    "datasets/processed/consistent_sensor/"
    "sensor_features_consistent.csv"
)

OUTPUT_DIR = "results/consistent_sensor_model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

metadata_columns = [
    "Name",
    "Gender",
    "Age",
    "BMI",
    "activity",
    "health_label",
    "sequence_length"
]

feature_columns = [
    c for c in df.columns
    if c not in metadata_columns
]

X = df[feature_columns]
y = df["health_label"]
groups = df["Name"]

classes = np.array(["Bad", "Healthy", "Moderate"])

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

fold_results = []
all_predictions = []

print("\n========== CONSISTENT COHORT MODEL ==========")
print("Records:", len(df))
print("Participants:", df["Name"].nunique())
print("Features:", len(feature_columns))

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()

    overlap = (
        set(train_df["Name"]) &
        set(val_df["Name"])
    )

    if overlap:
        raise RuntimeError("Participant leakage detected!")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=5000,
            random_state=42
        ))
    ])

    model.fit(
        train_df[feature_columns],
        train_df["health_label"]
    )

    probabilities = model.predict_proba(
        val_df[feature_columns]
    )

    model_classes = model.named_steps[
        "classifier"
    ].classes_

    prob_df = pd.DataFrame(
        probabilities,
        columns=[f"p_{c}" for c in model_classes]
    )

    prob_df["Name"] = val_df["Name"].values
    prob_df["activity"] = val_df["activity"].values
    prob_df["actual"] = val_df["health_label"].values
    prob_df["fold"] = fold

    prob_columns = [f"p_{c}" for c in model_classes]

    # Aggregate sequence probabilities by participant and activity
    grouped = (
        prob_df.groupby(["Name", "activity"])[prob_columns]
        .mean()
    )

    actual = (
        prob_df.groupby(["Name", "activity"])["actual"]
        .first()
    )

    predicted = model_classes[
        np.argmax(grouped.values, axis=1)
    ]

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    print(f"\n========== FOLD {fold} ==========")
    print("Training participants:", train_df["Name"].nunique())
    print("Validation participants:", val_df["Name"].nunique())
    print("Participant-activity groups:", len(actual))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    fold_results.append({
        "fold": fold,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

    result = grouped.reset_index()
    result["actual"] = actual.values
    result["predicted"] = predicted
    result["fold"] = fold

    all_predictions.append(result)

# Combine out-of-fold predictions
predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

predictions.to_csv(
    f"{OUTPUT_DIR}/participant_predictions.csv",
    index=False
)

fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(
    f"{OUTPUT_DIR}/fold_metrics.csv",
    index=False
)

print("\n========== OVERALL CROSS-VALIDATION ==========")

print(
    "Mean accuracy:",
    round(fold_df["accuracy"].mean(), 4)
)

print(
    "Accuracy standard deviation:",
    round(fold_df["accuracy"].std(), 4)
)

print(
    "Mean macro F1:",
    round(fold_df["macro_f1"].mean(), 4)
)

print(
    "Macro F1 standard deviation:",
    round(fold_df["macro_f1"].std(), 4)
)

print("\n========== OVERALL CLASSIFICATION REPORT ==========")

print(
    classification_report(
        predictions["actual"],
        predictions["predicted"],
        labels=classes,
        zero_division=0
    )
)

print("\n========== CONFUSION MATRIX ==========")

print(
    pd.DataFrame(
        confusion_matrix(
            predictions["actual"],
            predictions["predicted"],
            labels=classes
        ),
        index=[f"Actual_{c}" for c in classes],
        columns=[f"Predicted_{c}" for c in classes]
    )
)

print("\n========== ACTIVITY-WISE RESULTS ==========")

for activity in sorted(predictions["activity"].unique()):

    subset = predictions[
        predictions["activity"] == activity
    ]

    print(f"\nActivity: {activity}")
    print(
        "Accuracy:",
        round(
            accuracy_score(
                subset["actual"],
                subset["predicted"]
            ),
            4
        )
    )

    print(
        "Macro F1:",
        round(
            f1_score(
                subset["actual"],
                subset["predicted"],
                average="macro",
                zero_division=0
            ),
            4
        )
    )

    print(
        classification_report(
            subset["actual"],
            subset["predicted"],
            labels=classes,
            zero_division=0
        )
    )

print("\nResults saved in:", OUTPUT_DIR)
print("CONSISTENT SENSOR MODEL EVALUATION COMPLETED")
