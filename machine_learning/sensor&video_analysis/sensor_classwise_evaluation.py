
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

INPUT_FILE = "datasets/processed/sensor_train.csv"
OUTPUT_DIR = "results/sensor_classwise_evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

metadata = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

features = [c for c in df.columns if c not in metadata]

labels = ["Bad", "Healthy", "Moderate"]

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

X = df[features]
y = df["health_label"]
groups = df["Name"]

all_predictions = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]

    if set(train_df["Name"]) & set(val_df["Name"]):
        raise RuntimeError("Participant leakage detected!")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=5000,
            random_state=42
        ))
    ])

    model.fit(
        train_df[features],
        train_df["health_label"]
    )

    probabilities = model.predict_proba(
        val_df[features]
    )

    classes = model.named_steps[
        "classifier"
    ].classes_

    prob_df = pd.DataFrame(
        probabilities,
        columns=[f"p_{c}" for c in classes]
    )

    prob_df["Name"] = val_df["Name"].values
    prob_df["activity"] = val_df["activity"].values
    prob_df["actual"] = val_df["health_label"].values

    for activity in sorted(val_df["activity"].unique()):

        subset = prob_df[
            prob_df["activity"] == activity
        ]

        prob_columns = [f"p_{c}" for c in classes]

        grouped = (
            subset.groupby("Name")[prob_columns]
            .mean()
        )

        actual = (
            subset.groupby("Name")["actual"]
            .first()
        )

        predicted = classes[
            np.argmax(grouped.values, axis=1)
        ]

        for participant, true_label, pred_label in zip(
            actual.index,
            actual.values,
            predicted
        ):
            all_predictions.append({
                "fold": fold,
                "participant": participant,
                "activity": activity,
                "actual": true_label,
                "predicted": pred_label
            })

predictions = pd.DataFrame(all_predictions)

predictions.to_csv(
    f"{OUTPUT_DIR}/participant_predictions.csv",
    index=False
)

for activity in sorted(predictions["activity"].unique()):

    subset = predictions[
        predictions["activity"] == activity
    ]

    print("\n========================================")
    print("ACTIVITY:", activity)
    print("========================================")

    print("\nClassification report:")

    report = classification_report(
        subset["actual"],
        subset["predicted"],
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    print(report_df.round(4).to_string())

    report_df.to_csv(
        f"{OUTPUT_DIR}/{activity}_classification_report.csv"
    )

    cm = confusion_matrix(
        subset["actual"],
        subset["predicted"],
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{x}" for x in labels],
        columns=[f"Predicted_{x}" for x in labels]
    )

    print("\nConfusion matrix:")
    print(cm_df)

    cm_df.to_csv(
        f"{OUTPUT_DIR}/{activity}_confusion_matrix.csv"
    )

print("\nResults saved in:", OUTPUT_DIR)
print("CLASSWISE EVALUATION COMPLETED")
