
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

INPUT_FILE = "datasets/processed/sensor_train.csv"
OUTPUT_DIR = "results/sensor_activity_evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

metadata = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

features = [c for c in df.columns if c not in metadata]

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

X = df[features]
y = df["health_label"]
groups = df["Name"]

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]

    print(f"\n========== FOLD {fold} ==========")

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

    probability_df = pd.DataFrame(
        probabilities,
        columns=[f"p_{c}" for c in classes]
    )

    probability_df["Name"] = val_df["Name"].values
    probability_df["activity"] = val_df["activity"].values
    probability_df["actual"] = val_df["health_label"].values

    for activity in sorted(val_df["activity"].unique()):

        subset = probability_df[
            probability_df["activity"] == activity
        ].copy()

        probability_columns = [f"p_{c}" for c in classes]

        grouped_prob = (
            subset.groupby("Name")[probability_columns]
            .mean()
        )

        actual = (
            subset.groupby("Name")["actual"]
            .first()
        )

        predicted = classes[
            np.argmax(grouped_prob.values, axis=1)
        ]

        accuracy = accuracy_score(actual, predicted)

        macro_f1 = f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        results.append({
            "fold": fold,
            "activity": activity,
            "participants": len(actual),
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

        print(
            f"{activity}: "
            f"Participants={len(actual)}, "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    f"{OUTPUT_DIR}/fold_results.csv",
    index=False
)

summary = (
    results_df.groupby("activity")
    .agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_macro_f1=("macro_f1", "mean"),
        std_macro_f1=("macro_f1", "std"),
        mean_participants=("participants", "mean")
    )
    .reset_index()
)

summary.to_csv(
    f"{OUTPUT_DIR}/activity_summary.csv",
    index=False
)

print("\n========== ACTIVITY-WISE RESULTS ==========")
print(summary.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR)
print("ACTIVITY EVALUATION COMPLETED")
