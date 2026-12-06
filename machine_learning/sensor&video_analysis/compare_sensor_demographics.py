
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

INPUT_FILE = "datasets/processed/sensor_train.csv"
OUTPUT_DIR = "results/sensor_demographic_comparison"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

sensor_features = [
    c for c in df.columns
    if c not in [
        "Name", "Gender", "Age", "BMI",
        "activity", "health_label", "sequence_length"
    ]
]

demographic_features = ["Age", "BMI"]

feature_groups = {
    "Sensor_only": sensor_features,
    "Demographics_only": demographic_features,
    "Sensor_plus_demographics":
        sensor_features + demographic_features
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

X = df[sensor_features]
y = df["health_label"]
groups = df["Name"]

results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]

    print(f"\n========== FOLD {fold} ==========")

    if set(train_df["Name"]) & set(val_df["Name"]):
        raise RuntimeError("Participant leakage detected!")

    for group_name, selected_features in feature_groups.items():

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=5000,
                random_state=42
            ))
        ])

        model.fit(
            train_df[selected_features],
            train_df["health_label"]
        )

        probabilities = model.predict_proba(
            val_df[selected_features]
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

        prob_cols = [f"p_{c}" for c in classes]

        grouped_prob = (
            prob_df.groupby(["Name", "activity"])[prob_cols]
            .mean()
        )

        actual = (
            prob_df.groupby(["Name", "activity"])["actual"]
            .first()
        )

        predicted = classes[
            np.argmax(grouped_prob.values, axis=1)
        ]

        overall_accuracy = accuracy_score(
            actual, predicted
        )

        overall_f1 = f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        results.append({
            "fold": fold,
            "feature_group": group_name,
            "activity": "Combined",
            "accuracy": overall_accuracy,
            "macro_f1": overall_f1
        })

        for activity in sorted(val_df["activity"].unique()):

            mask = (
                prob_df["activity"] == activity
            )

            subset = prob_df[mask]

            grouped = (
                subset.groupby("Name")[prob_cols]
                .mean()
            )

            activity_actual = (
                subset.groupby("Name")["actual"]
                .first()
            )

            activity_predicted = classes[
                np.argmax(grouped.values, axis=1)
            ]

            acc = accuracy_score(
                activity_actual,
                activity_predicted
            )

            f1 = f1_score(
                activity_actual,
                activity_predicted,
                average="macro",
                zero_division=0
            )

            results.append({
                "fold": fold,
                "feature_group": group_name,
                "activity": activity,
                "accuracy": acc,
                "macro_f1": f1
            })

        print(
            f"{group_name}: "
            f"Combined accuracy={overall_accuracy:.4f}, "
            f"Macro F1={overall_f1:.4f}"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    f"{OUTPUT_DIR}/fold_results.csv",
    index=False
)

summary = (
    results_df.groupby(["feature_group", "activity"])
    .agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_macro_f1=("macro_f1", "mean"),
        std_macro_f1=("macro_f1", "std")
    )
    .reset_index()
    .sort_values(
        ["activity", "mean_macro_f1"],
        ascending=[True, False]
    )
)

summary.to_csv(
    f"{OUTPUT_DIR}/summary.csv",
    index=False
)

print("\n========== DEMOGRAPHIC COMPARISON ==========")
print(summary.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR)
print("DEMOGRAPHIC COMPARISON COMPLETED")
