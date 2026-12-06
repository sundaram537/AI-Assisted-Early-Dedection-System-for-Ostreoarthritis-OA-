
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import accuracy_score, f1_score

INPUT_FILE = r"datasets\processed\sensor_train.csv"
OUTPUT_DIR = "results/sensor_architecture_comparison"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading training dataset...")

df = pd.read_csv(INPUT_FILE)

excluded = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

features = [c for c in df.columns if c not in excluded]

# One record per participant and activity.
aggregation = {feature: "mean" for feature in features}
aggregation["health_label"] = "nunique"

grouped = (
    df.groupby(["Name", "activity"])
    .agg(aggregation)
    .reset_index()
)

if (grouped["health_label"] != 1).any():
    raise ValueError("Conflicting labels within participant/activity.")

labels = (
    df.groupby(["Name", "activity"])["health_label"]
    .first()
    .reset_index(drop=True)
)

grouped["health_label"] = labels

grouped.to_csv(
    f"{OUTPUT_DIR}/aggregated_training_data.csv",
    index=False
)

print("Aggregated records:", len(grouped))
print("Participants:", grouped["Name"].nunique())

def make_model(baseline=False):
    if baseline:
        return DummyClassifier(strategy="most_frequent")

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ))
    ])

def evaluate_model(X, y, groups, model_name):

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])

        if train_groups.intersection(val_groups):
            raise RuntimeError("Participant leakage detected!")

        model = make_model(
            baseline=(model_name == "Majority Baseline")
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        macro_f1 = f1_score(
            y_val,
            predictions,
            labels=["Bad", "Healthy", "Moderate"],
            average="macro",
            zero_division=0
        )

        fold_results.append({
            "fold": fold,
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )

    fold_df = pd.DataFrame(fold_results)

    print("Mean accuracy:", round(fold_df["accuracy"].mean(), 4))
    print("Mean macro F1:", round(fold_df["macro_f1"].mean(), 4))

    return fold_df


all_results = []

# Experiment 1: pooled model and pooled baseline.
print("\n========================================")
print("POOLED MODELS: WALKING + CLIMBING")
print("========================================")

X = grouped[features]
y = grouped["health_label"].astype(str)
groups = grouped["Name"].astype(str)

for model_name in ["Majority Baseline", "Logistic Regression"]:

    print("\nModel:", model_name)

    fold_df = evaluate_model(
        X, y, groups, model_name
    )

    fold_df.to_csv(
        f"{OUTPUT_DIR}/pooled_{model_name.lower().replace(' ', '_')}.csv",
        index=False
    )

    all_results.append({
        "architecture": "Pooled",
        "activity": "Both",
        "model": model_name,
        "mean_accuracy": fold_df["accuracy"].mean(),
        "mean_macro_f1": fold_df["macro_f1"].mean(),
        "std_macro_f1": fold_df["macro_f1"].std()
    })


# Experiment 2: separate activity models.
for activity in sorted(grouped["activity"].unique()):

    print("\n========================================")
    print("ACTIVITY:", activity)
    print("========================================")

    subset = grouped[
        grouped["activity"] == activity
    ].reset_index(drop=True)

    X_activity = subset[features]
    y_activity = subset["health_label"].astype(str)
    groups_activity = subset["Name"].astype(str)

    for model_name in ["Majority Baseline", "Logistic Regression"]:

        print("\nModel:", model_name)

        fold_df = evaluate_model(
            X_activity,
            y_activity,
            groups_activity,
            model_name
        )

        safe_activity = activity.lower().replace("_data", "")

        fold_df.to_csv(
            f"{OUTPUT_DIR}/{safe_activity}_{model_name.lower().replace(' ', '_')}.csv",
            index=False
        )

        all_results.append({
            "architecture": "Activity-specific",
            "activity": activity,
            "model": model_name,
            "mean_accuracy": fold_df["accuracy"].mean(),
            "mean_macro_f1": fold_df["macro_f1"].mean(),
            "std_macro_f1": fold_df["macro_f1"].std()
        })


results = pd.DataFrame(all_results)

results.to_csv(
    f"{OUTPUT_DIR}/architecture_comparison.csv",
    index=False
)

print("\n========== ARCHITECTURE COMPARISON ==========")
print(results.to_string(index=False))

print("\nSaved results in:", OUTPUT_DIR)
print("\nARCHITECTURE COMPARISON COMPLETED")
