
import os
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import accuracy_score, f1_score


INPUT_FILE = r"datasets\processed\sensor_train.csv"
OUTPUT_DIR = "results/activity_specific_models"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading training dataset...")

df = pd.read_csv(INPUT_FILE)

excluded = [
    "Name",
    "Gender",
    "Age",
    "BMI",
    "activity",
    "health_label",
    "sequence_length"
]

features = [
    col for col in df.columns
    if col not in excluded
]

# Aggregate augmented sequences into one row per participant/activity.
aggregation = {
    feature: "mean" for feature in features
}

aggregation["health_label"] = "nunique"

grouped = (
    df.groupby(["Name", "activity"])
    .agg(aggregation)
    .reset_index()
)

if (grouped["health_label"] != 1).any():
    raise ValueError(
        "Conflicting labels inside participant/activity groups."
    )

# Recover the original health label for each group.
labels = (
    df.groupby(["Name", "activity"])["health_label"]
    .first()
    .reset_index(drop=True)
)

grouped["health_label"] = labels

print("\nAggregated records:", len(grouped))
print("Unique participants:", grouped["Name"].nunique())

all_results = []

for activity in sorted(grouped["activity"].unique()):

    print("\n" + "=" * 60)
    print("ACTIVITY:", activity)
    print("=" * 60)

    subset = grouped[
        grouped["activity"] == activity
    ].copy().reset_index(drop=True)

    X = subset[features]
    y = subset["health_label"].astype(str)
    groups = subset["Name"].astype(str)

    print("Participants:", len(subset))
    print("\nClass distribution:")
    print(y.value_counts())

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "Majority Baseline": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=42
            ))
        ])
    }

    for model_name, model in models.items():

        print("\nModel:", model_name)

        fold_accuracies = []
        fold_f1_scores = []

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X, y, groups),
            start=1
        ):

            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            train_groups = set(groups.iloc[train_idx])
            val_groups = set(groups.iloc[val_idx])

            if train_groups.intersection(val_groups):
                raise RuntimeError(
                    "Participant leakage detected."
                )

            model.fit(X_train, y_train)
            predictions = model.predict(X_val)

            accuracy = accuracy_score(
                y_val, predictions
            )

            macro_f1 = f1_score(
                y_val,
                predictions,
                labels=["Bad", "Healthy", "Moderate"],
                average="macro",
                zero_division=0
            )

            fold_accuracies.append(accuracy)
            fold_f1_scores.append(macro_f1)

            print(
                f"Fold {fold}: "
                f"Accuracy={accuracy:.4f}, "
                f"Macro F1={macro_f1:.4f}"
            )

        mean_accuracy = sum(fold_accuracies) / len(fold_accuracies)
        mean_f1 = sum(fold_f1_scores) / len(fold_f1_scores)

        print("Mean Accuracy:", round(mean_accuracy, 4))
        print("Mean Macro F1:", round(mean_f1, 4))

        all_results.append({
            "activity": activity,
            "model": model_name,
            "mean_accuracy": mean_accuracy,
            "mean_macro_f1": mean_f1
        })


results = pd.DataFrame(all_results)

results.to_csv(
    f"{OUTPUT_DIR}/activity_model_comparison.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(results.to_string(index=False))

print("\nSaved results to:", OUTPUT_DIR)
print("\nACTIVITY-SPECIFIC EXPERIMENT COMPLETED")
