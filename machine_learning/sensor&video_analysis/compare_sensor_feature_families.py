
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

INPUT_FILE = "datasets/processed/sensor_train.csv"
OUTPUT_DIR = "results/sensor_feature_family_corrected"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

metadata = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

all_features = [
    c for c in df.columns if c not in metadata
]

# Exact suffix-based feature separation.
dynamic_suffixes = (
    "_difference_mean_absolute",
    "_difference_std",
    "_difference_rms"
)

dynamic_features = [
    c for c in all_features
    if c.endswith(dynamic_suffixes)
]

statistical_features = [
    c for c in all_features
    if c not in dynamic_features
]

feature_groups = {
    "All_144": all_features,
    "Statistical_108": statistical_features,
    "Dynamic_36": dynamic_features
}

print("========== FEATURE GROUP AUDIT ==========")
print("All features:", len(all_features))
print("Statistical features:", len(statistical_features))
print("Dynamic features:", len(dynamic_features))

assert len(all_features) == 144
assert len(statistical_features) == 108
assert len(dynamic_features) == 36
assert set(statistical_features).isdisjoint(dynamic_features)
assert set(statistical_features) | set(dynamic_features) == set(all_features)

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

X = df[all_features]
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

        probability_df = pd.DataFrame(
            probabilities,
            columns=[f"p_{c}" for c in classes]
        )

        probability_df["Name"] = val_df["Name"].values
        probability_df["activity"] = val_df["activity"].values
        probability_df["actual"] = val_df["health_label"].values

        prob_cols = [f"p_{c}" for c in classes]

        grouped_prob = (
            probability_df.groupby(["Name", "activity"])[prob_cols]
            .mean()
        )

        actual = (
            probability_df.groupby(["Name", "activity"])["actual"]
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
            "feature_group": group_name,
            "feature_count": len(selected_features),
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

        print(
            f"{group_name}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    f"{OUTPUT_DIR}/fold_results.csv",
    index=False
)

summary = (
    results_df.groupby("feature_group")
    .agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_macro_f1=("macro_f1", "mean"),
        std_macro_f1=("macro_f1", "std"),
        feature_count=("feature_count", "first")
    )
    .reset_index()
    .sort_values("mean_macro_f1", ascending=False)
)

summary.to_csv(
    f"{OUTPUT_DIR}/summary.csv",
    index=False
)

print("\n========== CORRECTED FEATURE COMPARISON ==========")
print(summary.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR)
print("CORRECTED FEATURE ANALYSIS COMPLETED")
