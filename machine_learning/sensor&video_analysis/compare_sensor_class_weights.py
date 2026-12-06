
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = (
    "datasets/processed/consistent_sensor/"
    "sensor_features_consistent.csv"
)

OUTPUT_DIR = "results/class_weight_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

metadata = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

features = [c for c in df.columns if c not in metadata]

X = df[features].replace([np.inf, -np.inf], np.nan)

if X.isna().any().any():
    raise ValueError("Missing or infinite feature values found.")

y = df["health_label"].astype(str)
groups = df["Name"].astype(str)
activities = df["activity"].astype(str)

classes = ["Bad", "Healthy", "Moderate"]

weights = {
    "Standard": None,
    "Balanced": "balanced",
    "Moderate_1_5": {
        "Bad": 1.0,
        "Healthy": 1.0,
        "Moderate": 1.5
    },
    "Moderate_2": {
        "Bad": 1.0,
        "Healthy": 1.0,
        "Moderate": 2.0
    }
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

fold_results = []
prediction_results = []

for name, weight in weights.items():

    print("\n==========", name, "==========")

    all_predictions = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):

        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])

        if train_groups.intersection(val_groups):
            raise ValueError("Participant leakage detected.")

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                max_iter=5000,
                class_weight=weight,
                random_state=42
            ))
        ])

        model.fit(X.iloc[train_idx], y.iloc[train_idx])

        probabilities = model.predict_proba(X.iloc[val_idx])
        model_classes = list(model.named_steps["lr"].classes_)

        temp = pd.DataFrame({
            "Name": groups.iloc[val_idx].values,
            "activity": activities.iloc[val_idx].values,
            "actual": y.iloc[val_idx].values
        })

        for cls in classes:
            temp["p_" + cls] = probabilities[
                :, model_classes.index(cls)
            ]

        grouped = temp.groupby(
            ["Name", "activity"], as_index=False
        ).mean(numeric_only=True)

        # Restore actual labels separately.
        labels = temp.groupby(
            ["Name", "activity"], as_index=False
        )["actual"].first()

        grouped = grouped.merge(
            labels,
            on=["Name", "activity"]
        )

        grouped["predicted"] = (
            grouped[["p_Bad", "p_Healthy", "p_Moderate"]]
            .idxmax(axis=1)
            .str.replace("p_", "", regex=False)
        )

        grouped["fold"] = fold
        grouped["weight_strategy"] = name

        acc = accuracy_score(
            grouped["actual"], grouped["predicted"]
        )

        macro = f1_score(
            grouped["actual"],
            grouped["predicted"],
            labels=classes,
            average="macro",
            zero_division=0
        )

        moderate = grouped[
            grouped["actual"] == "Moderate"
        ]

        moderate_recall = (
            moderate["predicted"] == "Moderate"
        ).mean()

        print(
            f"Fold {fold}: Accuracy={acc:.4f}, "
            f"Macro F1={macro:.4f}, "
            f"Moderate Recall={moderate_recall:.4f}"
        )

        fold_results.append({
            "strategy": name,
            "fold": fold,
            "accuracy": acc,
            "macro_f1": macro,
            "moderate_recall": moderate_recall
        })

        all_predictions.append(grouped)

    predictions = pd.concat(
        all_predictions, ignore_index=True
    )

    prediction_results.append(predictions)

    print(
        "Overall accuracy:",
        round(accuracy_score(
            predictions["actual"],
            predictions["predicted"]
        ), 4)
    )

    print(
        "Overall macro F1:",
        round(f1_score(
            predictions["actual"],
            predictions["predicted"],
            labels=classes,
            average="macro",
            zero_division=0
        ), 4)
    )

    print(
        "Overall Moderate recall:",
        round((
            predictions.loc[
                predictions["actual"] == "Moderate",
                "predicted"
            ] == "Moderate"
        ).mean(), 4)
    )

fold_df = pd.DataFrame(fold_results)

prediction_df = pd.concat(
    prediction_results, ignore_index=True
)

summary = fold_df.groupby("strategy").agg(
    mean_accuracy=("accuracy", "mean"),
    std_accuracy=("accuracy", "std"),
    mean_macro_f1=("macro_f1", "mean"),
    std_macro_f1=("macro_f1", "std"),
    mean_moderate_recall=("moderate_recall", "mean")
).round(4)

fold_df.to_csv(
    os.path.join(OUTPUT_DIR, "fold_metrics.csv"),
    index=False
)

prediction_df.to_csv(
    os.path.join(OUTPUT_DIR, "predictions.csv"),
    index=False
)

summary.to_csv(
    os.path.join(OUTPUT_DIR, "summary.csv")
)

print("\n========== FINAL WEIGHT COMPARISON ==========")
print(summary)

print("\nSaved in:", OUTPUT_DIR)
print("EXPERIMENT COMPLETED")
