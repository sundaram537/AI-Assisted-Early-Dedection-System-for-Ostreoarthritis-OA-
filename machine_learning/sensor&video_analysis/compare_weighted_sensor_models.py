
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

DATA_PATH = (
    "datasets/processed/consistent_sensor/"
    "sensor_features_consistent.csv"
)

OUTPUT_DIR = "results/weighted_sensor_experiment"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

metadata = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

feature_columns = [
    c for c in df.columns if c not in metadata
]

X = df[feature_columns].replace(
    [np.inf, -np.inf], np.nan
)

if X.isna().any().any():
    raise ValueError("Missing or infinite feature values found.")

y = df["health_label"].astype(str)
groups = df["Name"].astype(str)
activities = df["activity"].astype(str)

classes = ["Bad", "Healthy", "Moderate"]

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Standard_LR": None,
    "Balanced_LR": "balanced"
}

all_results = []
all_fold_metrics = []

print("========== CLASS-WEIGHT EXPERIMENT ==========")
print("Records:", len(df))
print("Participants:", groups.nunique())
print("Features:", len(feature_columns))

for model_name, class_weight in models.items():

    print("\n\nMODEL:", model_name)

    model_predictions = []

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
            raise ValueError("Participant leakage detected!")

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=5000,
                class_weight=class_weight,
                random_state=42
            ))
        ])

        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(X_val)

        probability_classes = list(
            pipeline.named_steps["model"].classes_
        )

        prob_df = pd.DataFrame(
            probabilities,
            columns=probability_classes,
            index=val_idx
        )

        # Aggregate sequence probabilities by participant
        # AND activity, preserving activity-specific labels.
        temp = pd.DataFrame({
            "Name": groups.iloc[val_idx].values,
            "activity": activities.iloc[val_idx].values,
            "actual": y_val.values
        }, index=val_idx)

        for cls in classes:
            temp["p_" + cls] = prob_df[cls].values

        aggregated = temp.groupby(
            ["Name", "activity"], as_index=False
        ).agg({
            "actual": "first",
            "p_Bad": "mean",
            "p_Healthy": "mean",
            "p_Moderate": "mean"
        })

        if (
            temp.groupby(["Name", "activity"])["actual"]
            .nunique().max() > 1
        ):
            raise ValueError(
                "Conflicting labels within participant/activity."
            )

        aggregated["predicted"] = (
            aggregated[["p_Bad", "p_Healthy", "p_Moderate"]]
            .idxmax(axis=1)
            .str.replace("p_", "", regex=False)
        )

        aggregated["fold"] = fold
        aggregated["model"] = model_name

        accuracy = accuracy_score(
            aggregated["actual"],
            aggregated["predicted"]
        )

        macro_f1 = f1_score(
            aggregated["actual"],
            aggregated["predicted"],
            labels=classes,
            average="macro",
            zero_division=0
        )

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )

        all_fold_metrics.append({
            "model": model_name,
            "fold": fold,
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

        model_predictions.append(aggregated)

    predictions = pd.concat(
        model_predictions,
        ignore_index=True
    )

    all_results.append(predictions)

    print("\nOVERALL RESULTS:", model_name)

    print(
        "Accuracy:",
        round(
            accuracy_score(
                predictions["actual"],
                predictions["predicted"]
            ), 4
        )
    )

    print(
        "Macro F1:",
        round(
            f1_score(
                predictions["actual"],
                predictions["predicted"],
                labels=classes,
                average="macro",
                zero_division=0
            ), 4
        )
    )

    print("\nClassification report:")

    print(classification_report(
        predictions["actual"],
        predictions["predicted"],
        labels=classes,
        zero_division=0
    ))

    print("Confusion matrix:")

    print(confusion_matrix(
        predictions["actual"],
        predictions["predicted"],
        labels=classes
    ))

    print("\nPredicted class distribution:")
    print(predictions["predicted"].value_counts())

    print("\nModerate-class recall:")

    moderate = predictions[
        predictions["actual"] == "Moderate"
    ]

    print(
        (moderate["predicted"] == "Moderate").mean()
    )

combined = pd.concat(
    all_results,
    ignore_index=True
)

fold_metrics = pd.DataFrame(all_fold_metrics)

combined.to_csv(
    os.path.join(OUTPUT_DIR, "predictions.csv"),
    index=False
)

fold_metrics.to_csv(
    os.path.join(OUTPUT_DIR, "fold_metrics.csv"),
    index=False
)

print("\n========== FINAL COMPARISON ==========")

print(
    fold_metrics.groupby("model")[
        ["accuracy", "macro_f1"]
    ].agg(["mean", "std"]).round(4)
)

print("\nResults saved in:", OUTPUT_DIR)
print("EXPERIMENT COMPLETED")
