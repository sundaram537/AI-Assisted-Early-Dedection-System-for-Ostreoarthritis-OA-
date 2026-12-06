
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = (
    "datasets/processed/consistent_sensor/"
    "sensor_features_consistent.csv"
)

OUTPUT_DIR = "results/feature_selection_experiment"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

metadata = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

features = [c for c in df.columns if c not in metadata]

X = df[features].replace([np.inf, -np.inf], np.nan)

if X.isna().any().any():
    raise ValueError("Missing or infinite features found.")

y = df["health_label"].astype(str)
groups = df["Name"].astype(str)
activities = df["activity"].astype(str)

classes = ["Bad", "Healthy", "Moderate"]

feature_counts = {
    "All_144": "all",
    "Top_30": 30,
    "Top_50": 50,
    "Top_75": 75
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

fold_results = []
prediction_results = []
selected_features = []

for config, k in feature_counts.items():

    print("\n==========", config, "==========")

    config_predictions = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        if set(groups.iloc[train_idx]) & set(groups.iloc[val_idx]):
            raise ValueError("Participant leakage detected.")

        steps = []

        if k != "all":
            selector = SelectKBest(
                score_func=f_classif,
                k=k
            )
            steps.append(("selector", selector))

        steps.extend([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=5000,
                class_weight={
                    "Bad": 1.0,
                    "Healthy": 1.0,
                    "Moderate": 2.0
                },
                random_state=42
            ))
        ])

        pipeline = Pipeline(steps)

        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(X_val)
        model_classes = list(
            pipeline.named_steps["model"].classes_
        )

        temp = pd.DataFrame({
            "Name": groups.iloc[val_idx].values,
            "activity": activities.iloc[val_idx].values,
            "actual": y_val.values
        })

        for cls in classes:
            temp["p_" + cls] = probabilities[
                :, model_classes.index(cls)
            ]

        grouped = temp.groupby(
            ["Name", "activity"], as_index=False
        ).mean(numeric_only=True)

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
        grouped["configuration"] = config

        accuracy = accuracy_score(
            grouped["actual"],
            grouped["predicted"]
        )

        macro_f1 = f1_score(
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
            f"Fold {fold}: Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}, "
            f"Moderate Recall={moderate_recall:.4f}"
        )

        fold_results.append({
            "configuration": config,
            "fold": fold,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "moderate_recall": moderate_recall
        })

        config_predictions.append(grouped)

        if k != "all":
            chosen = pipeline.named_steps[
                "selector"
            ].get_support()

            for feature in np.array(features)[chosen]:
                selected_features.append({
                    "configuration": config,
                    "fold": fold,
                    "feature": feature
                })

    prediction_results.append(
        pd.concat(config_predictions, ignore_index=True)
    )

fold_df = pd.DataFrame(fold_results)

pred_df = pd.concat(
    prediction_results,
    ignore_index=True
)

summary = fold_df.groupby("configuration").agg(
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

pred_df.to_csv(
    os.path.join(OUTPUT_DIR, "predictions.csv"),
    index=False
)

pd.DataFrame(selected_features).to_csv(
    os.path.join(OUTPUT_DIR, "selected_features_by_fold.csv"),
    index=False
)

summary.to_csv(
    os.path.join(OUTPUT_DIR, "summary.csv")
)

print("\n========== FEATURE SELECTION COMPARISON ==========")
print(summary)

print("\nResults saved in:", OUTPUT_DIR)
print("EXPERIMENT COMPLETED")
