
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE = "results/video_gait_full_inventory"

DATA_DIR = os.path.join(
    BASE, "prepared_datasets"
)

OUTPUT_DIR = os.path.join(
    BASE, "participant_level_evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = {
    "left_knee": {
        "file": "left_knee_dataset.csv",
        "best_model": "SVM"
    },
    "right_knee": {
        "file": "right_knee_dataset.csv",
        "best_model": "Logistic Regression"
    },
    "bilateral": {
        "file": "bilateral_dataset.csv",
        "best_model": "SVM"
    }
}

CLASSES = ["Early", "Healthy", "Moderate", "Severe"]

METADATA = [
    "participant_id",
    "category",
    "severity",
    "sequence",
    "video_path",
    "group_id"
]


def create_model(name):

    if name == "SVM":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                class_weight="balanced"
            ))
        ])

    if name == "Logistic Regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=3000,
                class_weight="balanced"
            ))
        ])

    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

    raise ValueError("Unknown model: " + name)


all_metrics = []
all_predictions = []
all_participant_data = []

print("=" * 70)
print("PARTICIPANT-LEVEL GAIT MODEL EVALUATION")
print("=" * 70)

for dataset_name, config in DATASETS.items():

    print("\n" + "=" * 70)
    print("DATASET:", dataset_name)
    print("=" * 70)

    path = os.path.join(DATA_DIR, config["file"])
    df = pd.read_csv(path)

    feature_columns = [
        c for c in df.columns if c not in METADATA
    ]

    # Keep only groups with both walking directions.
    paired_groups = []

    for group_id, group in df.groupby("group_id"):

        directions = set(group["sequence"])

        if (
            directions == {
                "Left_to_Right",
                "Right_to_Left"
            }
            and len(group) == 2
        ):
            paired_groups.append(group)

    if not paired_groups:
        print("No complete paired groups. Skipping.")
        continue

    paired_df = pd.concat(
        paired_groups,
        ignore_index=True
    )

    # Ensure each participant group has one actual class.
    label_counts = paired_df.groupby(
        "group_id"
    )["severity"].nunique()

    if (label_counts != 1).any():
        raise ValueError(
            "Inconsistent labels within participant groups."
        )

    # Average features across the two directions.
    participant_df = (
        paired_df
        .groupby("group_id")[feature_columns]
        .mean()
        .reset_index()
    )

    labels = (
        paired_df[["group_id", "severity"]]
        .drop_duplicates()
    )

    participant_df = participant_df.merge(
        labels,
        on="group_id",
        how="inner",
        validate="one_to_one"
    )

    X = participant_df[feature_columns]
    y = participant_df["severity"]

    print("Original video records:", len(paired_df))
    print("Participant groups:", len(participant_df))
    print("Features:", len(feature_columns))

    print("\nParticipant-level class counts:")
    print(y.value_counts().reindex(CLASSES, fill_value=0))

    if y.value_counts().min() < 5:
        print(
            "WARNING: A class has fewer than 5 groups. "
            "Five-fold stratification may not be reliable."
        )

    all_participant_data.append(
        participant_df.assign(dataset=dataset_name)
    )

    # Evaluate the previously selected best model.
    model_name = config["best_model"]

    print("\nSelected model:", model_name)

    model = create_model(model_name)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    oof_actual = []
    oof_predicted = []
    oof_group_ids = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        fold_model = create_model(model_name)
        fold_model.fit(X_train, y_train)

        predictions = fold_model.predict(X_test)

        acc = accuracy_score(y_test, predictions)

        bal_acc = balanced_accuracy_score(
            y_test, predictions
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0
        )

        print(
            f"Fold {fold}: "
            f"Accuracy={acc:.4f}, "
            f"Balanced Accuracy={bal_acc:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )

        oof_actual.extend(y_test.tolist())
        oof_predicted.extend(predictions.tolist())

        oof_group_ids.extend(
            participant_df.iloc[test_idx][
                "group_id"
            ].tolist()
        )

    # Pooled participant-level results.
    accuracy = accuracy_score(
        oof_actual, oof_predicted
    )

    balanced = balanced_accuracy_score(
        oof_actual, oof_predicted
    )

    macro_f1 = f1_score(
        oof_actual,
        oof_predicted,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    print("\nPARTICIPANT-LEVEL POOLED RESULTS")
    print("Accuracy:", round(accuracy, 4))
    print("Balanced Accuracy:", round(balanced, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification report:")
    print(
        classification_report(
            oof_actual,
            oof_predicted,
            labels=CLASSES,
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            oof_actual,
            oof_predicted,
            labels=CLASSES
        )
    )

    all_metrics.append({
        "dataset": dataset_name,
        "model": model_name,
        "participant_groups": len(participant_df),
        "features": len(feature_columns),
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1
    })

    for i in range(len(oof_actual)):
        all_predictions.append({
            "dataset": dataset_name,
            "model": model_name,
            "group_id": oof_group_ids[i],
            "actual": oof_actual[i],
            "predicted": oof_predicted[i],
            "correct": (
                oof_actual[i] == oof_predicted[i]
            )
        })


# Save outputs.
metrics_df = pd.DataFrame(all_metrics)
predictions_df = pd.DataFrame(all_predictions)
participants_df = pd.concat(
    all_participant_data,
    ignore_index=True
)

metrics_df.to_csv(
    os.path.join(
        OUTPUT_DIR, "participant_model_summary.csv"
    ),
    index=False
)

predictions_df.to_csv(
    os.path.join(
        OUTPUT_DIR, "participant_oof_predictions.csv"
    ),
    index=False
)

participants_df.to_csv(
    os.path.join(
        OUTPUT_DIR, "paired_participant_features.csv"
    ),
    index=False
)

print("\n" + "=" * 70)
print("PARTICIPANT-LEVEL EVALUATION COMPLETED")
print("=" * 70)

print("\nFINAL MODEL COMPARISON")
print(metrics_df.to_string(index=False))

print("\nSaved files:")
print("participant_model_summary.csv")
print("participant_oof_predictions.csv")
print("paired_participant_features.csv")

print("\nOutput directory:", OUTPUT_DIR)
