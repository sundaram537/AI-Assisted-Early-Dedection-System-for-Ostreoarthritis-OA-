
import os
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

warnings.filterwarnings("ignore")

BASE_DIR = (
    "results/video_gait_10_index_pilot_independent/"
    "prepared_datasets"
)

OUTPUT_DIR = (
    "results/video_gait_10_index_pilot_independent/"
    "model_evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = {
    "left_knee": "left_knee_dataset.csv",
    "right_knee": "right_knee_dataset.csv",
    "bilateral": "bilateral_dataset.csv"
}

MODELS = {
    "Majority Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        min_samples_leaf=2
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            class_weight="balanced"
        ))
    ])
}

all_results = []
all_predictions = []

for dataset_name, filename in DATASETS.items():

    print("\n" + "=" * 65)
    print("DATASET:", dataset_name)
    print("=" * 65)

    path = os.path.join(BASE_DIR, filename)
    df = pd.read_csv(path)

    # Select only the intended numerical gait features.
    if dataset_name == "left_knee":
        feature_columns = [
            c for c in df.columns
            if c.startswith("left_independent_")
        ]

    elif dataset_name == "right_knee":
        feature_columns = [
            c for c in df.columns
            if c.startswith("right_independent_")
        ]

    else:
        feature_columns = [
            c for c in df.columns
            if c.startswith((
                "left_bilateral_",
                "right_bilateral_"
            ))
        ] + [
            c for c in [
                "left_right_mean_difference",
                "left_right_std_difference"
            ]
            if c in df.columns
        ]

    X = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    y = df["target"].astype(str)
    groups = df["group_id"].astype(str)

    # Ensure there are no missing or infinite features.
    valid = np.isfinite(X.to_numpy()).all(axis=1)

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    groups = groups.loc[valid].reset_index(drop=True)
    metadata = df.loc[valid].reset_index(drop=True)

    classes = sorted(y.unique())

    print("Videos:", len(X))
    print("Features:", len(feature_columns))
    print("Recording groups:", groups.nunique())
    print("Classes:", classes)

    print("\nClass video counts:")
    print(y.value_counts().sort_index())

    print("\nClass recording-group counts:")
    print(
        pd.DataFrame({
            "target": y,
            "group_id": groups
        }).groupby("target")["group_id"].nunique()
    )

    # Five-fold group-aware stratified evaluation.
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    splits = list(cv.split(X, y, groups))

    # Explicitly verify no recording-group leakage.
    for fold, (train_idx, test_idx) in enumerate(splits, 1):

        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])

        overlap = train_groups.intersection(test_groups)

        if overlap:
            raise RuntimeError(
                f"Group leakage in fold {fold}: {overlap}"
            )

        missing_classes = (
            set(classes) - set(y.iloc[test_idx])
        )

        print(
            f"Fold {fold}: "
            f"train videos={len(train_idx)}, "
            f"test videos={len(test_idx)}, "
            f"test groups={groups.iloc[test_idx].nunique()}, "
            f"missing test classes={sorted(missing_classes)}"
        )

    # Evaluate each model using identical folds.
    for model_name, model in MODELS.items():

        print("\nModel:", model_name)

        oof_predictions = np.empty(len(y), dtype=object)
        fold_scores = []

        for fold, (train_idx, test_idx) in enumerate(splits, 1):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            oof_predictions[test_idx] = predictions

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            balanced_accuracy = balanced_accuracy_score(
                y_test,
                predictions
            )

            macro_f1 = f1_score(
                y_test,
                predictions,
                labels=classes,
                average="macro",
                zero_division=0
            )

            fold_scores.append({
                "dataset": dataset_name,
                "model": model_name,
                "fold": fold,
                "accuracy": accuracy,
                "balanced_accuracy": balanced_accuracy,
                "macro_f1": macro_f1
            })

            print(
                f"Fold {fold}: "
                f"Accuracy={accuracy:.4f}, "
                f"Balanced Accuracy={balanced_accuracy:.4f}, "
                f"Macro F1={macro_f1:.4f}"
            )

        # Overall out-of-fold metrics.
        overall_accuracy = accuracy_score(
            y,
            oof_predictions
        )

        overall_balanced_accuracy = balanced_accuracy_score(
            y,
            oof_predictions
        )

        overall_macro_f1 = f1_score(
            y,
            oof_predictions,
            labels=classes,
            average="macro",
            zero_division=0
        )

        print("\nMean fold metrics:")
        print(
            "Accuracy:",
            round(np.mean([x["accuracy"] for x in fold_scores]), 4)
        )
        print(
            "Balanced Accuracy:",
            round(np.mean([
                x["balanced_accuracy"] for x in fold_scores
            ]), 4)
        )
        print(
            "Macro F1:",
            round(np.mean([
                x["macro_f1"] for x in fold_scores
            ]), 4)
        )

        print("\nPooled out-of-fold classification report:")
        print(
            classification_report(
                y,
                oof_predictions,
                labels=classes,
                zero_division=0
            )
        )

        all_results.extend(fold_scores)

        for i in range(len(y)):
            all_predictions.append({
                "dataset": dataset_name,
                "model": model_name,
                "group_id": groups.iloc[i],
                "participant_id": metadata.loc[i, "participant_id"],
                "sequence": metadata.loc[i, "sequence"],
                "actual": y.iloc[i],
                "predicted": oof_predictions[i]
            })

        print(
            "Pooled OOF Accuracy:",
            round(overall_accuracy, 4)
        )
        print(
            "Pooled OOF Balanced Accuracy:",
            round(overall_balanced_accuracy, 4)
        )
        print(
            "Pooled OOF Macro F1:",
            round(overall_macro_f1, 4)
        )

# Save results.
results_df = pd.DataFrame(all_results)
predictions_df = pd.DataFrame(all_predictions)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "fold_metrics.csv"),
    index=False
)

predictions_df.to_csv(
    os.path.join(OUTPUT_DIR, "oof_predictions.csv"),
    index=False
)

summary = (
    results_df.groupby(["dataset", "model"])
    [["accuracy", "balanced_accuracy", "macro_f1"]]
    .agg(["mean", "std"])
)

summary.to_csv(
    os.path.join(OUTPUT_DIR, "model_summary.csv")
)

print("\n" + "=" * 65)
print("FINAL CROSS-VALIDATION SUMMARY")
print("=" * 65)

print(summary.round(4).to_string())

print("\nSaved results in:", OUTPUT_DIR)
print("Evaluation completed.")
