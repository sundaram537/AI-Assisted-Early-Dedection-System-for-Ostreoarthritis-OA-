
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = "results/video_gait_full_inventory"

DATA_DIR = os.path.join(
    BASE_DIR, "prepared_datasets"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "model_evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = {
    "left_knee": "left_knee_dataset.csv",
    "right_knee": "right_knee_dataset.csv",
    "bilateral": "bilateral_dataset.csv"
}

RANDOM_STATE = 42
N_SPLITS = 5

# ==========================================
# MODELS
# ==========================================

def create_models():

    return {
        "Majority Baseline": DummyClassifier(
            strategy="prior"
        ),

        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                class_weight="balanced",
                probability=True,
                random_state=RANDOM_STATE
            ))
        ])
    }


# ==========================================
# EVALUATION
# ==========================================

all_summary = []
all_fold_metrics = []
all_oof_predictions = []

for dataset_name, filename in DATASETS.items():

    print("\n" + "=" * 70)
    print("DATASET:", dataset_name)
    print("=" * 70)

    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path)

    metadata = [
        "participant_id",
        "category",
        "severity",
        "sequence",
        "video_path",
        "group_id"
    ]

    feature_columns = [
        c for c in df.columns if c not in metadata
    ]

    X = df[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    y = df["severity"].astype(str)
    groups = df["group_id"].astype(str)

    classes = np.array(
        ["Early", "Healthy", "Moderate", "Severe"]
    )

    print("Video records:", len(df))
    print("Groups:", groups.nunique())
    print("Features:", len(feature_columns))

    print("\nClass counts:")
    print(y.value_counts().to_string())

    # Group-aware stratified folds
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    splits = list(cv.split(X, y, groups))

    # Verify no group leakage
    for fold, (train_idx, test_idx) in enumerate(
        splits, start=1
    ):

        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])

        overlap = train_groups.intersection(test_groups)

        if overlap:
            raise RuntimeError(
                f"Group leakage in fold {fold}: {overlap}"
            )

    print("\nGroup leakage check: PASSED")

    models = create_models()

    for model_name, model in models.items():

        print("\n----------------------------------------")
        print("MODEL:", model_name)
        print("----------------------------------------")

        oof_predictions = np.empty(
            len(df), dtype=object
        )

        oof_probabilities = np.full(
            (len(df), len(classes)),
            np.nan
        )

        fold_scores = []

        for fold, (train_idx, test_idx) in enumerate(
            splits, start=1
        ):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            oof_predictions[test_idx] = predictions

            accuracy = accuracy_score(
                y_test, predictions
            )

            balanced_acc = balanced_accuracy_score(
                y_test, predictions
            )

            macro_f1 = f1_score(
                y_test,
                predictions,
                labels=classes,
                average="macro",
                zero_division=0
            )

            macro_precision = precision_score(
                y_test,
                predictions,
                labels=classes,
                average="macro",
                zero_division=0
            )

            macro_recall = recall_score(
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
                "balanced_accuracy": balanced_acc,
                "macro_f1": macro_f1,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall
            })

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    X_test
                )

                model_classes = model.classes_

                for j, class_name in enumerate(
                    model_classes
                ):

                    class_position = np.where(
                        classes == class_name
                    )[0][0]

                    oof_probabilities[
                        test_idx, class_position
                    ] = probabilities[:, j]

            print(
                f"Fold {fold}: "
                f"Accuracy={accuracy:.4f}, "
                f"Balanced Accuracy={balanced_acc:.4f}, "
                f"Macro F1={macro_f1:.4f}"
            )

        # ==================================
        # POOLED OUT-OF-FOLD EVALUATION
        # ==================================

        accuracy = accuracy_score(
            y, oof_predictions
        )

        balanced_acc = balanced_accuracy_score(
            y, oof_predictions
        )

        macro_f1 = f1_score(
            y,
            oof_predictions,
            labels=classes,
            average="macro",
            zero_division=0
        )

        macro_precision = precision_score(
            y,
            oof_predictions,
            labels=classes,
            average="macro",
            zero_division=0
        )

        macro_recall = recall_score(
            y,
            oof_predictions,
            labels=classes,
            average="macro",
            zero_division=0
        )

        print("\nPOOLED OOF RESULTS")
        print("Accuracy:", round(accuracy, 4))
        print("Balanced Accuracy:", round(balanced_acc, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("Macro Precision:", round(macro_precision, 4))
        print("Macro Recall:", round(macro_recall, 4))

        print("\nClassification Report:")
        print(
            classification_report(
                y,
                oof_predictions,
                labels=classes,
                zero_division=0
            )
        )

        print("Confusion Matrix:")
        print(
            confusion_matrix(
                y,
                oof_predictions,
                labels=classes
            )
        )

        # Save pooled results
        all_summary.append({
            "dataset": dataset_name,
            "model": model_name,
            "videos": len(df),
            "groups": groups.nunique(),
            "features": len(feature_columns),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_acc,
            "macro_f1": macro_f1,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall
        })

        all_fold_metrics.extend(fold_scores)

        result = df[metadata].copy()

        result["dataset"] = dataset_name
        result["model"] = model_name
        result["actual"] = y.values
        result["predicted"] = oof_predictions

        for j, class_name in enumerate(classes):
            result[f"probability_{class_name}"] = (
                oof_probabilities[:, j]
            )

        all_oof_predictions.append(result)


# ==========================================
# SAVE ALL RESULTS
# ==========================================

summary_df = pd.DataFrame(all_summary)
fold_df = pd.DataFrame(all_fold_metrics)
oof_df = pd.concat(
    all_oof_predictions,
    ignore_index=True
)

summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_summary.csv"),
    index=False
)

fold_df.to_csv(
    os.path.join(OUTPUT_DIR, "fold_metrics.csv"),
    index=False
)

oof_df.to_csv(
    os.path.join(OUTPUT_DIR, "oof_predictions.csv"),
    index=False
)

print("\n" + "=" * 70)
print("FULL-INVENTORY MODEL EVALUATION COMPLETED")
print("=" * 70)

print("\nMODEL COMPARISON:")
print(
    summary_df.sort_values(
        ["dataset", "macro_f1"],
        ascending=[True, False]
    ).to_string(index=False)
)

print("\nSaved files:")
print("model_summary.csv")
print("fold_metrics.csv")
print("oof_predictions.csv")

print("\nOutput directory:", OUTPUT_DIR)
