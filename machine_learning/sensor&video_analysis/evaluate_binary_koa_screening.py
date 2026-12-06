
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# =========================================================
# CONFIGURATION
# =========================================================

BASE = "results/video_gait_full_inventory"

FEATURE_FILE = os.path.join(
    BASE,
    "participant_level_evaluation",
    "paired_participant_features.csv"
)

OUTPUT_DIR = os.path.join(
    BASE,
    "binary_koa_screening"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
N_SPLITS = 5

CLASS_NAMES = ["Healthy", "KOA"]

# =========================================================
# LOAD PARTICIPANT-LEVEL DATA
# =========================================================

print("=" * 75)
print("BINARY KOA SCREENING EVALUATION")
print("=" * 75)

df = pd.read_csv(FEATURE_FILE)

print("\nLoaded records:", len(df))
print("Available columns:", len(df.columns))

required = ["group_id", "severity", "dataset"]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(
        f"Required columns missing: {missing}"
    )

# Keep only labels that belong to the video dataset.
df["severity"] = df["severity"].astype(str).str.strip()

df = df[
    df["severity"].isin(
        ["Healthy", "Early", "Moderate", "Severe"]
    )
].copy()

# Binary target.
df["binary_label"] = np.where(
    df["severity"] == "Healthy",
    "Healthy",
    "KOA"
)

print("\nBinary class distribution:")
print(df["binary_label"].value_counts())

# =========================================================
# MODEL DEFINITIONS
# =========================================================

models = {
    "Dummy": DummyClassifier(
        strategy="prior"
    ),

    "Logistic_Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=SEED
        ))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=SEED
        ))
    ]),

    "Random_Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1
        ))
    ])
}

# =========================================================
# FEATURE SELECTION
# =========================================================

def select_features(dataset_name):

    if dataset_name == "left_knee":
        return [
            c for c in df.columns
            if c.startswith("left_independent_")
        ]

    if dataset_name == "right_knee":
        return [
            c for c in df.columns
            if c.startswith("right_independent_")
        ]

    if dataset_name == "bilateral":

        features = [
            c for c in df.columns
            if c.startswith("left_bilateral_")
            or c.startswith("right_bilateral_")
        ]

        features += [
            "left_right_mean_difference",
            "left_right_std_difference"
        ]

        return list(dict.fromkeys(features))

    raise ValueError("Unknown dataset")


# =========================================================
# EVALUATION
# =========================================================

def evaluate_dataset(dataset_name):

    print("\n" + "=" * 75)
    print("DATASET:", dataset_name)
    print("=" * 75)

    data = df[
        df["dataset"] == dataset_name
    ].copy()

    feature_cols = select_features(dataset_name)

    if not feature_cols:
        print("No features found. Skipping.")
        return []

    # Ensure one participant contributes only one row.
    duplicates = data["group_id"].duplicated().sum()

    if duplicates:
        raise ValueError(
            f"{dataset_name}: Found {duplicates} duplicate "
            "participant rows. Resolve duplicates before evaluation."
        )

    # Convert features to numeric values.
    X = data[feature_cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    y = data["binary_label"].astype(str)

    # Remove rows with no usable feature values.
    valid = X.notna().any(axis=1)

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)

    participant_ids = (
        data.loc[valid, "group_id"].astype(str).reset_index(drop=True)
    )

    print("Participants:", len(X))
    print("Features:", len(feature_cols))
    print("Missing feature values:", int(X.isna().sum().sum()))

    print("\nClass distribution:")
    print(y.value_counts())

    if y.value_counts().min() < N_SPLITS:
        print("Insufficient minority-class participants for 5 folds.")
        return []

    print("\nSelected features:")
    for feature in feature_cols:
        print(" -", feature)

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED
    )

    results = []

    # =====================================================
    # EACH MODEL
    # =====================================================

    for model_name, estimator in models.items():

        print("\n" + "-" * 65)
        print("MODEL:", model_name)
        print("-" * 65)

        oof_predictions = np.empty(
            len(y),
            dtype=object
        )

        oof_scores = np.full(
            len(y),
            np.nan,
            dtype=float
        )

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X, y), start=1
        ):

            model = estimator

            model.fit(
                X.iloc[train_idx],
                y.iloc[train_idx]
            )

            predictions = model.predict(
                X.iloc[test_idx]
            )

            oof_predictions[test_idx] = predictions

            # KOA probability for ROC-AUC.
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(
                    X.iloc[test_idx]
                )

                classes = list(model.classes_)

                if "KOA" in classes:
                    koa_index = classes.index("KOA")
                    oof_scores[test_idx] = probabilities[:, koa_index]

            fold_accuracy = accuracy_score(
                y.iloc[test_idx],
                predictions
            )

            fold_f1 = f1_score(
                y.iloc[test_idx],
                predictions,
                pos_label="KOA",
                zero_division=0
            )

            print(
                f"Fold {fold}: "
                f"Accuracy={fold_accuracy:.4f}, "
                f"KOA F1={fold_f1:.4f}"
            )

        # =================================================
        # POOLED OUT-OF-FOLD METRICS
        # =================================================

        accuracy = accuracy_score(y, oof_predictions)

        balanced = balanced_accuracy_score(
            y,
            oof_predictions
        )

        precision = precision_score(
            y,
            oof_predictions,
            pos_label="KOA",
            zero_division=0
        )

        sensitivity = recall_score(
            y,
            oof_predictions,
            pos_label="KOA",
            zero_division=0
        )

        specificity = recall_score(
            y,
            oof_predictions,
            pos_label="Healthy",
            zero_division=0
        )

        koa_f1 = f1_score(
            y,
            oof_predictions,
            pos_label="KOA",
            zero_division=0
        )

        macro_f1 = f1_score(
            y,
            oof_predictions,
            average="macro",
            zero_division=0
        )

        auc = np.nan

        if np.isfinite(oof_scores).all():
            binary_actual = (y == "KOA").astype(int)
            auc = roc_auc_score(
                binary_actual,
                oof_scores
            )

        print("\nPOOLED OUT-OF-FOLD RESULTS")
        print("Accuracy:", round(accuracy, 4))
        print("Balanced accuracy:", round(balanced, 4))
        print("KOA sensitivity:", round(sensitivity, 4))
        print("Healthy specificity:", round(specificity, 4))
        print("KOA precision:", round(precision, 4))
        print("KOA F1:", round(koa_f1, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("ROC-AUC:", round(auc, 4) if np.isfinite(auc) else "N/A")

        print("\nClassification report:")
        print(classification_report(
            y,
            oof_predictions,
            labels=CLASS_NAMES,
            zero_division=0
        ))

        cm = confusion_matrix(
            y,
            oof_predictions,
            labels=CLASS_NAMES
        )

        print("\nConfusion matrix:")
        print(pd.DataFrame(
            cm,
            index=["Actual_Healthy", "Actual_KOA"],
            columns=["Predicted_Healthy", "Predicted_KOA"]
        ))

        # Save participant-level predictions.
        output = pd.DataFrame({
            "group_id": participant_ids,
            "actual": y,
            "predicted": oof_predictions,
            "koa_score": oof_scores,
            "model": model_name,
            "dataset": dataset_name
        })

        output.to_csv(
            os.path.join(
                OUTPUT_DIR,
                f"{dataset_name}_{model_name}_predictions.csv"
            ),
            index=False
        )

        results.append({
            "dataset": dataset_name,
            "model": model_name,
            "participants": len(y),
            "features": len(feature_cols),
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "koa_sensitivity": sensitivity,
            "healthy_specificity": specificity,
            "koa_precision": precision,
            "koa_f1": koa_f1,
            "macro_f1": macro_f1,
            "roc_auc": auc
        })

    return results


# =========================================================
# RUN ALL DATASETS
# =========================================================

all_results = []

for dataset_name in [
    "left_knee",
    "right_knee",
    "bilateral"
]:

    all_results.extend(
        evaluate_dataset(dataset_name)
    )

# =========================================================
# SAVE SUMMARY
# =========================================================

summary = pd.DataFrame(all_results)

summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "binary_screening_summary.csv"
    ),
    index=False
)

print("\n" + "=" * 75)
print("FINAL BINARY KOA SCREENING COMPARISON")
print("=" * 75)

if not summary.empty:
    print(
        summary.sort_values(
            ["koa_sensitivity", "balanced_accuracy"],
            ascending=False
        ).to_string(index=False)
    )

print("\nSaved results to:")
print(OUTPUT_DIR)

print("\nBINARY KOA SCREENING EVALUATION COMPLETED")
