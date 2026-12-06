
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

# =========================================================
# CONFIGURATION
# =========================================================

BASE = "results/video_gait_full_inventory"

FEATURE_FILE = os.path.join(
    BASE,
    "independent_gait_features.csv"
)

OUTPUT_DIR = os.path.join(
    BASE,
    "direction_averaging_evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
N_SPLITS = 5

EXPECTED_FEATURES = {
    "left_knee": 10,
    "right_knee": 10,
    "bilateral": 22
}

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(FEATURE_FILE)

df["group_id"] = (
    df["category"].astype(str)
    + "_"
    + df["severity"].astype(str)
    + "_"
    + df["participant_id"].astype(str)
)

df["direction"] = df["sequence"].map({
    "Left_to_Right": "LTR",
    "Right_to_Left": "RTL"
})

print("=" * 75)
print("DIRECTION AVERAGING EVALUATION")
print("=" * 75)

print("Loaded records:", len(df))
print("Unique participants:", df["group_id"].nunique())

# =========================================================
# EVALUATION FUNCTION
# =========================================================

def evaluate_dataset(dataset_name, pass_column):

    print("\n" + "=" * 70)
    print("DATASET:", dataset_name)
    print("=" * 70)

    # -----------------------------------------------------
    # SELECT CORRECT FEATURES
    # -----------------------------------------------------

    if dataset_name == "left_knee":

        feature_cols = [
            c for c in df.columns
            if c.startswith("left_independent_")
        ]

    elif dataset_name == "right_knee":

        feature_cols = [
            c for c in df.columns
            if c.startswith("right_independent_")
        ]

    elif dataset_name == "bilateral":

        left_features = [
            c for c in df.columns
            if c.startswith("left_bilateral_")
        ]

        right_features = [
            c for c in df.columns
            if c.startswith("right_bilateral_")
        ]

        difference_features = [
            "left_right_mean_difference",
            "left_right_std_difference"
        ]

        feature_cols = (
            left_features
            + right_features
            + difference_features
        )

    else:
        raise ValueError("Unknown dataset: " + dataset_name)

    feature_cols = list(dict.fromkeys(feature_cols))

    expected = EXPECTED_FEATURES[dataset_name]

    print("\nSelected feature count:", len(feature_cols))
    print("Expected feature count:", expected)

    if len(feature_cols) != expected:
        raise ValueError(
            f"{dataset_name}: Expected {expected} features, "
            f"but found {len(feature_cols)}. "
            f"Selected: {feature_cols}"
        )

    print("\nSelected features:")
    for feature in feature_cols:
        print(" -", feature)

    # -----------------------------------------------------
    # FILTER USABLE RECORDINGS
    # -----------------------------------------------------

    usable = df[
        df[pass_column].fillna(False).astype(bool)
        & df["direction"].isin(["LTR", "RTL"])
    ].copy()

    print("\nUsable video records:", len(usable))

    # -----------------------------------------------------
    # SEPARATE DIRECTIONS
    # -----------------------------------------------------

    ltr = usable[
        usable["direction"] == "LTR"
    ].copy()

    rtl = usable[
        usable["direction"] == "RTL"
    ].copy()

    # One record per participant and direction.
    ltr = (
        ltr.drop_duplicates("group_id")
        .set_index("group_id")
    )

    rtl = (
        rtl.drop_duplicates("group_id")
        .set_index("group_id")
    )

    # Participants with both usable directions.
    common = sorted(
        set(ltr.index).intersection(set(rtl.index))
    )

    print("LTR participants:", len(ltr))
    print("RTL participants:", len(rtl))
    print("Paired participants:", len(common))

    if len(common) < N_SPLITS:
        print("Not enough paired participants.")
        return []

    ltr = ltr.loc[common].copy()
    rtl = rtl.loc[common].copy()

    # -----------------------------------------------------
    # VERIFY LABELS
    # -----------------------------------------------------

    actual = ltr["severity"].astype(str)

    if not actual.equals(rtl["severity"].astype(str)):
        raise ValueError(
            "Severity labels do not match between directions."
        )

    print("\nParticipant class distribution:")
    print(actual.value_counts().sort_index().to_string())

    if actual.value_counts().min() < N_SPLITS:
        raise ValueError(
            "At least one class has fewer than "
            f"{N_SPLITS} participants."
        )

    # -----------------------------------------------------
    # BUILD FEATURE MATRICES
    # -----------------------------------------------------

    X_ltr = ltr[feature_cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X_rtl = rtl[feature_cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Average matching features across directions.
    X_avg = (X_ltr + X_rtl) / 2.0

    datasets = {
        "LTR_only": X_ltr,
        "RTL_only": X_rtl,
        "Direction_average": X_avg
    }

    # -----------------------------------------------------
    # CROSS-VALIDATION
    # -----------------------------------------------------

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED
    )

    classes = sorted(actual.unique())

    all_results = []

    for method, X in datasets.items():

        print("\n" + "-" * 65)
        print("METHOD:", method)
        print("-" * 65)

        print("Feature matrix shape:", X.shape)
        print("Missing feature values:", int(X.isna().sum().sum()))

        oof = np.empty(len(actual), dtype=object)

        fold_results = []

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X, actual),
            start=1
        ):

            model = Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        class_weight="balanced"
                    )
                )
            ])

            model.fit(
                X.iloc[train_idx],
                actual.iloc[train_idx]
            )

            predictions = model.predict(
                X.iloc[test_idx]
            )

            oof[test_idx] = predictions

            fold_accuracy = accuracy_score(
                actual.iloc[test_idx],
                predictions
            )

            fold_macro_f1 = f1_score(
                actual.iloc[test_idx],
                predictions,
                labels=classes,
                average="macro",
                zero_division=0
            )

            fold_results.append({
                "dataset": dataset_name,
                "method": method,
                "fold": fold,
                "accuracy": fold_accuracy,
                "macro_f1": fold_macro_f1
            })

            print(
                f"Fold {fold}: "
                f"Accuracy={fold_accuracy:.4f}, "
                f"Macro F1={fold_macro_f1:.4f}"
            )

        # -------------------------------------------------
        # POOLED OOF METRICS
        # -------------------------------------------------

        accuracy = accuracy_score(actual, oof)

        balanced = balanced_accuracy_score(
            actual,
            oof
        )

        macro = f1_score(
            actual,
            oof,
            labels=classes,
            average="macro",
            zero_division=0
        )

        print("\nPOOLED OOF RESULTS")
        print("Accuracy:", round(accuracy, 4))
        print("Balanced accuracy:", round(balanced, 4))
        print("Macro F1:", round(macro, 4))

        print("\nClassification report:")

        print(
            classification_report(
                actual,
                oof,
                labels=classes,
                zero_division=0
            )
        )

        # -------------------------------------------------
        # SAVE PREDICTIONS
        # -------------------------------------------------

        output = pd.DataFrame({
            "group_id": common,
            "actual": actual.values,
            "predicted": oof,
            "correct": actual.values == oof,
            "method": method,
            "dataset": dataset_name
        })

        output.to_csv(
            os.path.join(
                OUTPUT_DIR,
                f"{dataset_name}_{method}_predictions.csv"
            ),
            index=False
        )

        all_results.append({
            "dataset": dataset_name,
            "method": method,
            "participants": len(actual),
            "features": len(feature_cols),
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "macro_f1": macro
        })

        fold_df = pd.DataFrame(fold_results)

        fold_df.to_csv(
            os.path.join(
                OUTPUT_DIR,
                f"{dataset_name}_{method}_fold_metrics.csv"
            ),
            index=False
        )

    return all_results


# =========================================================
# RUN ALL DATASETS
# =========================================================

all_results = []

all_results += evaluate_dataset(
    "left_knee",
    "left_passes_2s"
)

all_results += evaluate_dataset(
    "right_knee",
    "right_passes_2s"
)

all_results += evaluate_dataset(
    "bilateral",
    "bilateral_passes_2s"
)

# =========================================================
# SAVE FINAL SUMMARY
# =========================================================

summary = pd.DataFrame(all_results)

summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "summary.csv"
    ),
    index=False
)

print("\n" + "=" * 75)
print("FINAL DIRECTION AVERAGING COMPARISON")
print("=" * 75)

if not summary.empty:

    print(
        summary.round(4).to_string(index=False)
    )

print("\nExpected feature verification:")
print("Left knee: 10")
print("Right knee: 10")
print("Bilateral: 22")

print("\nSaved results to:")
print(OUTPUT_DIR)

print("\nDIRECTION AVERAGING EVALUATION COMPLETED")
