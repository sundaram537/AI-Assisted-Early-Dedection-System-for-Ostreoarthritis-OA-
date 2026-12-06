
import os
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold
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
    roc_auc_score
)

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = "results/video_gait_full_inventory"

INPUT_FILE = os.path.join(
    BASE_DIR,
    "participant_level_evaluation",
    "paired_participant_features.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "repeated_binary_validation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 20

DATASETS = [
    "left_knee",
    "right_knee",
    "bilateral"
]

# =========================================================
# LOAD DATA
# =========================================================

print("=" * 75)
print("REPEATED BINARY KOA SCREENING VALIDATION")
print("=" * 75)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("\nLoaded records:", len(df))

required = ["group_id", "severity", "dataset"]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df["severity"] = df["severity"].astype(str).str.strip()
df["dataset"] = df["dataset"].astype(str).str.strip()

df = df[
    df["severity"].isin(
        ["Healthy", "Early", "Moderate", "Severe"]
    )
].copy()

df["binary_label"] = np.where(
    df["severity"] == "Healthy",
    "Healthy",
    "KOA"
)

print("\nOverall binary label counts:")
print(df["binary_label"].value_counts())

# =========================================================
# FEATURE SELECTION
# =========================================================

def get_features(dataset_name):

    if dataset_name == "left_knee":

        return [
            c for c in df.columns
            if c.startswith("left_independent_")
        ]

    elif dataset_name == "right_knee":

        return [
            c for c in df.columns
            if c.startswith("right_independent_")
        ]

    elif dataset_name == "bilateral":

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

    else:
        raise ValueError("Unknown dataset")

# =========================================================
# MODEL DEFINITIONS
# =========================================================

def get_models():

    return {

        "Logistic_Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE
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
                random_state=RANDOM_STATE
            ))
        ]),

        "Random_Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),

        "Dummy": DummyClassifier(
            strategy="prior"
        )
    }

# =========================================================
# METRICS
# =========================================================

def calculate_metrics(y_true, y_pred, y_score):

    return {

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "koa_sensitivity": recall_score(
            y_true,
            y_pred,
            pos_label="KOA",
            zero_division=0
        ),

        "healthy_specificity": recall_score(
            y_true,
            y_pred,
            pos_label="Healthy",
            zero_division=0
        ),

        "koa_precision": precision_score(
            y_true,
            y_pred,
            pos_label="KOA",
            zero_division=0
        ),

        "koa_f1": f1_score(
            y_true,
            y_pred,
            pos_label="KOA",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            (np.asarray(y_true) == "KOA").astype(int),
            y_score
        )
    }

# =========================================================
# DATASET EVALUATION
# =========================================================

all_repeat_results = []
all_fold_results = []

for dataset_name in DATASETS:

    print("\n" + "=" * 75)
    print("DATASET:", dataset_name)
    print("=" * 75)

    data = df[
        df["dataset"] == dataset_name
    ].copy().reset_index(drop=True)

    if data.empty:
        raise ValueError(
            f"No records found for {dataset_name}"
        )

    # One row per participant group.
    if data["group_id"].duplicated().any():

        duplicates = data.loc[
            data["group_id"].duplicated(),
            "group_id"
        ].tolist()

        raise ValueError(
            f"Duplicate participant groups in {dataset_name}: "
            f"{duplicates}"
        )

    feature_cols = get_features(dataset_name)

    if not feature_cols:
        raise ValueError(
            f"No features found for {dataset_name}"
        )

    missing_features = [
        col for col in feature_cols
        if col not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    X = data[feature_cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    y = data["binary_label"].reset_index(drop=True)

    group_ids = (
        data["group_id"]
        .astype(str)
        .reset_index(drop=True)
    )

    # Remove rows where every feature is missing.
    valid_rows = X.notna().any(axis=1)

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)
    group_ids = group_ids.loc[valid_rows].reset_index(drop=True)

    if X.isna().all(axis=0).any():
        empty_columns = X.columns[
            X.isna().all(axis=0)
        ].tolist()

        raise ValueError(
            f"Entirely missing feature columns: {empty_columns}"
        )

    print("Participants:", len(X))
    print("Features:", len(feature_cols))

    print("\nClass counts:")
    print(y.value_counts())

    if y.value_counts().min() < N_SPLITS:
        raise ValueError(
            "Insufficient minority-class samples for five folds."
        )

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE
    )

    # =====================================================
    # MODEL LOOP
    # =====================================================

    for model_name, estimator in get_models().items():

        print("\n----------------------------------------------")
        print("MODEL:", model_name)
        print("----------------------------------------------")

        # Keys are 1 through 20.
        repeat_predictions = {

            repeat: {

                "actual": np.full(
                    len(y), None, dtype=object
                ),

                "predicted": np.full(
                    len(y), None, dtype=object
                ),

                "score": np.full(
                    len(y), np.nan, dtype=float
                )

            }

            for repeat in range(1, N_REPEATS + 1)
        }

        # =================================================
        # CROSS-VALIDATION FOLDS
        # =================================================

        for split_number, (train_idx, test_idx) in enumerate(
            cv.split(X, y)
        ):

            repeat_number = (
                split_number // N_SPLITS
            ) + 1

            fold_number = (
                split_number % N_SPLITS
            ) + 1

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            # Participant leakage check.
            train_groups = set(
                group_ids.iloc[train_idx]
            )

            test_groups = set(
                group_ids.iloc[test_idx]
            )

            overlap = train_groups.intersection(
                test_groups
            )

            if overlap:
                raise RuntimeError(
                    f"Participant leakage detected: {overlap}"
                )

            # Fresh model for every fold.
            model = clone(estimator)

            model.fit(
                X_train,
                y_train
            )

            predictions = model.predict(
                X_test
            )

            probabilities = model.predict_proba(
                X_test
            )

            classes = list(model.classes_)

            koa_index = classes.index("KOA")

            scores = probabilities[:, koa_index]

            # Store OOF predictions.
            repeat_predictions[repeat_number]["actual"][test_idx] = (
                y_test.to_numpy()
            )

            repeat_predictions[repeat_number]["predicted"][test_idx] = (
                predictions
            )

            repeat_predictions[repeat_number]["score"][test_idx] = (
                scores
            )

            # Fold-level metrics.
            fold_metrics = calculate_metrics(
                y_test.to_numpy(),
                predictions,
                scores
            )

            all_fold_results.append({

                "dataset": dataset_name,
                "model": model_name,
                "repeat": repeat_number,
                "fold": fold_number,

                "train_participants": len(train_idx),
                "test_participants": len(test_idx),

                **fold_metrics
            })

            print(
                f"Repeat {repeat_number:02d}/{N_REPEATS} "
                f"Fold {fold_number}/{N_SPLITS} "
                f"Accuracy={fold_metrics['accuracy']:.3f} "
                f"Sensitivity={fold_metrics['koa_sensitivity']:.3f} "
                f"Specificity={fold_metrics['healthy_specificity']:.3f}"
            )

        # =================================================
        # POOLED OOF METRICS FOR EACH REPETITION
        # =================================================

        for repeat_number in range(1, N_REPEATS + 1):

            stored = repeat_predictions[repeat_number]

            actual = stored["actual"]
            predicted = stored["predicted"]
            scores = stored["score"]

            if any(value is None for value in actual):
                raise RuntimeError(
                    f"Missing actual labels in repeat {repeat_number}"
                )

            if any(value is None for value in predicted):
                raise RuntimeError(
                    f"Missing predictions in repeat {repeat_number}"
                )

            if np.isnan(scores).any():
                raise RuntimeError(
                    f"Missing probability scores in repeat {repeat_number}"
                )

            repeat_metrics = calculate_metrics(
                actual,
                predicted,
                scores
            )

            all_repeat_results.append({

                "dataset": dataset_name,
                "model": model_name,
                "repeat": repeat_number,

                **repeat_metrics
            })

            prediction_output = pd.DataFrame({

                "group_id": group_ids,
                "actual": actual,
                "predicted": predicted,
                "koa_score": scores,

                "dataset": dataset_name,
                "model": model_name,
                "repeat": repeat_number

            })

            prediction_output.to_csv(

                os.path.join(
                    OUTPUT_DIR,
                    f"{dataset_name}_{model_name}_repeat_"
                    f"{repeat_number:02d}.csv"
                ),

                index=False
            )

        print(
            f"\nCompleted {model_name} for {dataset_name}"
        )

# =========================================================
# SAVE RESULTS
# =========================================================

repeat_df = pd.DataFrame(
    all_repeat_results
)

fold_df = pd.DataFrame(
    all_fold_results
)

repeat_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "repeat_level_metrics.csv"
    ),

    index=False
)

fold_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "fold_level_metrics.csv"
    ),

    index=False
)

# =========================================================
# SUMMARY: MEAN, STD, MIN, MAX
# =========================================================

metric_columns = [

    "accuracy",
    "balanced_accuracy",
    "koa_sensitivity",
    "healthy_specificity",
    "koa_precision",
    "koa_f1",
    "macro_f1",
    "roc_auc"

]

summary_rows = []

for (dataset_name, model_name), group in repeat_df.groupby(
    ["dataset", "model"]
):

    row = {

        "dataset": dataset_name,
        "model": model_name,

        "participants": int(
            group["repeat"].nunique() * 0
            + len(
                df[
                    df["dataset"] == dataset_name
                ]["group_id"].unique()
            )
        )

    }

    for metric in metric_columns:

        row[f"{metric}_mean"] = group[metric].mean()

        row[f"{metric}_std"] = group[metric].std(
            ddof=1
        )

        row[f"{metric}_min"] = group[metric].min()

        row[f"{metric}_max"] = group[metric].max()

    summary_rows.append(row)

summary = pd.DataFrame(
    summary_rows
)

summary.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "repeated_validation_summary.csv"
    ),

    index=False
)

# =========================================================
# DISPLAY FINAL SUMMARY
# =========================================================

print("\n" + "=" * 100)
print("REPEATED CROSS-VALIDATION FINAL SUMMARY")
print("=" * 100)

for dataset_name in DATASETS:

    print("\nDATASET:", dataset_name)

    subset = summary[
        summary["dataset"] == dataset_name
    ]

    columns = [

        "model",

        "accuracy_mean",
        "accuracy_std",

        "balanced_accuracy_mean",

        "koa_sensitivity_mean",
        "koa_sensitivity_std",

        "healthy_specificity_mean",
        "healthy_specificity_std",

        "macro_f1_mean",

        "roc_auc_mean",
        "roc_auc_std"

    ]

    print(
        subset[columns]
        .round(4)
        .to_string(index=False)
    )

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nREPEATED VALIDATION COMPLETED")
