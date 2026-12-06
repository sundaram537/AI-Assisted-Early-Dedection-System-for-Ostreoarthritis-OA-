
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    roc_auc_score,
    f1_score
)

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = "results/video_gait_full_inventory"

INPUT_FILE = os.path.join(
    BASE_DIR,
    "independent_gait_features.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "metadata_confounding_test"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

DATASETS = [
    "left_knee",
    "right_knee",
    "bilateral"
]

PASS_COLUMNS = {
    "left_knee": "left_passes_2s",
    "right_knee": "right_passes_2s",
    "bilateral": "bilateral_passes_2s"
}

# =========================================================
# LOAD DATA
# =========================================================

print("=" * 85)
print("RECORDING METADATA-ONLY CONFOUNDING TEST")
print("=" * 85)

df = pd.read_csv(INPUT_FILE)

required = [
    "participant_id",
    "category",
    "severity",
    "sequence",
    "fps",
    "total_frames"
]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df["severity"] = df["severity"].astype(str).str.strip()
df["sequence"] = df["sequence"].astype(str).str.strip()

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

# Same participant across directions must remain in one fold.
df["group_id"] = (
    df["category"].astype(str) + "_"
    + df["severity"].astype(str) + "_"
    + df["participant_id"].astype(str)
)

df["fps"] = pd.to_numeric(
    df["fps"], errors="coerce"
)

df["total_frames"] = pd.to_numeric(
    df["total_frames"], errors="coerce"
)

df["duration_seconds"] = (
    df["total_frames"]
    / df["fps"].replace(0, np.nan)
)

print("\nTotal video records:", len(df))
print("Unique participant groups:", df["group_id"].nunique())

# =========================================================
# MODEL DEFINITIONS
# =========================================================

def get_models():

    return {
        "Metadata_Logistic_Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Metadata_Random_Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])
    }

# =========================================================
# METRICS
# =========================================================

def calculate_metrics(y_true, y_pred, scores):

    return {
        "accuracy": accuracy_score(y_true, y_pred),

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

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            (np.asarray(y_true) == "KOA").astype(int),
            scores
        )
    }

# =========================================================
# DATASET EVALUATION
# =========================================================

all_results = []
all_predictions = []

for dataset_name in DATASETS:

    print("\n" + "=" * 85)
    print("DATASET:", dataset_name)
    print("=" * 85)

    pass_col = PASS_COLUMNS[dataset_name]

    data = df[
        df[pass_col].astype(str).str.lower().isin(
            ["true", "1"]
        )
    ].copy()

    data = data.reset_index(drop=True)

    if data.empty:
        print("No usable records. Skipping.")
        continue

    # Only recording metadata.
    X = data[
        ["fps", "duration_seconds", "sequence"]
    ].copy()

    X["sequence"] = X["sequence"].map({
        "Left_to_Right": 0,
        "Right_to_Left": 1
    })

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    y = data["binary_label"].reset_index(drop=True)

    groups = (
        data["group_id"]
        .astype(str)
        .reset_index(drop=True)
    )

    if y.value_counts().min() < N_SPLITS:
        raise ValueError(
            "Insufficient class samples for grouped CV."
        )

    print("Video records:", len(data))
    print("Participant groups:", groups.nunique())
    print("Features:", list(X.columns))

    print("\nClass counts:")
    print(y.value_counts())

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for model_name, estimator in get_models().items():

        print("\nMODEL:", model_name)

        oof_predictions = np.empty(
            len(data), dtype=object
        )

        oof_scores = np.full(
            len(data), np.nan
        )

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X, y, groups),
            start=1
        ):

            train_groups = set(groups.iloc[train_idx])
            test_groups = set(groups.iloc[test_idx])

            if train_groups.intersection(test_groups):
                raise RuntimeError(
                    "Participant leakage detected!"
                )

            model = estimator

            model.fit(
                X.iloc[train_idx],
                y.iloc[train_idx]
            )

            predictions = model.predict(
                X.iloc[test_idx]
            )

            probabilities = model.predict_proba(
                X.iloc[test_idx]
            )

            classes = list(model.classes_)
            koa_index = classes.index("KOA")

            scores = probabilities[:, koa_index]

            oof_predictions[test_idx] = predictions
            oof_scores[test_idx] = scores

            print(
                f"Fold {fold}/{N_SPLITS} completed"
            )

        if np.isnan(oof_scores).any():
            raise RuntimeError(
                "Missing out-of-fold predictions."
            )

        # Aggregate predictions by participant.
        # A participant with two directions contributes
        # one final participant-level prediction.

        prediction_table = pd.DataFrame({

            "group_id": groups,
            "actual": y,
            "predicted": oof_predictions,
            "koa_score": oof_scores

        })

        participant_predictions = (
            prediction_table.groupby("group_id")
            .agg(
                actual=("actual", "first"),
                koa_score=("koa_score", "mean"),
                video_count=("actual", "size")
            )
            .reset_index()
        )

        participant_predictions["predicted"] = np.where(
            participant_predictions["koa_score"] >= 0.5,
            "KOA",
            "Healthy"
        )

        metrics = calculate_metrics(
            participant_predictions["actual"],
            participant_predictions["predicted"],
            participant_predictions["koa_score"]
        )

        all_results.append({

            "dataset": dataset_name,
            "model": model_name,
            "video_records": len(data),
            "participant_groups": len(participant_predictions),
            **metrics

        })

        participant_predictions["dataset"] = dataset_name
        participant_predictions["model"] = model_name

        all_predictions.append(
            participant_predictions
        )

        print("\nParticipant-level results:")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

# =========================================================
# SAVE RESULTS
# =========================================================

results = pd.DataFrame(all_results)

predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "metadata_only_model_results.csv"
    ),
    index=False
)

predictions.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "metadata_only_participant_predictions.csv"
    ),
    index=False
)

# =========================================================
# DISPLAY SUMMARY
# =========================================================

print("\n" + "=" * 100)
print("FINAL METADATA-ONLY MODEL RESULTS")
print("=" * 100)

print(
    results.round(4).to_string(index=False)
)

print("\nSaved results to:")
print(OUTPUT_DIR)

print("\nMETADATA CONFOUNDING TEST COMPLETED")
