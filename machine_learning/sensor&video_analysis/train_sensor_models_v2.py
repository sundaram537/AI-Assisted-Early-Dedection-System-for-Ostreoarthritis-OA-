
import os
import numpy as np
import pandas as pd

from sklearn.base import clone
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
    classification_report,
    confusion_matrix
)

# =====================================================
# CONFIGURATION
# =====================================================

INPUT_FILE = (
    "datasets/processed/label_consistent_sensor/"
    "participant_split/sensor_train.csv"
)

OUTPUT_DIR = "results/sensor_model_v2_train_cv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

CLASSES = ["Bad", "Healthy", "Moderate"]

# =====================================================
# LOAD TRAINING DATA ONLY
# =====================================================

df = pd.read_csv(INPUT_FILE)

metadata_columns = [
    "Name",
    "Gender",
    "Age",
    "BMI",
    "activity",
    "health_label",
    "sequence_length"
]

feature_columns = [
    c for c in df.columns
    if c not in metadata_columns
]

X = df[feature_columns]
y = df["health_label"]
groups = df["Name"]

print("\n========== SENSOR MODEL V2 ==========")
print("Total windows:", len(df))
print("Unique participants:", df["Name"].nunique())
print("Sensor features:", len(feature_columns))
print("Activities:", df["activity"].nunique())
print("Cross-validation folds:", N_SPLITS)

# Confirm this is the training split.
if df["Name"].nunique() != 112:
    raise ValueError(
        "Expected 112 training participants. "
        "Check the INPUT_FILE path."
    )

if len(feature_columns) != 144:
    raise ValueError(
        "Expected 144 sensor features. "
        "Check the dataset columns."
    )

if set(y.unique()) != set(CLASSES):
    raise ValueError("Unexpected health labels detected.")

if X.select_dtypes(exclude=np.number).shape[1] > 0:
    raise ValueError("Non-numeric sensor features detected.")

if X.isna().any().any():
    raise ValueError("Missing sensor feature values detected.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Infinite sensor feature values detected.")

# One consistent label per participant.
participant_label_counts = (
    df.groupby("Name")["health_label"].nunique()
)

if (participant_label_counts > 1).any():
    raise ValueError("Participant label inconsistency detected.")

# Both activities should be present for every participant.
activity_counts = df.groupby("Name")["activity"].nunique()

if not (activity_counts == 2).all():
    raise ValueError(
        "Some participants do not have both activities."
    )

# =====================================================
# DEFINE MODELS
# =====================================================

models = {
    "Dummy": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", DummyClassifier(
            strategy="most_frequent"
        ))
    ]),

    "Logistic_Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Random_Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]),

    "SVM_RBF": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])
}

# =====================================================
# CROSS-VALIDATION
# =====================================================

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

fold_results = []
all_model_predictions = {}

probability_columns = [
    f"p_{c}" for c in CLASSES
]

for model_name, model_template in models.items():

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    model_fold_results = []
    model_predictions = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups),
        start=1
    ):

        train_df = df.iloc[train_idx].copy()
        val_df = df.iloc[val_idx].copy()

        train_names = set(train_df["Name"])
        val_names = set(val_df["Name"])

        overlap = train_names.intersection(val_names)

        if overlap:
            raise RuntimeError(
                "Participant leakage detected!"
            )

        model = clone(model_template)

        model.fit(
            train_df[feature_columns],
            train_df["health_label"]
        )

        probabilities = model.predict_proba(
            val_df[feature_columns]
        )

        classifier_classes = (
            model.named_steps["classifier"].classes_
        )

        # Align probabilities to the fixed class order.
        aligned = np.zeros(
            (len(val_df), len(CLASSES))
        )

        for j, class_name in enumerate(classifier_classes):
            class_position = CLASSES.index(class_name)
            aligned[:, class_position] = probabilities[:, j]

        prob_df = pd.DataFrame(
            aligned,
            columns=probability_columns
        )

        prob_df["Name"] = val_df["Name"].values
        prob_df["activity"] = val_df["activity"].values
        prob_df["actual"] = val_df["health_label"].values

        # Average window probabilities within each activity.
        activity_predictions = (
            prob_df.groupby(["Name", "activity"])[
                probability_columns
            ].mean().reset_index()
        )

        activity_actual = (
            prob_df.groupby(["Name", "activity"])["actual"]
            .first()
            .reset_index()
        )

        activity_predictions = activity_predictions.merge(
            activity_actual,
            on=["Name", "activity"]
        )

        activity_predictions["fold"] = fold

        activity_predictions["predicted"] = np.array(CLASSES)[
            np.argmax(
                activity_predictions[
                    probability_columns
                ].to_numpy(),
                axis=1
            )
        ]

        model_predictions.append(activity_predictions)

        # Average the two activity probabilities per participant.
        participant_predictions = (
            activity_predictions.groupby("Name")[
                probability_columns
            ].mean().reset_index()
        )

        participant_actual = (
            activity_predictions.groupby("Name")["actual"]
            .first()
            .reset_index()
        )

        participant_predictions = participant_predictions.merge(
            participant_actual,
            on="Name"
        )

        participant_predictions["predicted"] = np.array(CLASSES)[
            np.argmax(
                participant_predictions[
                    probability_columns
                ].to_numpy(),
                axis=1
            )
        ]

        accuracy = accuracy_score(
            participant_predictions["actual"],
            participant_predictions["predicted"]
        )

        balanced_accuracy = balanced_accuracy_score(
            participant_predictions["actual"],
            participant_predictions["predicted"]
        )

        macro_f1 = f1_score(
            participant_predictions["actual"],
            participant_predictions["predicted"],
            labels=CLASSES,
            average="macro",
            zero_division=0
        )

        print(f"\nFold {fold}")
        print("Training participants:", len(train_names))
        print("Validation participants:", len(val_names))
        print("Participant overlap:", len(overlap))
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced_accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")

        model_fold_results.append({
            "model": model_name,
            "fold": fold,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1,
            "training_participants": len(train_names),
            "validation_participants": len(val_names)
        })

    # =================================================
    # POOLED PARTICIPANT-LEVEL RESULTS
    # =================================================

    activity_oof = pd.concat(
        model_predictions,
        ignore_index=True
    )

    participant_oof = (
        activity_oof.groupby("Name")[
            probability_columns
        ].mean().reset_index()
    )

    participant_actual = (
        activity_oof.groupby("Name")["actual"]
        .first()
        .reset_index()
    )

    participant_oof = participant_oof.merge(
        participant_actual,
        on="Name"
    )

    participant_oof["predicted"] = np.array(CLASSES)[
        np.argmax(
            participant_oof[
                probability_columns
            ].to_numpy(),
            axis=1
        )
    ]

    participant_oof.to_csv(
        f"{OUTPUT_DIR}/{model_name}_participant_oof.csv",
        index=False
    )

    activity_oof.to_csv(
        f"{OUTPUT_DIR}/{model_name}_activity_oof.csv",
        index=False
    )

    pooled_accuracy = accuracy_score(
        participant_oof["actual"],
        participant_oof["predicted"]
    )

    pooled_balanced_accuracy = balanced_accuracy_score(
        participant_oof["actual"],
        participant_oof["predicted"]
    )

    pooled_macro_f1 = f1_score(
        participant_oof["actual"],
        participant_oof["predicted"],
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    print("\nPooled participant-level OOF results")
    print(f"Accuracy: {pooled_accuracy:.4f}")
    print(f"Balanced accuracy: {pooled_balanced_accuracy:.4f}")
    print(f"Macro F1: {pooled_macro_f1:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            participant_oof["actual"],
            participant_oof["predicted"],
            labels=CLASSES,
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(
        pd.DataFrame(
            confusion_matrix(
                participant_oof["actual"],
                participant_oof["predicted"],
                labels=CLASSES
            ),
            index=[f"Actual_{c}" for c in CLASSES],
            columns=[f"Predicted_{c}" for c in CLASSES]
        )
    )

    all_model_predictions[model_name] = {
        "accuracy": pooled_accuracy,
        "balanced_accuracy": pooled_balanced_accuracy,
        "macro_f1": pooled_macro_f1
    }

    fold_results.extend(model_fold_results)

# =====================================================
# SAVE RESULTS
# =====================================================

fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    f"{OUTPUT_DIR}/fold_metrics.csv",
    index=False
)

summary = pd.DataFrame([
    {
        "model": name,
        **metrics
    }
    for name, metrics in all_model_predictions.items()
])

summary = summary.sort_values(
    "macro_f1",
    ascending=False
)

summary.to_csv(
    f"{OUTPUT_DIR}/model_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(summary.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR)
print("SENSOR MODEL V2 TRAINING CROSS-VALIDATION COMPLETED")
