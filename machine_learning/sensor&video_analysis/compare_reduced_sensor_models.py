
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

INPUT_FILE = "datasets/processed/sensor_train.csv"
OUTPUT_DIR = "results/reduced_sensor_model_comparison"

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
CORRELATION_THRESHOLD = 0.95

print("Loading sensor training data...")

df = pd.read_csv(INPUT_FILE)

metadata = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

features = [c for c in df.columns if c not in metadata]

X = df[features]
y = df["health_label"]
groups = df["Name"]

print("Training sequences:", len(df))
print("Participants:", groups.nunique())
print("Original features:", len(features))

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

results = []
feature_counts = []

def select_correlated_features(training_df, feature_columns):

    # Calculate correlations only from training participants.
    participant_data = (
        training_df.groupby(["Name", "activity"])[feature_columns]
        .mean()
    )

    corr = participant_data.corr().abs()

    upper = corr.where(
        np.triu(
            np.ones(corr.shape),
            k=1
        ).astype(bool)
    )

    to_drop = [
        column
        for column in upper.columns
        if any(upper[column] >= CORRELATION_THRESHOLD)
    ]

    selected = [
        feature
        for feature in feature_columns
        if feature not in to_drop
    ]

    return selected


def aggregate_predictions(
    validation_df,
    probabilities,
    classes
):

    probability_columns = [
        f"prob_{label}" for label in classes
    ]

    probability_df = pd.DataFrame(
        probabilities,
        columns=probability_columns
    )

    probability_df["Name"] = (
        validation_df["Name"].values
    )

    probability_df["activity"] = (
        validation_df["activity"].values
    )

    probability_df["actual"] = (
        validation_df["health_label"].values
    )

    # Average sequence probabilities for each participant/activity.
    grouped_probabilities = (
        probability_df.groupby(["Name", "activity"])
        [probability_columns]
        .mean()
    )

    actual = (
        probability_df.groupby(["Name", "activity"])
        ["actual"]
        .first()
    )

    predicted_indices = np.argmax(
        grouped_probabilities.values,
        axis=1
    )

    predicted = np.array(classes)[predicted_indices]

    return actual.values, predicted


print("\nStarting participant-grouped cross-validation...")

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()

    X_train = train_df[features]
    X_val = val_df[features]

    y_train = train_df["health_label"]

    print(f"\n========== FOLD {fold} ==========")
    print("Training participants:", train_df["Name"].nunique())
    print("Validation participants:", val_df["Name"].nunique())

    overlap = set(train_df["Name"]) & set(val_df["Name"])

    if overlap:
        raise RuntimeError(
            "Participant leakage detected!"
        )

    # Configuration 1: all 144 features.
    configurations = {
        "All_144_features": features
    }

    # Configuration 2: correlation reduction fitted on this fold's
    # training participants only.
    reduced_features = select_correlated_features(
        train_df,
        features
    )

    configurations["Reduced_features"] = reduced_features

    print("Reduced feature count:", len(reduced_features))

    feature_counts.append({
        "fold": fold,
        "original_features": len(features),
        "reduced_features": len(reduced_features)
    })

    for model_name, selected_features in configurations.items():

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=5000,
                random_state=RANDOM_STATE
            ))
        ])

        model.fit(
            train_df[selected_features],
            y_train
        )

        probabilities = model.predict_proba(
            val_df[selected_features]
        )

        actual, predicted = aggregate_predictions(
            val_df,
            probabilities,
            model.named_steps["classifier"].classes_
        )

        accuracy = accuracy_score(actual, predicted)

        macro_f1 = f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        results.append({
            "fold": fold,
            "model": model_name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "features": len(selected_features),
            "participants": val_df["Name"].nunique(),
            "participant_activity_groups": len(actual)
        })

        print(
            f"{model_name}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )


results_df = pd.DataFrame(results)
counts_df = pd.DataFrame(feature_counts)

results_df.to_csv(
    f"{OUTPUT_DIR}/fold_results.csv",
    index=False
)

counts_df.to_csv(
    f"{OUTPUT_DIR}/fold_feature_counts.csv",
    index=False
)

summary = (
    results_df.groupby("model")
    .agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_macro_f1=("macro_f1", "mean"),
        std_macro_f1=("macro_f1", "std"),
        mean_features=("features", "mean")
    )
    .reset_index()
)

summary.to_csv(
    f"{OUTPUT_DIR}/model_summary.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(summary.to_string(index=False))

print("\n========== FEATURE COUNTS PER FOLD ==========")
print(counts_df.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR)
print("\nCOMPARISON COMPLETED")
