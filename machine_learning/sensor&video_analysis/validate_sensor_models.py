
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

from xgboost import XGBClassifier


TRAIN_FILE = r"datasets\processed\sensor_train.csv"
OUTPUT_DIR = "results/sensor_cross_validation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading training dataset...")

df = pd.read_csv(TRAIN_FILE)

excluded = [
    "Name", "Gender", "Age", "BMI",
    "activity", "health_label", "sequence_length"
]

feature_columns = [
    c for c in df.columns if c not in excluded
]

X = df[feature_columns].copy()

encoder = LabelEncoder()
y = encoder.fit_transform(df["health_label"].astype(str))

groups = df["Name"].astype(str)

print("Training records:", len(df))
print("Unique participants:", groups.nunique())
print("Features:", len(feature_columns))
print("Classes:", list(encoder.classes_))

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


def scaled_model(classifier):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", classifier)
    ])


models = {
    "Logistic Regression": scaled_model(
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        )
    ),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "KNN": scaled_model(
        KNeighborsClassifier(
            n_neighbors=7,
            weights="distance"
        )
    ),

    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=len(encoder.classes_),
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        ))
    ])
}


all_results = []

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("VALIDATING:", model_name)
    print("=" * 60)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y[train_idx]

        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])

        if train_groups.intersection(val_groups):
            raise RuntimeError("Participant leakage detected!")

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)

        validation = df.iloc[val_idx][
            ["Name", "activity", "health_label"]
        ].copy().reset_index(drop=True)

        for i, class_name in enumerate(encoder.classes_):
            validation[f"prob_{class_name}"] = probabilities[:, i]

        probability_columns = [
            f"prob_{c}" for c in encoder.classes_
        ]

        aggregation = {
            "actual_label": ("health_label", "first"),
            "label_count": ("health_label", "nunique")
        }

        for column in probability_columns:
            aggregation[column] = (column, "mean")

        participant_results = (
            validation
            .groupby(["Name", "activity"])
            .agg(**aggregation)
            .reset_index()
        )

        if (participant_results["label_count"] != 1).any():
            raise ValueError(
                "Conflicting labels found within a participant/activity group."
            )

        y_true = participant_results["actual_label"]

        y_pred = (
            participant_results[probability_columns]
            .idxmax(axis=1)
            .str.replace("prob_", "", regex=False)
        )

        accuracy = accuracy_score(y_true, y_pred)

        macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=list(encoder.classes_),
            average="macro",
            zero_division=0
        )

        fold_results.append({
            "fold": fold,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "validation_participants": len(val_groups),
            "participant_activity_groups": len(participant_results)
        })

        print(
            f"Fold {fold}: "
            f"Participants={len(val_groups)}, "
            f"Groups={len(participant_results)}, "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )

    fold_df = pd.DataFrame(fold_results)

    mean_accuracy = fold_df["accuracy"].mean()
    mean_f1 = fold_df["macro_f1"].mean()
    std_f1 = fold_df["macro_f1"].std()

    print("\nMean Accuracy:", round(mean_accuracy, 4))
    print("Mean Macro F1:", round(mean_f1, 4))
    print("Macro F1 Standard Deviation:", round(std_f1, 4))

    fold_df.to_csv(
        f"{OUTPUT_DIR}/{model_name.lower().replace(' ', '_')}_folds.csv",
        index=False
    )

    all_results.append({
        "model": model_name,
        "mean_accuracy": mean_accuracy,
        "mean_macro_f1": mean_f1,
        "std_macro_f1": std_f1
    })


results = pd.DataFrame(all_results)

results = results.sort_values(
    "mean_macro_f1",
    ascending=False
)

results.to_csv(
    f"{OUTPUT_DIR}/validation_comparison.csv",
    index=False
)

print("\n========== CROSS-VALIDATION COMPARISON ==========")
print(results.to_string(index=False))

print("\nValidation-selected model:")
print(results.iloc[0]["model"])

print("\nSaved results to:", OUTPUT_DIR)
print("\nCROSS-VALIDATION COMPLETED")
