
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


TRAIN_FILE = r"datasets\processed\sensor_train.csv"
TEST_FILE = r"datasets\processed\sensor_test.csv"

OUTPUT_DIR = "results/sensor_model_comparison"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


print("Loading training and testing datasets...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

# Metadata must not be used as model inputs.
excluded_columns = [
    "Name",
    "Gender",
    "Age",
    "BMI",
    "activity",
    "health_label",
    "sequence_length"
]

feature_columns = [
    col for col in train_df.columns
    if col not in excluded_columns
]

X_train = train_df[feature_columns].copy()
X_test = test_df[feature_columns].copy()

y_train_text = train_df["health_label"].astype(str)
y_test_text = test_df["health_label"].astype(str)

# Encode target labels.
encoder = LabelEncoder()

y_train = encoder.fit_transform(y_train_text)

unknown_labels = (
    set(y_test_text.unique())
    - set(encoder.classes_)
)

if unknown_labels:
    raise ValueError(
        f"Unknown test labels: {unknown_labels}"
    )

y_test = encoder.transform(y_test_text)

print("\nClasses:", list(encoder.classes_))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Input features:", len(feature_columns))


# All preprocessing is fitted only on training data.
def make_scaled_pipeline(model):

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])


models = {
    "Logistic Regression": make_scaled_pipeline(
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        )
    ),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=12,
            min_samples_leaf=5,
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "SVM": make_scaled_pipeline(
        SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            probability=True,
            random_state=42
        )
    ),

    "KNN": make_scaled_pipeline(
        KNeighborsClassifier(
            n_neighbors=7,
            weights="distance"
        )
    ),

    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", XGBClassifier(
            n_estimators=300,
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


results = []
trained_models = {}

for model_name, model in models.items():

    print("\n" + "=" * 55)
    print("Training:", model_name)
    print("=" * 55)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print("Accuracy:", round(accuracy, 4))
    print("Macro Precision:", round(precision, 4))
    print("Macro Recall:", round(recall, 4))
    print("Macro F1:", round(f1, 4))

    print("\nClassification Report:")

    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    )

    print(report)

    # Save confusion matrix.
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_))
    )

    cm_df = pd.DataFrame(
        cm,
        index=encoder.classes_,
        columns=encoder.classes_
    )

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
    )

    cm_df.to_csv(
        f"{OUTPUT_DIR}/{safe_name}_confusion_matrix.csv"
    )

    # Save per-record predictions.
    prediction_df = test_df[
        ["Name", "activity", "health_label"]
    ].copy()

    prediction_df["predicted_health_label"] = (
        encoder.inverse_transform(predictions)
    )

    prediction_df.to_csv(
        f"{OUTPUT_DIR}/{safe_name}_predictions.csv",
        index=False
    )

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    })

    trained_models[model_name] = model

    print("Model evaluation completed.")


# Compare all models.
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="macro_f1",
    ascending=False
)

results_df.to_csv(
    f"{OUTPUT_DIR}/model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))


# Select the highest macro-F1 model.
best_name = results_df.iloc[0]["model"]
best_model = trained_models[best_name]

joblib.dump(
    best_model,
    f"{MODEL_DIR}/best_sensor_model.pkl"
)

joblib.dump(
    encoder,
    f"{MODEL_DIR}/sensor_label_encoder.pkl"
)

joblib.dump(
    feature_columns,
    f"{MODEL_DIR}/sensor_feature_columns.pkl"
)

print("\nBest model:", best_name)

print("\nSaved:")
print("models/best_sensor_model.pkl")
print("models/sensor_label_encoder.pkl")
print("models/sensor_feature_columns.pkl")

print("\nResults folder:")
print(OUTPUT_DIR)

print("\n========== TRAINING COMPLETED ==========")
